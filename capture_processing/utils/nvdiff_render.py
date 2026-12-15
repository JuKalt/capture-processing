"""OpenCV-calibrated mesh rasterisation with nvdiffrast (GPU, depth tested).

Image row r and column c have their centre at pixel coordinates (c, r), as in
OpenCV. nvdiffrast places buffer row 0 at clip-space y = -1, so mapping v to y
without a flip keeps rows in image order.
"""
from __future__ import annotations

import numpy as np

NEAR, FAR = 0.01, 100.


def scale_intrinsics(K, scale_x, scale_y):
    """Intrinsics for an image resized by (scale_x, scale_y), pixel centres preserved."""
    K = np.asarray(K, dtype=np.float64).reshape(3, 3).copy()
    K[0, 0] *= scale_x
    K[0, 1] *= scale_x
    K[0, 2] = (K[0, 2] + .5) * scale_x - .5
    K[1, 1] *= scale_y
    K[1, 2] = (K[1, 2] + .5) * scale_y - .5
    return K


def clip_positions(vertices, K, R, T, height, width, near=NEAR, far=FAR):
    """World vertices [V,3] or [B,V,3] and cameras [B,...] -> clip coordinates [B,V,4]."""
    import torch
    if vertices.ndim == 2:
        vertices = vertices[None].expand(R.shape[0], -1, -1)
    camera = torch.einsum('bij,bvj->bvi', R, vertices) + T[:, None, :]
    z = camera[..., 2]
    pixels = torch.einsum('bij,bvj->bvi', K, camera)
    # x_ndc = (2u + 1) / width - 1 with u = pixel_x / z, multiplied by w = z without
    # dividing, so vertices at or behind the camera stay finite for clipping.
    x_clip = (2 * pixels[..., 0] + z) / width - z
    y_clip = (2 * pixels[..., 1] + z) / height - z
    z_clip = (far + near) / (far - near) * z - 2 * far * near / (far - near)
    return torch.stack([x_clip, y_clip, z_clip, z], -1)


class PartRenderer:
    """Renders per-pixel body-part labels for one mesh topology."""

    def __init__(self, faces, face_labels, background, device='cuda'):
        import torch
        import nvdiffrast.torch as dr
        self.dr = dr
        self.device = torch.device(device)
        self.context = dr.RasterizeCudaContext(device=self.device)
        self.faces = torch.as_tensor(np.asarray(faces), dtype=torch.int32, device=self.device).contiguous()
        labels = np.concatenate([[background], np.asarray(face_labels)]).astype(np.int64)
        self.labels = torch.as_tensor(labels, device=self.device)

    def parts(self, vertices, K, R, T, height, width):
        """Body-part label per pixel [B,H,W] (background where no triangle is hit)."""
        import torch
        clip = clip_positions(vertices.to(self.device, torch.float32), K, R, T, height, width).contiguous()
        rast, _ = self.dr.rasterize(self.context, clip, self.faces, (int(height), int(width)))
        return self.labels[rast[..., 3].long()]  # rast[..., 3] is triangle ID + 1
