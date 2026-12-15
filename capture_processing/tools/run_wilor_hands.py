"""Reconstruct the hands in every capture view with WiLoR (wilor environment).

Hand crops come from the view's Sapiens2 hand keypoints (no hand detector):
their extent, enlarged to a detector-like box, then padded as in WiLoR's demo.
Left hands run mirrored, as WiLoR expects, and are mirrored back. WiLoR treats
each crop as seen by a camera looking straight at it; rotating its outputs by
the camera ray through the crop centre expresses them in the real camera frame.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from capture_processing.utils.sapiens_keypoints import output_path as keypoint_path
from capture_processing.utils.semantic_parsing import atomic_json, read_json
from capture_processing.utils.stage_cache import file_stamp
from capture_processing.utils.wilor_hands import (
    CHECKPOINT, CONFIG, ROOT, WilorOptions, camera_signature, camera_views, output_path, stage_signature,
    valid_archive, verify_assets, write_manifest)

# Sapiens2 (Goliath) hand keypoints: 20 finger points then the wrist, per hand (1 right, 0 left).
HANDS = {1: list(range(21, 41)) + [41], 0: list(range(42, 62)) + [62]}
MIRROR = np.diag([-1., 1., 1.])


def read_calibration(subject):
    calibration = json.loads((Path(subject) / 'calibration.json').read_text())
    return {camera: np.reshape(value['K'], (3, 3)).astype(np.float64) for camera, value in calibration.items()}


def ray_rotation(K, uv):
    """Rotation taking the optical axis to the ray through pixel uv."""
    d = np.linalg.solve(K, [uv[0], uv[1], 1.])
    d /= np.linalg.norm(d)
    z = np.array([0., 0., 1.])
    v, c = np.cross(z, d), z @ d
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def hand_boxes(frames, keypoints, usable, options):
    """[(row, right, centre [2], size)] crops of one camera from its Sapiens2 keypoints."""
    out = []
    for f in range(len(frames)):
        for right, index in HANDS.items():
            use = usable[f, index]
            if use.sum() < options.min_points:
                continue
            points = keypoints[f, index][use]
            lo, hi = points.min(0), points.max(0)
            extent = float((hi - lo).max()) * options.box_scale
            if extent < options.min_size:
                continue
            out.append((f, right, (lo + hi) / 2, extent * options.rescale))
    return out


class Crops:
    """torch Dataset of normalised WiLoR input crops (RGB, CHW), left hands mirrored."""

    def __init__(self, items, cfg):
        self.items, self.cfg = items, cfg
        self.mean = 255. * np.array(cfg.MODEL.IMAGE_MEAN)
        self.std = 255. * np.array(cfg.MODEL.IMAGE_STD)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import cv2
        import torch
        from skimage.filters import gaussian
        from wilor.datasets.utils import generate_image_patch_cv2
        path, center, size, right = self.items[i]
        image = cv2.imread(str(path))  # BGR, as in the WiLoR demo
        if image is None:
            raise OSError(f'Cannot read {path}')
        size = float(size)
        # Work on a window around the crop: blurring the whole frame is slow. The
        # padded border keeps the window inside the image.
        half = int(np.ceil(size * .75)) + 2
        padded = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT)
        cx, cy = center[0] + half, center[1] + half
        x0, y0 = int(cx) - half, int(cy) - half
        window = padded[y0:y0 + 2 * half, x0:x0 + 2 * half].astype(np.float64)
        factor = size / self.cfg.MODEL.IMAGE_SIZE / 2.
        if factor > 1.1:  # anti-aliasing before downsampling, as in the demo
            window = gaussian(window, sigma=(factor - 1) / 2, channel_axis=2, preserve_range=True)
        patch, _ = generate_image_patch_cv2(window, cx - x0, cy - y0, size, size, self.cfg.MODEL.IMAGE_SIZE,
                                            self.cfg.MODEL.IMAGE_SIZE, not right, 1.0, 0,
                                            border_mode=cv2.BORDER_CONSTANT)
        patch = patch[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)
        patch = (patch - self.mean[:, None, None]) / self.std[:, None, None]
        return torch.from_numpy(patch.astype(np.float32)), i


def load_model(options, device):
    """WiLoR with the MANO model from options.mano_dir (the demo loader hard-codes ./mano_data)."""
    repo = Path(options.repo).resolve()
    mano = verify_assets(options)
    sys.path.insert(0, str(repo))
    os.chdir(repo)  # WiLoR resolves some of its own files relative to the checkout
    from wilor.configs import get_config
    from wilor.models import WiLoR
    cfg = get_config(str(repo / CONFIG), update_cachedir=True)
    cfg.defrost()
    if 'vit' in cfg.MODEL.BACKBONE.TYPE and 'BBOX_SHAPE' not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS', None)
    cfg.MANO.DATA_DIR = str(repo / 'mano_data')
    cfg.MANO.MODEL_PATH = str(mano.parent)
    cfg.MANO.MEAN_PARAMS = str(repo / 'mano_data/mano_mean_params.npz')
    cfg.freeze()
    model = WiLoR.load_from_checkpoint(str(repo / CHECKPOINT), strict=False, cfg=cfg, map_location='cpu')
    return model.to(device).eval(), cfg


def reconstruct(model, cfg, items, K, device, options, workers):
    """Run WiLoR on the crops; returns the per-crop fields of the camera archive."""
    import cv2
    import torch
    out = {k: [] for k in ('hand_pose', 'orient', 'keypoints')}
    loader = torch.utils.data.DataLoader(Crops(items, cfg), batch_size=options.batch_size,
                                         num_workers=min(workers, len(items)))
    autocast = torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else torch.autocast('cpu', enabled=False)
    for batch, index in loader:
        with torch.no_grad(), autocast:
            result = model({'img': batch.to(device)})
        params = {k: v.float().cpu().numpy() for k, v in result['pred_mano_params'].items()}
        points = result['pred_keypoints_2d'].float().cpu().numpy()
        for n, i in enumerate(index.tolist()):
            _, center, size, right = items[i]
            orient, pose, kp = params['global_orient'][n, 0], params['hand_pose'][n], points[n].copy()
            if not right:  # mirror back to the left hand
                orient = MIRROR @ orient @ MIRROR
                pose = MIRROR[None] @ pose @ MIRROR[None]
                kp[:, 0] *= -1
            out['orient'].append(ray_rotation(K, center) @ orient)
            out['hand_pose'].append(np.stack([cv2.Rodrigues(r)[0].reshape(3) for r in pose]))
            out['keypoints'].append(kp * size + center)
    return {k: np.asarray(v, np.float32).reshape(len(items), *shape)
            for (k, v), shape in zip(out.items(), ((15, 3), (3, 3), (21, 2)))}


def run(subject, options, workers=8):
    import torch
    options.validate()
    subject = Path(subject).resolve()
    root = subject / ROOT
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another WiLoR worker is already processing {subject}') from exc
        signature = stage_signature(options)
        cameras = camera_views(subject)
        K = read_calibration(subject)
        manifest = read_json(root / 'manifest.json')
        records = {} if options.force else {k: v for k, v in manifest.get('cameras', {}).items() if k in cameras}
        for stale in root.glob('*.npz'):
            if stale.stem not in cameras:
                stale.unlink()
        model = cfg = None
        device = torch.device('cpu' if options.device == 'cpu' or not torch.cuda.is_available() else 'cuda')
        began = time.time()
        for number, (camera, views) in enumerate(cameras.items(), 1):
            expected = camera_signature(subject, signature, camera, views)
            path = output_path(subject, camera)
            previous = records.get(camera, {})
            frames = [view['frame'] for view in views]
            if (previous.get('signature') == expected and previous.get('stamp') == file_stamp(path)
                    and valid_archive(path, frames)):
                continue
            with np.load(keypoint_path(subject, camera), allow_pickle=False) as data:
                if not np.array_equal(data['frame_ids'], np.asarray(frames, np.int64)):
                    raise ValueError(f'Sapiens2 keypoints of {camera} do not match its images')
                points = data['keypoints'].astype(np.float64)
                usable = data['valid'] & (data['scores'].astype(np.float32) >= options.min_score)
            boxes = hand_boxes(frames, points, usable, options)
            items = [(views[f]['image'], center, size, right) for f, right, center, size in boxes]
            fields = {'frame': np.array([frames[f] for f, *_ in boxes], np.int64),
                      'right': np.array([right for _, right, *_ in boxes], np.uint8),
                      'box_center': np.array([center for *_, center, _ in boxes], np.float32).reshape(-1, 2),
                      'box_size': np.array([size for *_, size in boxes], np.float32)}
            if items:
                if model is None:
                    model, cfg = load_model(options, device)
                fields.update(reconstruct(model, cfg, items, K[camera], device, options, workers))
            else:
                fields.update(hand_pose=np.zeros((0, 15, 3), np.float32), orient=np.zeros((0, 3, 3), np.float32),
                              keypoints=np.zeros((0, 21, 2), np.float32))
            temporary = path.with_name(path.name + '.tmp.npz')
            np.savez_compressed(temporary, **fields)
            temporary.replace(path)
            records[camera] = {'signature': expected, 'stamp': file_stamp(path), 'views': len(views),
                               'hands': len(items)}
            atomic_json(root / 'manifest.json', {'complete': False, 'signature': signature, 'cameras': records})
            print(f'Camera {camera} ({number}/{len(cameras)}): {len(items)} hands; {time.time() - began:.0f}s',
                  flush=True)
        write_manifest(subject, records, signature)
        print(f'WiLoR hands ready: {root}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject-root', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    run(args.subject_root, WilorOptions(**json.loads(args.request.read_text())))


if __name__ == '__main__':
    main()
