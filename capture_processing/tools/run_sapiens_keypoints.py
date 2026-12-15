"""Detect Sapiens2 308-keypoint whole-body poses in every capture view (sapiens2 environment).

Each view is cropped around the person from its capture mask, as the model's
image processor would crop a detector box, and resized to the model input in
the data loader. Small mask specks are ignored when placing the crop; a view
whose mask is (nearly) empty has no person and gets zero scores.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from capture_processing.utils.sapiens_keypoints import (
    NUM_KEYPOINTS, ROOT, KeypointOptions, camera_signature, camera_views, output_path, read_json,
    stage_signature, valid_archive, verify_model_assets, write_manifest)
from capture_processing.utils.semantic_parsing import atomic_json
from capture_processing.utils.stage_cache import file_stamp

INPUT = (1024, 768)   # model input (height, width)
PADDING = 1.25        # Sapiens2's crop padding around a person box


def person_box(mask, options):
    """COCO box (x, y, w, h) around the mask's substantial parts, or None without a person."""
    import cv2
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = stats[1:][areas >= max(1, options.min_component_fraction * areas.max())]
    if keep[:, cv2.CC_STAT_AREA].sum() < options.min_person_pixels:
        return None
    x0, y0 = keep[:, 0].min(), keep[:, 1].min()
    x1 = (keep[:, 0] + keep[:, 2]).max()
    y1 = (keep[:, 1] + keep[:, 3]).max()
    return np.array([x0, y0, x1 - x0, y1 - y0], np.float32)


def crop_transform(box):
    """Affine map from model-input pixels to image pixels (as Sapiens2's crop_and_resize)."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    w, h = w * PADDING, h * PADDING
    aspect = INPUT[1] / INPUT[0]
    w, h = (w, w / aspect) if w > h * aspect else (h * aspect, h)
    return np.array([[w / (INPUT[1] - 1), 0, cx - w / 2], [0, h / (INPUT[0] - 1), cy - h / 2]], np.float64)


class Views:
    """torch Dataset: (index, crop uint8 [H,W,3] or None, box, mask grid) per view."""

    def __init__(self, views, options):
        self.views, self.options = views, options

    def __len__(self):
        return len(self.views)

    def __getitem__(self, index):
        import cv2
        from PIL import Image
        view = self.views[index]
        with Image.open(view['mask']) as image:
            mask = np.asarray(image.convert('L'))
        mask = mask > (0 if mask.max(initial=0) <= 1 else 127)
        box = person_box(mask, self.options)
        # Coarse dilated mask for the keypoint validity check (4x downsampled).
        small = cv2.resize(mask.astype(np.uint8), (max(1, mask.shape[1] // 4), max(1, mask.shape[0] // 4)),
                           interpolation=cv2.INTER_AREA) > 0
        radius = max(1, self.options.mask_tolerance_px // 4)
        near = cv2.dilate(small.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)) > 0
        if box is None:
            return index, None, None, near, mask.shape
        with Image.open(view['image']) as image:
            pixels = np.asarray(image.convert('RGB'))
        if pixels.shape[:2] != mask.shape:
            raise ValueError(f'Capture image/mask dimension mismatch: {view["image"]}')
        crop = cv2.warpAffine(pixels, crop_transform(box), (INPUT[1], INPUT[0]),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
        return index, crop, box, near, mask.shape


def _single(batch):
    return batch[0]


class Predictor:
    def __init__(self, model_path, device=None):
        verify_model_assets(model_path)
        import torch
        import transformers
        if transformers.__version__ != '5.20.2' or torch.__version__.split('+')[0] != '2.7.1':
            raise RuntimeError('Use the pinned sapiens2 environment from scripts/setup/setup_semantic_parsing_env.sh')
        from transformers import AutoImageProcessor, Sapiens2ForPoseEstimation
        self.torch = torch
        self.device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.processor = AutoImageProcessor.from_pretrained(str(model_path), local_files_only=True)
        dtype = torch.bfloat16 if str(self.device).startswith('cuda') else torch.float32
        self.model = Sapiens2ForPoseEstimation.from_pretrained(
            str(model_path), local_files_only=True, dtype=dtype).to(self.device).eval()
        self.dtype = dtype
        if self.model.config.num_labels != NUM_KEYPOINTS:
            raise ValueError('Expected the Sapiens2 308-keypoint pose checkpoint')
        self.mean = torch.tensor(self.processor.image_mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.processor.image_std, device=self.device).view(1, 3, 1, 1)

    def __call__(self, crops, boxes):
        """crops uint8 [B,H,W,3], boxes [B,4] -> keypoints [B,308,2] image px, scores [B,308]."""
        torch = self.torch
        from types import SimpleNamespace
        pixels = torch.as_tensor(np.stack(crops), device=self.device).permute(0, 3, 1, 2).float() / 255
        pixels = ((pixels - self.mean) / self.std).to(self.dtype)
        with torch.inference_mode():
            heatmaps = self.model(pixel_values=pixels).heatmaps.float()
        # The processor maps heatmap peaks (with UDP/DARK refinement) back through the same box crop.
        results = self.processor.post_process_pose_estimation(
            SimpleNamespace(heatmaps=heatmaps), boxes=[[box.tolist()] for box in boxes])
        keypoints = np.stack([r[0]['keypoints'].cpu().numpy() for r in results])
        scores = np.stack([r[0]['scores'].cpu().numpy() for r in results])
        return keypoints.astype(np.float32), scores.astype(np.float32)


def validity(keypoints, scores, near, shape, options):
    """Keypoints inside the image (away from its border) and on or next to the person mask."""
    h, w = shape
    margin = options.border_fraction * min(h, w)
    x, y = keypoints[..., 0], keypoints[..., 1]
    inside = (x >= margin) & (y >= margin) & (x <= w - 1 - margin) & (y <= h - 1 - margin) & np.isfinite(keypoints).all(-1)
    gx = np.clip((x / 4).astype(int), 0, near.shape[1] - 1)
    gy = np.clip((y / 4).astype(int), 0, near.shape[0] - 1)
    return inside & near[gy, gx] & (scores > 0)


def run(subject, options, predictor=None, workers=8):
    import torch
    options.validate()
    subject = Path(subject).resolve()
    root = subject / ROOT
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another keypoint worker is already processing {subject}') from exc
        signature = stage_signature(options)
        cameras = camera_views(subject)
        manifest = read_json(root / 'manifest.json')
        records = {} if options.force else {k: v for k, v in manifest.get('cameras', {}).items() if k in cameras}
        for stale in root.glob('*.npz'):
            if stale.stem not in cameras:
                stale.unlink()
        began = time.time()
        for number, (camera, views) in enumerate(cameras.items(), 1):
            expected = camera_signature(signature, views)
            path = output_path(subject, camera)
            previous = records.get(camera, {})
            if (previous.get('signature') == expected and previous.get('stamp') == file_stamp(path)
                    and valid_archive(path, [view['frame'] for view in views])):
                continue
            if predictor is None:
                device = 'cpu' if options.device == 'cpu' else None
                predictor = Predictor(options.model, device)
            count = len(views)
            keypoints = np.zeros((count, NUM_KEYPOINTS, 2), np.float32)
            scores = np.zeros((count, NUM_KEYPOINTS), np.float32)
            valid = np.zeros((count, NUM_KEYPOINTS), bool)
            person = np.zeros(count, bool)
            boxes = np.zeros((count, 4), np.float32)
            parallel = min(workers, count)
            loader = torch.utils.data.DataLoader(Views(views, options), batch_size=1, collate_fn=_single,
                                                 num_workers=parallel, prefetch_factor=4 if parallel else None)
            pending = []

            def flush():
                if not pending:
                    return
                found, found_scores = predictor([item[1] for item in pending], [item[2] for item in pending])
                for (index, _, box, near, shape), points, score in zip(pending, found, found_scores):
                    keypoints[index], scores[index], boxes[index], person[index] = points, score, box, True
                    valid[index] = validity(points, score, near, shape, options)
                pending.clear()
            for item in loader:
                if item[1] is not None:
                    pending.append(item)
                if len(pending) >= options.batch_size:
                    flush()
            flush()
            temporary = path.with_name(path.name + '.tmp.npz')
            np.savez_compressed(temporary, frame_ids=np.array([view['frame'] for view in views], np.int64),
                                keypoints=keypoints, scores=scores.astype(np.float16), valid=valid, person=person,
                                boxes=boxes)
            temporary.replace(path)
            records[camera] = {'signature': expected, 'stamp': file_stamp(path), 'views': count,
                               'person_views': int(person.sum())}
            atomic_json(root / 'manifest.json', {'complete': False, 'signature': signature, 'cameras': records})
            print(f'Camera {camera} ({number}/{len(cameras)}): {int(person.sum())}/{count} views with a person; '
                  f'{time.time() - began:.0f}s', flush=True)
        write_manifest(subject, records, signature)
        print(f'Sapiens2 keypoints ready: {root}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject-root', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    run(args.subject_root, KeypointOptions(**json.loads(args.request.read_text())))


if __name__ == '__main__':
    main()
