"""Locate where a SMPL-X fit disagrees with the subject's semantic labels.

Renders the fit in every calibrated view with nvdiffrast, compares rendered body
parts with the fused dome29 labels and capture masks, and adds joint jitter and
the existing landmark reprojection error per frame. Writes only to --output-dir:
views.npz (raw counts), report.json, summary.md and overlays/ for the worst views.
Run it in the MAMMA environment (torch, smplx, nvdiffrast) on a GPU.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from capture_processing.utils.camera import resize_to_long_edge
from capture_processing.utils.fit_metrics import FIT_FILES, summary
from capture_processing.utils.semantic_part_metrics import (
    SCALARS, derived, frame_swap_votes, joint_jitter, robust_z, view_counts, view_maps)
from capture_processing.utils.silhouette_metrics import PROJECT, SilhouetteOptions, binary_mask, media_path, resolve_paths
from capture_processing.utils.smplx_hands import hands_flat
from capture_processing.utils.smplx_parts import (
    BACKGROUND, COVERED, IGNORE, MIRROR_PAIRS, NP, PARTS, face_parts, fine_label_lut, vertex_parts)

SEMANTIC = 'semantic_parsing'
BODY_JOINTS = slice(0, 22)
HAND_JOINTS = slice(25, 55)
# Smallest spread treated as meaningful when flagging outliers (robust z-score).
Z_FLOORS = {'outside_fraction': .01, 'uncovered_skin_fraction': .01, 'part_disagreement': .01,
            'body_jitter_m': .002, 'hand_jitter_m': .002, 'reprojection_px': 2.}
PAIR_NAMES = [PARTS[left].removeprefix('left_') for left, _ in MIRROR_PAIRS]


def default_model(subject, kind):
    """The SMPL-X model the fit was made with, else the configured default."""
    folder = 'mamma_confidence_output' if kind == 'smplx_confidence' else 'mamma_output'
    for run_args in sorted((subject / folder / 'ma_3d').glob('*/*/images/run_args.json')):
        models = json.loads(run_args.read_text()).get('smplx_models')
        if models and (Path(models) / 'smplx/SMPLX_NEUTRAL.npz').is_file():
            return Path(models) / 'smplx/SMPLX_NEUTRAL.npz'
    return resolve_paths(SilhouetteOptions())[2]


def load_fit(params_path, model_path, device, rows=None):
    """Vertices [F,V,3], joints [F,55,3] (metres, world), faces, skinning weights, frame IDs.

    rows: optional fit rows to pose instead of all frames.
    """
    import torch
    import smplx
    data = dict(np.load(params_path, allow_pickle=False))
    frames = len(data['global_orient'])
    rows = np.arange(frames) if rows is None else np.asarray(rows)
    ids = np.asarray(data.get('frame_ids', np.arange(frames)), dtype=np.int64)[rows]
    betas = np.asarray(data['betas'], np.float32).reshape(-1, data['betas'].shape[-1])
    expression = np.asarray(data.get('expression', np.zeros((frames, 10))), np.float32)
    model = smplx.SMPLX(model_path=str(model_path), gender='neutral', use_pca=False,
                        flat_hand_mean=hands_flat(params_path), num_betas=betas.shape[1],
                        num_expression_coeffs=expression.shape[1], batch_size=1).to(device).eval()
    vertices, joints = [], []
    def field(name, width, index):
        value = np.asarray(data.get(name, np.zeros((frames, width))), np.float32)
        value = np.repeat(value, len(index), 0) if len(value) == 1 else value[index]
        return torch.from_numpy(np.ascontiguousarray(value)).to(device)
    widths = {'global_orient': 3, 'transl': 3, 'body_pose': 63, 'betas': betas.shape[1], 'jaw_pose': 3,
              'leye_pose': 3, 'reye_pose': 3, 'expression': expression.shape[1], 'left_hand_pose': 45, 'right_hand_pose': 45}
    with torch.inference_mode():
        for start in range(0, len(rows), 64):
            index = rows[start:start + 64]
            out = model(**{name: field(name, width, index) for name, width in widths.items()})
            vertices.append(out.vertices)
            joints.append(out.joints[:, :55].cpu().numpy())
    return (torch.cat(vertices), np.concatenate(joints), np.asarray(model.faces, np.int64),
            model.lbs_weights.cpu().numpy(), ids)


def inventory(subject, frame_ids, cameras):
    """Frames with label, confidence and mask for at least one camera."""
    root = subject / SEMANTIC
    items = []
    for frame in frame_ids:
        views = []
        for camera in cameras:
            label = root / 'detailed' / camera / f'{frame:08d}.png'
            confidence = root / 'confidence' / camera / f'{frame:08d}.png'
            mask = media_path(subject / 'masks', camera, int(frame), 'mask')
            if label.is_file() and confidence.is_file() and mask is not None:
                views.append((camera, str(label), str(confidence), str(mask)))
        if views:
            items.append((int(frame), views))
    return items


def load_view(label_path, confidence_path, mask_path, size, lut):
    """Labels as PARTS/COVERED/IGNORE, confidence in [0,1] and mask, resized to size."""
    from PIL import Image
    with Image.open(label_path) as image:
        label = lut[np.asarray(image.resize(size, Image.NEAREST))]
    with Image.open(confidence_path) as image:
        confidence = np.asarray(image.resize(size, Image.NEAREST), np.float32) / 65535.
    with Image.open(mask_path) as image:
        image.draft('L', size)
        mask = binary_mask(np.asarray(image.convert('L').resize(size, Image.BILINEAR)))
    return label, confidence, mask


class FrameViews:
    """torch Dataset: one frame's views, decoded and resized in a worker process."""

    def __init__(self, items, sizes):
        self.items, self.sizes, self.lut = items, sizes, fine_label_lut()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        frame, views = self.items[index]
        loaded = []
        for camera, label, confidence, mask in views:
            try:
                loaded.append((camera, *load_view(label, confidence, mask, self.sizes[camera], self.lut)))
            except (OSError, ValueError) as exc:
                print(f'Skipping {camera}/{frame}: {exc}', flush=True)
        return frame, loaded


def _single(batch):
    return batch[0]


def camera_tensors(calibration, cameras, native, sizes, device):
    import torch
    from capture_processing.utils.nvdiff_render import scale_intrinsics
    result = {}
    for camera in cameras:
        values = calibration[camera]
        (width, height), (w, h) = native[camera], sizes[camera]
        K = scale_intrinsics(values['K'], w / width, h / height)
        result[camera] = tuple(torch.as_tensor(np.asarray(v, np.float64).reshape(shape), dtype=torch.float32, device=device)
                               for v, shape in ((K, (3, 3)), (values['R'], (3, 3)), (values['T'], (3,))))
    return result


def evaluate_views(renderer, vertices, loaded, cams, args, device, maps=False):
    """Counts (or maps) for one frame's loaded views, grouped by working size."""
    import torch
    groups = {}
    for view in loaded:
        groups.setdefault(view[1].shape, []).append(view)
    out = []
    for (height, width), views in groups.items():
        for start in range(0, len(views), args.camera_batch):
            chunk = views[start:start + args.camera_batch]
            K, R, T = (torch.stack([cams[view[0]][i] for view in chunk]) for i in range(3))
            parts = renderer.parts(vertices, K, R, T, height, width)
            label = torch.as_tensor(np.stack([view[1] for view in chunk]), device=device)
            confidence = torch.as_tensor(np.stack([view[2] for view in chunk]), device=device)
            mask = torch.as_tensor(np.stack([view[3] for view in chunk]), device=device)
            if maps:
                out.append(([view[0] for view in chunk],
                            view_maps(parts, mask, label, confidence, args.tolerance_px, args.min_confidence)))
            else:
                counts = view_counts(parts, mask, label, confidence, args.tolerance_px, args.min_confidence)
                out.extend(zip([view[0] for view in chunk], *counts))
    return out


def _palette():
    colors = np.array([[230, 190, 140], [120, 120, 220], [230, 80, 80], [250, 150, 60], [250, 220, 60],
                       [60, 170, 230], [60, 110, 250], [140, 80, 250], [210, 60, 140], [240, 120, 190],
                       [250, 190, 220], [40, 160, 110], [90, 210, 120], [170, 240, 170]], np.uint8)
    lut = np.zeros((256, 3), np.uint8)
    lut[:NP] = colors
    lut[BACKGROUND] = (0, 0, 0)
    lut[COVERED] = (110, 110, 110)
    lut[IGNORE] = (40, 40, 40)
    return lut


def write_overlay(path, image, rendered, label, m):
    """2x2 panel: image | render parts over image / label parts | error map.

    Error map: green = same part, magenta = different part, blue = labelled skin
    not covered, red = body outside the mask, grey = mask.
    """
    from PIL import Image
    palette = _palette()
    base = np.asarray(image, np.float32)
    tinted = np.where((rendered < BACKGROUND)[..., None], .45 * base + .55 * palette[rendered], base)
    errors = np.where(m['mask'][..., None], 70., 0.) * np.ones(3)
    errors[m['compared'] & (m['label'] == m['rendered'])] = (60, 200, 60)
    errors[m['compared'] & (m['label'] != m['rendered']) & m['body']] = (230, 50, 230)
    errors[m['uncovered']] = (60, 120, 255)
    errors[m['outside']] = (255, 50, 50)
    top = np.concatenate([base, tinted], 1)
    bottom = np.concatenate([palette[label].astype(np.float32), errors], 1)
    Image.fromarray(np.concatenate([top, bottom], 0).clip(0, 255).astype(np.uint8)).save(path)


def _records(values, frames):
    return [{'frame_id': int(f), 'value': (None if not np.isfinite(v) else round(float(v), 5))}
            for f, v in zip(frames, values)]


def build_report(fit, frames, view_frames, view_cameras, scalars, confusion, jitter, reprojection, settings):
    """Aggregate per-view counts to frames, cameras, parts and flagged outliers."""
    frame_pos = {frame: i for i, frame in enumerate(frames)}
    rows = np.array([frame_pos[f] for f in view_frames])
    frame_scalars = np.zeros((len(frames), len(SCALARS)))
    frame_confusion = np.zeros((len(frames), NP, NP + 1))
    np.add.at(frame_scalars, rows, scalars)
    np.add.at(frame_confusion, rows, confusion)
    per_view = derived(scalars, confusion, settings['min_part_px'])
    per_frame = derived(frame_scalars, frame_confusion, settings['min_part_px'])
    subject = derived(frame_scalars.sum(0), frame_confusion.sum(0), settings['min_part_px'])
    swapped, _, fit_swap = frame_swap_votes(per_view['mirror_swap'], view_frames, frames)

    cameras = sorted(set(view_cameras))
    camera_table = {}
    for camera in cameras:
        selected = np.array([c == camera for c in view_cameras])
        totals = derived(scalars[selected].sum(0), confusion[selected].sum(0), settings['min_part_px'])
        camera_table[camera] = {key: float(totals[key]) for key in
                                ('silhouette_iou', 'outside_fraction', 'uncovered_skin_fraction', 'part_agreement')}
    camera_z = robust_z([camera_table[c]['outside_fraction'] for c in cameras], Z_FLOORS['outside_fraction'])

    parts = {}
    for i, name in enumerate(PARTS):
        recall = per_frame['part_recall'][:, i]
        uncovered = per_frame['part_uncovered'][:, i]
        visible = np.isfinite(recall)
        parts[name] = {
            'labelled_px': int(frame_confusion[:, i].sum()),
            'frames_visible': int(visible.sum()),
            'iou': float(subject['part_iou'][i]), 'recall': float(subject['part_recall'][i]),
            'uncovered': float(subject['part_uncovered'][i]),
            'frame_recall': summary(recall), 'frame_uncovered': summary(uncovered),
            'frames_recall_below_0_5': int((recall[visible] < .5).sum()),
            'frame_recall_p5': float(np.percentile(recall[visible], 5)) if visible.any() else None,
            'confused_with': {PARTS[j]: float(frame_confusion[:, i, j].sum() / max(1, frame_confusion[:, i].sum()))
                              for j in np.argsort(-frame_confusion[:, i, :NP].sum(0))[:3]
                              if j != i and frame_confusion[:, i, j].sum() > 0}}

    error_terms = {
        'outside_fraction': per_frame['outside_fraction'],
        'uncovered_skin_fraction': per_frame['uncovered_skin_fraction'],
        'part_disagreement': 1 - per_frame['part_agreement'],
        'body_jitter_m': jitter['body'], 'hand_jitter_m': jitter['hands'],
    }
    if reprojection is not None:
        error_terms['reprojection_px'] = reprojection
    z_scores = {name: robust_z(values, Z_FLOORS[name]) for name, values in error_terms.items()}
    flagged = []
    for i, frame in enumerate(frames):
        reasons = [name for name, z in z_scores.items() if np.isfinite(z[i]) and z[i] > settings['outlier_z']]
        reasons += [f'fit_swap_{PAIR_NAMES[p]}' for p in np.nonzero(fit_swap[i])[0]]
        if reasons:
            flagged.append({'frame_id': int(frame), 'reasons': reasons,
                            **{name: (None if not np.isfinite(values[i]) else round(float(values[i]), 5))
                               for name, values in error_terms.items()}})
    score = np.nan_to_num(per_frame['outside_fraction']) + np.nan_to_num(per_frame['uncovered_skin_fraction']) \
        + np.nan_to_num(1 - per_frame['part_agreement'])
    label_swaps = {PAIR_NAMES[p]: int(((swapped[:, p] > 0) & ~fit_swap[:, p]).sum()) for p in range(len(MIRROR_PAIRS))}
    return {
        'fit': fit, 'settings': settings, 'frame_count': len(frames), 'view_count': int(len(view_frames)),
        'subject': {'silhouette_iou': float(subject['silhouette_iou']), 'outside_fraction': float(subject['outside_fraction']),
                    'uncovered_skin_fraction': float(subject['uncovered_skin_fraction']),
                    'part_agreement': float(subject['part_agreement'])},
        'frame_summary': {name: summary(values) for name, values in
                          {**{k: per_frame[k] for k in ('silhouette_iou', 'outside_fraction', 'uncovered_skin_fraction', 'part_agreement')},
                           'body_jitter_m': jitter['body'], 'hand_jitter_m': jitter['hands'],
                           **({'reprojection_px': reprojection} if reprojection is not None else {})}.items()},
        'parts': parts,
        'mirror_swaps': {PAIR_NAMES[p]: {'fit_swap_frames': [int(f) for f in np.asarray(frames)[fit_swap[:, p]]],
                                         'frames_with_single_view_label_swaps': label_swaps[PAIR_NAMES[p]]}
                         for p in range(len(MIRROR_PAIRS))},
        'cameras': {c: {**camera_table[c], 'outside_robust_z': float(z)} for c, z in zip(cameras, camera_z)},
        'flagged_frames': flagged,
        'worst_frames': [int(frames[i]) for i in np.argsort(-score)[:settings['overlays']]],
        'per_frame': {name: _records(values, frames) for name, values in
                      {'silhouette_iou': per_frame['silhouette_iou'], 'outside_fraction': per_frame['outside_fraction'],
                       'uncovered_skin_fraction': per_frame['uncovered_skin_fraction'],
                       'part_agreement': per_frame['part_agreement'], **{f'{k}': v for k, v in error_terms.items()
                                                                         if k not in ('outside_fraction', 'uncovered_skin_fraction', 'part_disagreement')}}.items()},
        'per_frame_part_recall': {name: _records(per_frame['part_recall'][:, i], frames) for i, name in enumerate(PARTS)},
        '_per_view': per_view,
    }


def _finite(value):
    """JSON-safe copy: NaN/inf become None, numpy scalars become Python numbers."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _fmt(value, digits=3):
    return '–' if value is None or not np.isfinite(value) else f'{value:.{digits}f}'


def write_summary(path, report):
    s, fs = report['subject'], report['frame_summary']
    lines = [f"# SMPL-X semantic diagnosis: {report['settings']['subject']}", '',
             f"Fit `{report['fit']}`, {report['frame_count']} frames, {report['view_count']} views, "
             f"working long edge {report['settings']['long_edge']} px, tolerance {report['settings']['tolerance_px']} px.",
             'Labels are automatic; disagreement marks where to look, not ground truth.', '',
             '## Subject', '', '| Metric | Subject | Frame median | Frame p95 |', '| --- | --- | --- | --- |']
    for key, label in (('silhouette_iou', 'Silhouette IoU vs mask'), ('outside_fraction', 'Body outside mask'),
                       ('uncovered_skin_fraction', 'Labelled skin not covered'), ('part_agreement', 'Part agreement on skin')):
        lines.append(f"| {label} | {_fmt(s[key])} | {_fmt(fs[key]['median'])} | {_fmt(fs[key]['p95'])} |")
    for key, label in (('body_jitter_m', 'Body joint jitter (m)'), ('hand_jitter_m', 'Hand joint jitter (m)'),
                       ('reprojection_px', 'Landmark reprojection (px)')):
        if key in fs:
            lines.append(f"| {label} | – | {_fmt(fs[key]['median'], 4)} | {_fmt(fs[key]['p95'], 4)} |")
    lines += ['', '## Parts', '', 'Recall: labelled skin of the part rendered as that part. Uncovered: no body there. '
              'Frames < 0.5: frames where recall drops below half.', '',
              '| Part | Labelled px | Frames | IoU | Recall | Uncovered | Frame recall p5 | Frames < 0.5 | Most confused with |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for name, part in report['parts'].items():
        confused = ', '.join(f'{k} {v:.2f}' for k, v in part['confused_with'].items()) or '–'
        lines.append(f"| {name} | {part['labelled_px']} | {part['frames_visible']} | {_fmt(part['iou'])} | "
                     f"{_fmt(part['recall'])} | {_fmt(part['uncovered'])} | {_fmt(part['frame_recall_p5'])} | "
                     f"{part['frames_recall_below_0_5']} | {confused} |")
    lines += ['', '## Left/right swaps', '', 'A fit swap shows in at least half of the cameras that see both parts '
              '(at least 3); single-camera swaps are more likely label errors.', '',
              '| Pair | Fit-swap frames | Frames with label-only swaps |', '| --- | --- | --- |']
    for pair, value in report['mirror_swaps'].items():
        frames = value['fit_swap_frames']
        shown = ', '.join(map(str, frames[:20])) + (' …' if len(frames) > 20 else '')
        lines.append(f"| {pair} | {len(frames)}{': ' + shown if frames else ''} | {value['frames_with_single_view_label_swaps']} |")
    lines += ['', '## Cameras', '', '| Camera | IoU | Outside | Uncovered | Part agreement | Outside z |', '| --- | --- | --- | --- | --- | --- |']
    for camera, value in report['cameras'].items():
        lines.append(f"| {camera} | {_fmt(value['silhouette_iou'])} | {_fmt(value['outside_fraction'])} | "
                     f"{_fmt(value['uncovered_skin_fraction'])} | {_fmt(value['part_agreement'])} | {_fmt(value['outside_robust_z'], 1)} |")
    flagged = report['flagged_frames']
    lines += ['', f"## Flagged frames ({len(flagged)})", '',
              f"Robust z-score above {report['settings']['outlier_z']} against the subject's own frames, or a fit swap.", '']
    if flagged:
        lines += ['| Frame | Reasons |', '| --- | --- |']
        lines += [f"| {f['frame_id']} | {', '.join(f['reasons'])} |" for f in flagged[:200]]
    lines += ['', '## Worst frames', '', 'Highest outside + uncovered + part disagreement; overlays in `overlays/`.', '',
              ', '.join(map(str, report['worst_frames'])), '']
    Path(path).write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject-root', type=Path, required=True)
    parser.add_argument('--fit', choices=['smplx_confidence', 'smplx'], default='smplx_confidence')
    parser.add_argument('--params', type=Path, help='Override the SMPL-X parameter archive.')
    parser.add_argument('--smplx-model', type=Path, help='SMPLX_NEUTRAL.npz; default: the model the fit used.')
    parser.add_argument('--output-dir', type=Path, help='Default: outputs/smplx_semantic_diagnostics/<subject>/<fit>.')
    parser.add_argument('--cameras', nargs='+')
    parser.add_argument('--frame-stride', type=int, default=1)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--frame-range', type=int, nargs=2, metavar=('START', 'STOP'),
                        help='Only frame IDs START (inclusive) to STOP (exclusive).')
    parser.add_argument('--long-edge', type=int, default=1024, help='Working resolution (long image edge).')
    parser.add_argument('--tolerance-px', type=int, default=3, help='Edge tolerance at the working resolution.')
    parser.add_argument('--min-confidence', type=float, default=.6)
    parser.add_argument('--min-part-px', type=int, default=50)
    parser.add_argument('--outlier-z', type=float, default=4.)
    parser.add_argument('--overlays', type=int, default=12, help='Worst frames to render as overlays.')
    parser.add_argument('--camera-batch', type=int, default=12)
    parser.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.frame_stride < 1 or args.long_edge < 16 or args.tolerance_px < 0 or not 0 <= args.min_confidence <= 1:
        parser.error('Invalid stride, resolution, tolerance or confidence')

    import torch
    from PIL import Image
    from capture_processing.utils.nvdiff_render import PartRenderer

    subject = args.subject_root.expanduser().resolve()
    params = (args.params or subject / FIT_FILES[args.fit]).resolve()
    model = (args.smplx_model or default_model(subject, args.fit)).resolve()
    output = (args.output_dir or PROJECT / 'outputs/smplx_semantic_diagnostics' / subject.name / args.fit).resolve()
    (output / 'overlays').mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f'Fit {params}\nModel {model}\nOutput {output}', flush=True)

    vertices, joints, faces, weights, ids = load_fit(params, model, device)
    renderer = PartRenderer(faces, face_parts(faces, vertex_parts(weights)), BACKGROUND, device)
    calibration = json.loads((subject / 'calibration.json').read_text())
    cameras = sorted(args.cameras or calibration)
    missing = [c for c in cameras if c not in calibration]
    if missing:
        parser.error(f'Cameras not in calibration.json: {missing}')
    selected = ids if args.frame_range is None else ids[(ids >= args.frame_range[0]) & (ids < args.frame_range[1])]
    selected = selected[::args.frame_stride][:args.max_frames]
    items = inventory(subject, selected, cameras)
    if not items:
        raise SystemExit(f'No frames with semantic labels and masks under {subject}')
    native = {}
    for _, views in items:
        for camera, label, _, _ in views:
            if camera not in native:
                with Image.open(label) as image:
                    native[camera] = image.size
    sizes = {camera: resize_to_long_edge(*size, args.long_edge) for camera, size in native.items()}
    cams = camera_tensors(calibration, list(native), native, sizes, device)
    index_of = {int(frame): i for i, frame in enumerate(ids)}

    loader = torch.utils.data.DataLoader(FrameViews(items, sizes), batch_size=1, collate_fn=_single,
                                         num_workers=args.workers, prefetch_factor=2 if args.workers else None)
    view_frames, view_cameras, scalars, confusion, areas = [], [], [], [], []
    with torch.inference_mode():
        for step, (frame, loaded) in enumerate(loader):
            for camera, s, c, a in evaluate_views(renderer, vertices[index_of[frame]], loaded, cams, args, device):
                view_frames.append(frame)
                view_cameras.append(camera)
                scalars.append(s)
                confusion.append(c)
                areas.append(a)
            if step % 25 == 0:
                print(f'Frame {step + 1}/{len(items)} ({frame})', flush=True)
    scalars, confusion, areas = np.array(scalars), np.array(confusion), np.array(areas)
    view_frames = np.array(view_frames)
    frames = [frame for frame, _ in items]
    np.savez_compressed(output / 'views.npz', frame_ids=view_frames, cameras=np.array(view_cameras),
                        scalars=scalars, scalar_names=np.array(SCALARS), confusion=confusion,
                        rendered_part_px=areas, parts=np.array(PARTS))

    rows = [index_of[f] for f in frames]
    jitter = {'body': joint_jitter(joints[:, BODY_JOINTS], ids)[rows], 'hands': joint_jitter(joints[:, HAND_JOINTS], ids)[rows]}
    reprojection = None
    diagnostics = subject / f'{args.fit}_fit_diagnostics.json'
    if args.params is None and diagnostics.is_file():
        values = json.loads(diagnostics.read_text()).get('metrics', {}).get('reprojection_error', {}).get('per_frame')
        if values is not None and len(values) == len(ids):
            reprojection = np.array([np.nan if v is None else v for v in values], float)[rows]
    settings = {'subject': subject.name, 'subject_root': str(subject), 'params': str(params), 'model': str(model),
                'cameras': list(native), 'frame_stride': args.frame_stride, 'long_edge': args.long_edge,
                'tolerance_px': args.tolerance_px, 'min_confidence': args.min_confidence,
                'min_part_px': args.min_part_px, 'outlier_z': args.outlier_z, 'overlays': args.overlays,
                'hands_flat': hands_flat(params), 'parts': list(PARTS)}
    report = build_report(args.fit, frames, view_frames, view_cameras, scalars, confusion, jitter, reprojection, settings)
    per_view = report.pop('_per_view')

    # Overlays: the worst camera of each worst frame.
    view_score = (np.nan_to_num(per_view['outside_fraction']) + np.nan_to_num(per_view['uncovered_skin_fraction'])
                  + np.nan_to_num(1 - per_view['part_agreement']))
    lut = fine_label_lut()
    item_of = dict(items)
    overlays = []
    with torch.inference_mode():
        for frame in report['worst_frames']:
            candidates = np.nonzero(view_frames == frame)[0]
            best = candidates[np.argmax(view_score[candidates])]
            camera = view_cameras[best]
            view = next(v for v in item_of[frame] if v[0] == camera)
            loaded = [(camera, *load_view(view[1], view[2], view[3], sizes[camera], lut))]
            (_, m), = evaluate_views(renderer, vertices[index_of[frame]], loaded, cams, args, device, maps=True)
            m = {k: v[0].cpu().numpy() for k, v in m.items()}
            image_path = media_path(subject / 'images', camera, frame, 'color')
            if image_path is None:
                image = np.zeros((*m['mask'].shape, 3), np.uint8)
            else:
                with Image.open(image_path) as source:
                    source.draft('RGB', sizes[camera])
                    image = np.asarray(source.convert('RGB').resize(sizes[camera], Image.BILINEAR))
            name = f'{frame:08d}_{camera}.png'
            write_overlay(output / 'overlays' / name, image, m['rendered'], m['label'], m)
            overlays.append(name)
    report['overlays'] = overlays
    report = _finite(report)
    write_summary(output / 'summary.md', report)
    (output / 'report.json').write_text(json.dumps(report, indent=1, allow_nan=False) + '\n')
    print(f'Wrote {output / "summary.md"}', flush=True)


if __name__ == '__main__':
    main()
