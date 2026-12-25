"""Fit MHR directly to MAMMA's multi-view 2D landmarks.

MAMMA detects 512 dense landmarks per view; each is a SMPL-X vertex. The official
MHR conversion assets place every SMPL-X vertex on the MHR surface (triangle +
barycentric weights), so the same detections constrain MHR without going through
a SMPL-X fit. Starts from the deterministic SMPL-X -> MHR conversion and optimises
per-frame pose with one identity and one set of scale parameters per subject.

Writes an npz in the layout of mhr_from_smplx_params.npz (default:
SUBJECT/mhr_mamma_params.npz) and a JSON report of the reprojection errors next
to it. The pipeline runs it through capture_processing.utils.mhr_mamma_fit.

usage (official MHR pixi env):
  python -m capture_processing.tools.fit_mhr_mamma --subject-root SUBJECT [--output OUT.npz]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POSE = slice(0, 136)      # root (6) + body/hand pose, incl. the *_flexible lengths
SCALE = slice(136, 204)   # 68 subject scale parameters


def load_detections(subject, cameras):
    root = next((subject / 'mamma_output/ma_2d').glob('*/*/images'))
    landmarks, weights = [], []
    for camera in cameras:
        with np.load(root / f'{camera}.npz') as data:
            landmarks.append(data['landmarks'][:, 0, :, :2])
            weights.append(data['visibilities'][:, 0])
    return np.stack(landmarks), np.stack(weights)   # (C, F, 512, 2), (C, F, 512)


def landmark_surface(mamma_repo, mhr_repo):
    """MHR triangle and barycentric weights of each of MAMMA's 512 landmarks."""
    selector = pickle.load(open(mamma_repo / 'data/body_models/downsampled_verts/verts_512.pkl', 'rb'))
    selector = np.asarray(selector)
    if not (np.allclose(selector.sum(1), 1) and ((selector > 0).sum(1) == 1).all()):
        raise ValueError('Expected MAMMA landmarks to be single SMPL-X vertices')
    vertex = selector.argmax(1)
    with np.load(mhr_repo / 'tools/mhr_smpl_conversion/assets/mhr2smplx_mapping.npz') as data:
        return data['triangle_ids'][vertex], data['baryc_coords'][vertex]


def project(points, rotation, translation, K):
    """points (F, N, 3) world metres -> (C, F, N, 2) pixels."""
    cam = torch.einsum('cij,fnj->cfni', rotation, points) + translation[:, None, None, :]
    uv = torch.einsum('cij,cfnj->cfni', K, cam)
    return uv[..., :2] / uv[..., 2:].clamp(min=1e-6), cam[..., 2]


def gmof(residual, sigma):
    squared = (residual ** 2).sum(-1)
    return sigma ** 2 * squared / (squared + sigma ** 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--subject-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Default: SUBJECT/mhr_mamma_params.npz.')
    parser.add_argument('--init', default='mhr_from_smplx_params.npz')
    parser.add_argument('--mhr-repo', type=Path, default=Path(os.environ.get('MHR_REPO', PROJECT_ROOT / 'external/MHR')))
    parser.add_argument('--mamma-repo', type=Path,
                        default=Path(os.environ.get('MAMMA_REPO_PATH', PROJECT_ROOT / 'external/mamma')))
    parser.add_argument('--holdout-every', type=int, default=6, help='Leave every n-th camera out of the fit (0: none).')
    parser.add_argument('--iterations', type=int, default=300)
    parser.add_argument('--sigma-px', type=float, default=40.)
    parser.add_argument('--min-visibility', type=float, default=0.3)
    parser.add_argument('--smooth-weight', type=float, default=1e4)
    parser.add_argument('--pose-prior-weight', type=float, default=1.)
    parser.add_argument('--limit-weight', type=float, default=1e3)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--signature', default='', help='Stage signature stored with the fit (set by the pipeline).')
    args = parser.parse_args()
    if args.output is None:
        args.output = args.subject_root / 'mhr_mamma_params.npz'

    sys.path.insert(0, str(args.mhr_repo))
    from mhr.mhr import MHR
    from capture_processing.tools.run_mhr import _load_calibration
    device = torch.device(args.device)
    subject = args.subject_root
    calibration = _load_calibration(subject / 'calibration.json')
    detection_root = next((subject / 'mamma_output/ma_2d').glob('*/*/images'))
    cameras = sorted(p.stem for p in detection_root.glob('cam*.npz') if p.stem in calibration)
    held_out = cameras[3::args.holdout_every] if args.holdout_every else []
    fit_cameras = [c for c in cameras if c not in held_out]

    init = np.load(subject / args.init)
    lod = int(init['lod'])
    model = MHR.from_files(folder=args.mhr_repo / 'assets', device=device, lod=lod).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    faces = torch.as_tensor(init['faces'].astype(np.int64), device=device)
    triangle, barycentric = landmark_surface(args.mamma_repo, args.mhr_repo)
    corners = faces[torch.as_tensor(triangle, device=device)]                    # (512, 3)
    barycentric = torch.as_tensor(barycentric, dtype=torch.float32, device=device)

    names = list(model.character.parameter_transform.names)
    lower = torch.full((204,), -1e9, device=device)
    upper = torch.full((204,), 1e9, device=device)
    for limit in model.character.parameter_limits:
        index = limit.data.minmax.model_parameter_index
        if index < 204:
            lower[index], upper[index] = limit.data.minmax.min, limit.data.minmax.max

    def tensors(cams):
        R = torch.tensor(np.stack([calibration[c]['world_to_cam'][:3, :3] for c in cams]), dtype=torch.float32, device=device)
        t = torch.tensor(np.stack([calibration[c]['world_to_cam'][:3, 3] for c in cams]), dtype=torch.float32, device=device)
        K = torch.tensor(np.stack([calibration[c]['K'] for c in cams]), dtype=torch.float32, device=device)
        uv, w = load_detections(subject, cams)
        w = np.where(w >= args.min_visibility, w, 0.)
        return R, t, K, torch.tensor(uv, dtype=torch.float32, device=device), torch.tensor(w, dtype=torch.float32, device=device)

    fit_view = tensors(fit_cameras)
    held_view = tensors(held_out) if held_out else None

    params0 = torch.tensor(init['lbs_model_params'], dtype=torch.float32, device=device)
    pose = params0[:, POSE].clone().requires_grad_(True)
    scale = params0[:, SCALE].median(0).values.clone().requires_grad_(True)
    identity = torch.tensor(np.median(init['identity_coeffs'], 0), dtype=torch.float32, device=device)[None].clone().requires_grad_(True)
    expression = torch.tensor(init['face_expr_coeffs'], dtype=torch.float32, device=device)
    pose_init = pose.detach().clone()
    frames = len(params0)

    def landmarks(pose, scale, identity):
        params = torch.cat([pose, scale[None].expand(frames, -1)], 1)
        vertices, _ = model(identity_coeffs=identity.expand(frames, -1), model_parameters=params,
                            face_expr_coeffs=expression)
        vertices = vertices / 100.                                           # cm -> m (world)
        return (vertices[:, corners] * barycentric[None, :, :, None]).sum(2)  # (F, 512, 3)

    def reprojection(points, view):
        R, t, K, uv, w = view
        predicted, depth = project(points, R, t, K)
        error = (predicted - uv).norm(dim=-1)
        valid = (w > 0) & (depth > 0)
        return error, valid

    def report(tag, points):
        out = {}
        for name, view in (('fit', fit_view), ('held_out', held_view)):
            if view is None:
                continue
            error, valid = reprojection(points, view)
            values = error[valid]
            out[name] = {'median_px': float(values.median()), 'mean_px': float(values.mean()),
                         'p90_px': float(values.quantile(.9))}
        print(tag, json.dumps(out), flush=True)
        return out

    with torch.no_grad():
        before = report('init (converted)', landmarks(pose, scale, identity))

    groups = [{'params': [pose], 'lr': 3e-3}, {'params': [scale], 'lr': 3e-3}, {'params': [identity], 'lr': 1e-2}]
    optimizer = torch.optim.Adam(groups)
    started = time.time()
    for step in range(args.iterations):
        if step == args.iterations // 2:
            for group in optimizer.param_groups:
                group['lr'] *= .3
        optimizer.zero_grad()
        points = landmarks(pose, scale, identity)
        R, t, K, uv, w = fit_view
        predicted, depth = project(points, R, t, K)
        data = (w * gmof(predicted - uv, args.sigma_px)).sum() / w.sum().clamp(min=1)
        accel = points[2:] - 2 * points[1:-1] + points[:-2]
        smooth = (accel ** 2).sum(-1).mean()
        params = torch.cat([pose, scale[None].expand(frames, -1)], 1)
        limit = ((params - upper).clamp(min=0) ** 2 + (lower - params).clamp(min=0) ** 2).sum(1).mean()
        prior = ((pose[:, 6:] - pose_init[:, 6:]) ** 2).sum(1).mean()
        shape = (identity ** 2).sum()
        loss = data + args.smooth_weight * smooth + args.limit_weight * limit \
            + args.pose_prior_weight * prior + 1e-2 * shape
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == args.iterations - 1:
            print(f'step {step}: loss {loss.item():.2f} data {data.item():.2f} smooth {smooth.item():.2e} '
                  f'limit {limit.item():.2e} prior {prior.item():.3f} ({time.time() - started:.0f}s)', flush=True)

    with torch.no_grad():
        points = landmarks(pose, scale, identity)
        after = report('direct MHR fit', points)
        error, valid = reprojection(points, fit_view)
        per_frame = torch.stack([error[:, f][valid[:, f]].median() for f in range(frames)]).cpu().numpy()
        params = torch.cat([pose, scale[None].expand(frames, -1)], 1).cpu().numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {'subject': str(subject), 'fit_cameras': fit_cameras, 'held_out_cameras': held_out,
               'before': before, 'after': after, 'args': {k: str(v) for k, v in vars(args).items()}}
    report_path = args.output.with_name('mhr_mamma_fit.json') if args.output.name == 'mhr_mamma_params.npz' \
        else args.output.with_suffix('.json')
    temporary = report_path.with_name(f'.{report_path.name}.tmp')
    temporary.write_text(json.dumps(summary, indent=2))
    temporary.replace(report_path)
    # Written last and atomically: a complete npz with the signature marks a finished fit.
    temporary = args.output.with_name(f'.{args.output.stem}.tmp.npz')
    np.savez(temporary, lbs_model_params=params.astype(np.float32),
             identity_coeffs=np.repeat(identity.detach().cpu().numpy(), frames, 0).astype(np.float32),
             face_expr_coeffs=init['face_expr_coeffs'], frame_ids=init['frame_ids'], faces=init['faces'],
             fitting_errors_px=per_frame.astype(np.float32), coordinate_system=init['coordinate_system'],
             units=init['units'], source=np.array('mamma_landmarks_direct'), backend=np.array('pytorch'),
             lod=init['lod'], complete=np.array(True), conversion_signature=np.array(args.signature))
    temporary.replace(args.output)
    print(f'Wrote {args.output}', flush=True)


if __name__ == '__main__':
    main()
