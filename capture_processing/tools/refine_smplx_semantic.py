"""Refine the confidence-filtered SMPL-X fit against semantic part labels.

Starts from the confidence-filtered fit and optimises per-frame pose, hands and
translation; body shape stays frozen. Steps per chunk of frames:
1. Limb segments that are flipped or twisted relative to multiview-triangulated
   MAMMA landmarks are reset by a rigid alignment (gradients cannot undo them).
2. Optimisation of
   * semantic: rendered body parts vs labelled visible skin/footwear, and
     background outside the capture mask (clothing is never a target);
   * MAMMA's cached dense 2D landmarks and their triangulated 3D positions;
   * staying close to the starting fit and smooth corrections (the motion
     itself is not smoothed).
3. Hands and feet (when the subject has Sapiens2 keypoints): wrists, fingers,
   ankles and toes are refined against bone directions triangulated from the
   keypoints, with the rest of the body fixed (utils/extremity_fit.py). With
   WiLoR hand reconstructions (utils/wilor_hands.py), the finger rotations are
   also pulled towards WiLoR's, fused over the training cameras.
4. Optional safety check (--safety-tolerance): a frame keeps the confidence fit
   if the refined pose matches the labels and mask worse in its views.
Whole sequences are processed in overlapping chunks whose overlaps are blended.
With --holdout-every N, every Nth camera is excluded for evaluation.
Writes only to --output-dir. Run in the MAMMA environment on a GPU.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from capture_processing.tools.diagnose_smplx_semantic import (
    _single, camera_tensors, default_model, inventory, load_fit, load_view)
from capture_processing.utils.camera import resize_to_long_edge, world_to_camera
from capture_processing.utils.fit_metrics import FIT_FILES, dense_reprojection, landmark_matrix
from capture_processing.utils.semantic_losses import acceleration, encode_targets, robust_reprojection, semantic_loss
from capture_processing.utils.silhouette_metrics import PROJECT
from capture_processing.utils.smplx_parts import NP, fine_label_lut, vertex_parts

POSE_FIELDS = {'global_orient': 3, 'body_pose': 63, 'left_hand_pose': 45, 'right_hand_pose': 45}
OUTPUT = 'smpl_params_semantic.npz'


class TargetViews:
    """torch Dataset: one view's encoded targets at working resolution."""

    def __init__(self, views, sizes, tolerance_px, min_confidence):
        self.views, self.sizes = views, sizes
        self.tolerance_px, self.min_confidence = tolerance_px, min_confidence
        self.lut = fine_label_lut()

    def __len__(self):
        return len(self.views)

    def __getitem__(self, index):
        frame, camera, label, confidence, mask = self.views[index]
        parts, conf, binary = load_view(label, confidence, mask, self.sizes[camera], self.lut)
        return index, encode_targets(parts, conf, binary, self.tolerance_px, self.min_confidence)


def landmark_config(subject):
    run_args = sorted((subject / 'mamma_confidence_output' / 'ma_3d').glob('*/*/images/run_args.json'))
    if len(run_args) != 1:
        raise SystemExit('Expected one confidence-fit run_args.json for the landmark cache')
    return json.loads(run_args[0].read_text())


def landmark_data(subject, cameras, rows, matrix_path=None):
    """MAMMA dense 2D landmarks [F,C,512,2] (native px), weights [F,C,512], vertex map [512,V].

    Invalid observations (visibility < 0.5, nonfinite, unset) get zero weight.
    """
    import torch
    config = landmark_config(subject)
    start = int(config.get('start_frame') or 0)
    points, weights = [], []
    for camera in cameras:
        with np.load(Path(config['ma_2d_dir']) / config['seq_name'] / f'{camera}.npz', allow_pickle=True) as data:
            observed = data['landmarks'][np.asarray(rows) + start, 0]
            visibility = (data['visibilities'][np.asarray(rows) + start, 0] if 'visibilities' in data.files
                          else np.ones(observed.shape[:2]))
        xy = observed[..., :2]
        valid = np.isfinite(xy).all(-1) & np.isfinite(visibility) & (visibility >= .5) & (xy.sum(-1) > 0)
        points.append(np.where(valid[..., None], xy, 0))
        weights.append(np.where(valid, visibility, 0))
    matrix = landmark_matrix(config['downsampled_verts'], matrix_path)
    return (torch.as_tensor(np.stack(points, 1), dtype=torch.float32),
            torch.as_tensor(np.stack(weights, 1), dtype=torch.float32),
            torch.as_tensor(matrix, dtype=torch.float32))


def project(points, K, R, T):
    """points [F,N,3], cameras [C,...] -> pixels [F,C,N,2] and depth [F,C,N]."""
    import torch
    camera = torch.einsum('cij,fnj->fcni', R, points) + T[None, :, None]
    pixels = torch.einsum('cij,fcnj->fcni', K, camera)
    depth = pixels[..., 2]
    return pixels[..., :2] / depth.clamp_min(1e-4)[..., None], depth


def chunk_rows(count, size, overlap):
    """Overlapping [start, stop) index ranges covering range(count)."""
    if count <= size:
        return [(0, count)]
    step = max(1, size - overlap)
    chunks, start = [], 0
    while True:
        stop = min(count, start + size)
        if count - stop < max(3, overlap):  # absorb a short tail
            stop = count
        chunks.append((start, stop))
        if stop == count:
            return chunks
        start += step


def blend_rotvecs(a, b, t):
    """Per-row rotation interpolation of axis-angle arrays [N, 3k] from a (t=0) to b (t=1)."""
    from scipy.spatial.transform import Rotation
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    shape = a.shape
    ra, rb = Rotation.from_rotvec(a.reshape(-1, 3)), Rotation.from_rotvec(b.reshape(-1, 3))
    weights = np.repeat(np.asarray(t, np.float64), shape[1] // 3)
    blended = ra * Rotation.from_rotvec((ra.inv() * rb).as_rotvec() * weights[:, None])
    return blended.as_rotvec().reshape(shape).astype(np.float32)


def blend_chunks(chunks, results, count, names):
    """Combine per-chunk parameters; overlaps fade linearly from one chunk to the next."""
    merged = {name: np.zeros((count, results[0][name].shape[1]), np.float32) for name in names}
    covered = np.zeros(count, bool)
    for (start, stop), values in zip(chunks, results):
        overlap = np.nonzero(covered[start:stop])[0]
        fresh = np.nonzero(~covered[start:stop])[0]
        for name in names:
            merged[name][start + fresh] = values[name][fresh]
        if len(overlap):
            t = (np.arange(len(overlap)) + 1) / (len(overlap) + 1)
            for name in names:
                old, new = merged[name][start + overlap], values[name][overlap]
                merged[name][start + overlap] = (old + t[:, None] * (new - old) if name == 'transl'
                                                 else blend_rotvecs(old, new, t))
        covered[start:stop] = True
    return merged


def setup(args, device):
    """Subject-wide state shared by all chunks."""
    import torch
    from PIL import Image
    subject = args.subject_root.expanduser().resolve()
    params = (args.params or subject / FIT_FILES['smplx_confidence']).resolve()
    data = dict(np.load(params, allow_pickle=False))
    ids = np.asarray(data.get('frame_ids', np.arange(len(data['global_orient']))), np.int64)
    calibration = json.loads((subject / 'calibration.json').read_text())
    cameras = sorted(calibration)
    every = args.holdout_every
    held_out = [c for i, c in enumerate(cameras) if every and i % every == every - 1]
    train = [c for c in cameras if c not in held_out]
    native = {}
    for camera in cameras:
        labels = sorted((subject / 'semantic_parsing' / 'detailed' / camera).glob('*.png'))
        if labels:
            with Image.open(labels[0]) as image:
                native[camera] = image.size
    if not native:
        raise SystemExit(f'No semantic labels under {subject / "semantic_parsing"}')
    sizes = {camera: resize_to_long_edge(*size, args.long_edge) for camera, size in native.items()}
    if len(set(sizes.values())) != 1:
        raise SystemExit('Semantic refinement expects one image size across cameras')
    native_all = {c: native.get(c, next(iter(native.values()))) for c in cameras}
    full = camera_tensors(calibration, cameras, native_all, native_all, device)
    return SimpleNamespace(
        subject=subject, params=params, data=data, ids=ids, calibration=calibration, cameras=cameras,
        held_out=held_out, train=[c for c in train if c in native], native=native, sizes=sizes,
        size=next(iter(sizes.values())), cams=camera_tensors(calibration, [c for c in train if c in native], native, sizes, device),
        K_all=torch.stack([full[c][0] for c in cameras]), R_all=torch.stack([full[c][1] for c in cameras]),
        T_all=torch.stack([full[c][2] for c in cameras]),
        model_path=(args.smplx_model or default_model(subject, 'smplx_confidence')).resolve(),
        keypoints=(subject / 'sapiens_keypoints' / 'manifest.json').is_file(),
        wilor=(subject / 'wilor_hands' / 'manifest.json').is_file())


def refine_rows(ctx, rows, args, device, rng):
    """Refine fit rows (consecutive frames). Returns (values per optimised field, report)."""
    import torch
    import smplx
    import nvdiffrast.torch as dr
    from capture_processing.utils.mamma_confidence import triangulate_confident
    from capture_processing.utils.nvdiff_render import clip_positions
    from capture_processing.utils.smplx_hands import hands_flat

    data, train, cams = ctx.data, ctx.train, ctx.cams
    frames = ctx.ids[rows]
    F = len(rows)
    width, height = ctx.size

    # Semantic targets for training views, kept on the GPU.
    items = inventory(ctx.subject, frames, train)
    frame_row = {int(f): i for i, f in enumerate(frames)}
    camera_col = {c: i for i, c in enumerate(train)}
    view_list = [(frame, camera, label, conf, mask) for frame, views in items for camera, label, conf, mask in views
                 if camera in camera_col]
    target = torch.full((F, len(train), height, width), 255, dtype=torch.uint8, device=device)
    weight = torch.zeros((F, len(train), height, width), dtype=torch.float16, device=device)
    available = torch.zeros((F, len(train)), dtype=torch.bool)
    loader = torch.utils.data.DataLoader(TargetViews(view_list, ctx.sizes, args.tolerance_px, args.min_confidence),
                                         batch_size=1, collate_fn=_single, num_workers=args.workers)
    began = time.time()
    for index, (t, w) in loader:
        frame, camera = view_list[index][:2]
        i, j = frame_row[frame], camera_col[camera]
        target[i, j] = torch.as_tensor(t, device=device)
        weight[i, j] = torch.as_tensor(w.astype(np.float32), device=device).half()
        available[i, j] = True
    print(f'Frames {frames[0]}..{frames[-1]}: loaded {int(available.sum())} training views in {time.time() - began:.0f}s', flush=True)

    # Landmarks for all cameras: training ones constrain, held-out ones evaluate.
    landmarks, landmark_weight, landmark_map = (t.to(device) for t in landmark_data(ctx.subject, ctx.cameras, rows, args.landmark_matrix))
    train_idx = torch.tensor([ctx.cameras.index(c) for c in train], device=device)
    held_idx = torch.tensor([ctx.cameras.index(c) for c in ctx.held_out], device=device, dtype=torch.long)
    K_all, R_all, T_all = ctx.K_all, ctx.R_all, ctx.T_all
    extrinsics = torch.cat([R_all, T_all[..., None]], -1).double()
    triangulated, triangulated_ok = triangulate_confident(
        [landmarks[:, i].double() for i in train_idx.tolist()],
        [K_all[i].double().expand(F, 3, 3) for i in train_idx.tolist()],
        [extrinsics[i].expand(F, 3, 4) for i in train_idx.tolist()],
        [landmark_weight[:, i].double() for i in train_idx.tolist()],
        visibility_threshold=.5, max_reprojection_px=50.)
    triangulated, triangulated_ok = triangulated.float(), triangulated_ok.to(device)

    # SMPL-X with frozen shape; optimise residuals on pose, hands and translation.
    flat = hands_flat(ctx.params)
    betas = torch.as_tensor(np.asarray(data['betas'], np.float32).reshape(1, -1), device=device)
    expression = torch.as_tensor(np.asarray(data['expression'], np.float32)[rows], device=device)
    model = smplx.SMPLX(model_path=str(ctx.model_path), gender='neutral', use_pca=False, flat_hand_mean=flat,
                        num_betas=betas.shape[1], num_expression_coeffs=expression.shape[1], batch_size=F).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    start_values = {name: torch.as_tensor(np.asarray(data[name], np.float32)[rows], device=device)
                    for name in (*POSE_FIELDS, 'transl', 'jaw_pose')}
    initial = dict(start_values)
    optimised = [n for n in POSE_FIELDS if not (args.no_hands and 'hand' in n)] + ['transl']
    faces = torch.as_tensor(np.asarray(model.faces, np.int32), device=device)
    part_colors = torch.nn.functional.one_hot(torch.as_tensor(vertex_parts(model.lbs_weights.cpu().numpy()), device=device).long(), NP).float()
    context = dr.RasterizeCudaContext(device=device)

    def posed(values, all_joints=False):
        out = model(betas=betas.expand(F, -1), expression=expression, **values)
        return out.vertices, (out.joints if all_joints else out.joints[:, :55])

    def render(vertices, cameras_index):
        """Soft part images [B,H,W,NP] for training cameras; vertices [V,3] (one frame) or [B,V,3] (one per view)."""
        K = torch.stack([cams[train[c]][0] for c in cameras_index])
        R = torch.stack([cams[train[c]][1] for c in cameras_index])
        T = torch.stack([cams[train[c]][2] for c in cameras_index])
        clip = clip_positions(vertices, K, R, T, height, width).contiguous()
        rast, _ = dr.rasterize(context, clip, faces, (height, width))
        rendered, _ = dr.interpolate(part_colors, rast, faces)
        return dr.antialias(rendered.contiguous(), rast, clip, faces)

    def frame_loss(vertices, f):
        """Semantic loss of frame f over all its training views (None without views)."""
        views = torch.nonzero(available[f]).flatten()
        if len(views) == 0:
            return None
        index = views.to(device)
        with torch.no_grad():
            return float(semantic_loss(render(vertices[f], views.tolist()), target[f, index], weight[f, index]))

    def landmark_errors(vertices, camera_index):
        with torch.no_grad():
            points = torch.einsum('kv,fvc->fkc', landmark_map, vertices)
            pixels, depth = project(points, K_all[camera_index], R_all[camera_index], T_all[camera_index])
            w = landmark_weight[:, camera_index] * (depth > 0)
            error = (pixels - landmarks[:, camera_index]).norm(dim=-1)
            return ((error * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1)).cpu().numpy()

    with torch.no_grad():
        vertices0, joints0 = posed(start_values)
    before = {'train_landmark_px': landmark_errors(vertices0, train_idx),
              'heldout_landmark_px': landmark_errors(vertices0, held_idx) if len(ctx.held_out) else None}

    # 1. Undo flipped or twisted limb segments; gradients cannot rotate through them.
    corrections = []
    if not args.no_reinit_limbs:
        from capture_processing.utils.limb_reinit import reinitialise_limbs
        landmark_joints = model.lbs_weights.argmax(1)[landmark_map.argmax(1)].cpu().numpy()

        def landmark_positions(body_pose):
            with torch.no_grad():
                values = dict(initial, body_pose=torch.as_tensor(body_pose, dtype=torch.float32, device=device))
                return torch.einsum('kv,fvc->fkc', landmark_map, posed(values)[0]).cpu().numpy()

        def accept(f, old_row, new_row):
            # Optional: landmarks can agree across views and still be wrong; the images decide.
            if not available[f].any():
                return False, {'semantic_before': None, 'semantic_after': None}
            losses = []
            for row in (old_row, new_row):
                body_pose = initial['body_pose'].clone()
                body_pose[f] = torch.as_tensor(row, dtype=torch.float32, device=device)
                with torch.no_grad():
                    losses.append(frame_loss(posed(dict(initial, body_pose=body_pose))[0], f))
            return losses[1] < losses[0] * (1 - args.reinit_min_gain), {'semantic_before': round(losses[0], 5),
                                                                         'semantic_after': round(losses[1], 5)}

        new_pose, corrections = reinitialise_limbs(
            landmark_positions, initial['global_orient'].cpu().numpy(),
            initial['body_pose'].cpu().numpy(), model.parents.cpu().numpy(), landmark_joints,
            triangulated.cpu().numpy(), triangulated_ok.cpu().numpy(),
            accept=accept if args.reinit_min_gain is not None else None, min_points=args.reinit_min_points,
            offset_angle=args.reinit_offset_angle, offset_cm=args.reinit_offset_cm)
        initial['body_pose'] = torch.as_tensor(new_pose, dtype=torch.float32, device=device)
        for item in corrections:
            item['frame_id'] = int(frames[item.pop('frame_index')])
        kept = sum(item['accepted'] for item in corrections)
        print(f'Limb resets: {kept} kept, {len(corrections) - kept} rejected', flush=True)

    # 2. Optimisation. Smooth the correction, not the motion: fast movement must survive.
    delta = {name: torch.zeros_like(initial[name], requires_grad=True) for name in optimised}
    optimizer = torch.optim.Adam([{'params': [delta[n] for n in optimised if n != 'transl'], 'lr': args.lr},
                                  {'params': [delta['transl']], 'lr': args.lr * .1}])

    def current():
        return {name: initial[name] + delta[name] if name in delta else initial[name] for name in initial}
    with torch.no_grad():
        _, joints_start = posed(initial)
    log = []
    began = time.time()
    def sampled_semantic(vertices):
        """Semantic loss on a random subset of frames and training views."""
        f_pick = torch.as_tensor(rng.choice(F, min(F, args.frames_per_step), replace=False), dtype=torch.long)
        c_pick = torch.as_tensor(rng.choice(len(train), min(len(train), args.cameras_per_step), replace=False), dtype=torch.long)
        ff, cc = torch.meshgrid(f_pick, c_pick, indexing='ij')
        ff, cc = ff.reshape(-1), cc.reshape(-1)
        keep = available[ff, cc]
        ff, cc = ff[keep], cc[keep]
        if not len(ff):
            return vertices.sum() * 0
        ff, cc = ff.to(device), cc.to(device)
        return semantic_loss(render(vertices[ff], cc.tolist()), target[ff, cc], weight[ff, cc])

    for step in range(args.iterations):
        vertices, joints = posed(current())
        loss_semantic = sampled_semantic(vertices)
        points = torch.einsum('kv,fvc->fkc', landmark_map, vertices)
        pixels, depth = project(points, K_all[train_idx], R_all[train_idx], T_all[train_idx])
        loss_landmarks = robust_reprojection(pixels, landmarks[:, train_idx], landmark_weight[:, train_idx] * (depth > 0))
        distance = (points - triangulated).norm(dim=-1)[triangulated_ok]
        loss_landmarks_3d = (((distance.square() + args.huber_3d ** 2).sqrt() - args.huber_3d).mean() / args.huber_3d
                             if distance.numel() else vertices.sum() * 0)
        pose_change = torch.cat([delta[n] for n in optimised if n != 'transl'], -1)
        loss_pose = pose_change.square().sum(-1).mean()
        loss_transl = delta['transl'].square().sum(-1).mean()
        loss_accel = acceleration(joints - joints_start)
        loss = (args.w_semantic * loss_semantic + args.w_landmarks * loss_landmarks
                + args.w_landmarks_3d * loss_landmarks_3d + args.w_pose_prior * loss_pose
                + args.w_transl_prior * loss_transl + args.w_acceleration * loss_accel)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        terms = {'step': step, 'total': loss.item(), 'semantic': loss_semantic.item(), 'landmarks': loss_landmarks.item(),
                 'landmarks_3d': loss_landmarks_3d.item(), 'pose_prior': loss_pose.item(),
                 'transl_prior': loss_transl.item(), 'acceleration': loss_accel.item()}
        log.append(terms)
        if step % 50 == 0 or step == args.iterations - 1:
            print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in terms.items()), flush=True)
    print(f'Optimised in {time.time() - began:.0f}s', flush=True)

    refined = {name: value.detach() for name, value in current().items()}

    # 3. Hands and feet against Sapiens2 keypoints; the rest of the body stays fixed.
    extremities = None
    if ctx.keypoints and not args.no_extremities:
        extremities = refine_extremities(ctx, frames, refined, start_values, posed, sampled_semantic, args, device)
        refined = extremities.pop('values')
        if 'left_hand_pose' in refined and 'left_hand_pose' not in optimised:
            optimised += [n for n in ('left_hand_pose', 'right_hand_pose') if n not in optimised]

    # 4. Safety check against the starting fit on the training views.
    with torch.no_grad():
        vertices1, joints1 = posed(refined)
    reverted = []
    if args.safety_tolerance is not None:
        for f in range(F):
            old, new = frame_loss(vertices0, f), frame_loss(vertices1, f)
            if old is not None and new is not None and new > old * (1 + args.safety_tolerance):
                reverted.append(int(frames[f]))
                for name in optimised:
                    refined[name][f] = start_values[name][f]
        if reverted:
            print(f'Safety check kept the starting fit in {len(reverted)} frames: {reverted}', flush=True)
            with torch.no_grad():
                vertices1, joints1 = posed(refined)
    after = {'train_landmark_px': landmark_errors(vertices1, train_idx),
             'heldout_landmark_px': landmark_errors(vertices1, held_idx) if len(ctx.held_out) else None}

    def stats(values):
        return None if values is None else {'mean': float(np.mean(values)), 'median': float(np.median(values)),
                                            'max': float(np.max(values))}
    change = {name: float((refined[name] - start_values[name]).norm(dim=-1).mean()) for name in optimised}
    report = {'frames': [int(frames[0]), int(frames[-1])],
              'landmarks_before': {k: stats(v) for k, v in before.items()},
              'landmarks_after': {k: stats(v) for k, v in after.items()},
              'per_frame_landmarks': {'frame_ids': frames.tolist(),
                                      **{f'{k}_{when}': (None if v is None else np.round(v, 3).tolist())
                                         for when, values in (('before', before), ('after', after)) for k, v in values.items()}},
              'mean_change': change, 'limb_reinitialisations': corrections, 'safety_reverted_frames': reverted,
              'extremities': extremities,
              'joint_acceleration_before': float(acceleration(joints0).item()),
              'joint_acceleration_after': float(acceleration(joints1).item()),
              'loss_first': log[0] if log else None, 'loss_last': log[-1] if log else None}
    return {name: refined[name].cpu().numpy() for name in optimised}, report


def rotation_matrices(rotvec):
    """Axis-angle [...,3] -> rotation matrices [...,3,3] (torch, differentiable)."""
    import torch
    angle = rotvec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z = (rotvec / angle).unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).view(*rotvec.shape[:-1], 3, 3)
    eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand(K.shape)
    return eye + torch.sin(angle)[..., None] * K + (1 - torch.cos(angle)[..., None]) * (K @ K)


def wilor_targets(ctx, frames, hands, args, device):
    """{hand pose name: (goal rotations [F,15,3,3], present [F])} from WiLoR fused over the training cameras.

    Targets are in the flat-hand convention; the returned offsets map the fit's
    hand pose to it (zero for flat fits, else MANO's mean hand).
    """
    import torch
    from capture_processing.utils.smplx_hands import hands_flat
    from capture_processing.utils.wilor_hands import fuse_hand_targets
    train_index = [ctx.cameras.index(c) for c in ctx.train]
    fused = fuse_hand_targets(ctx.subject, ctx.train, ctx.R_all[train_index].double().cpu().numpy(), frames,
                              max_deg=args.wilor_max_deg)
    targets = {}
    for name in hands:
        pose, present = fused[name.split('_')[0]]
        targets[name] = (rotation_matrices(torch.as_tensor(pose, device=device)), torch.as_tensor(present, device=device))
    flat = hands_flat(ctx.params)
    with np.load(ctx.model_path, allow_pickle=False) as model_file:
        offsets = {f'{side}_hand_pose': torch.zeros(45, device=device) if flat else
                   torch.as_tensor(model_file[key].reshape(45), dtype=torch.float32, device=device)
                   for side, key in (('left', 'hands_meanl'), ('right', 'hands_meanr'))}
    return targets, offsets


def refine_extremities(ctx, frames, values, start_values, posed, sampled_semantic, args, device):
    """Refine wrists, fingers, ankles and toes against triangulated Sapiens2 bone directions.

    values: the body-stage result (torch, per field). Returns a report with the
    refined values under 'values' and bone angle errors (degrees) for the
    starting fit, the body stage and this stage, on the training cameras'
    triangulation and, with held-out cameras, on their own 2D keypoints.
    """
    import torch
    from capture_processing.utils import extremity_fit as ef
    from capture_processing.utils.sapiens_keypoints import load_keypoints

    kinds = {'all': ('hand', 'foot'), 'hands': ('hand',), 'feet': ('foot',)}[args.extremities]
    chosen = tuple(e for e in ef.EXTREMITIES if e.name.split('_')[1] in kinds)
    smplx_pairs, keypoint_pairs = ef.smplx_bones(chosen), ef.sapiens_bones(chosen)
    owner = ef.bone_extremity(chosen)
    points, weights = load_keypoints(ctx.subject, ctx.cameras, frames)
    train_index = [ctx.cameras.index(c) for c in ctx.train]
    held_index = [ctx.cameras.index(c) for c in ctx.held_out]
    K = ctx.K_all.double().cpu().numpy()
    R = ctx.R_all.double().cpu().numpy()
    T = ctx.T_all.double().cpu().numpy()
    P = np.einsum('cij,cjk->cik', K, np.concatenate([R, T[..., None]], -1))
    used = ef.keypoint_indices(chosen)
    X = np.zeros((len(frames), points.shape[2], 3))
    ok = np.zeros((len(frames), points.shape[2]), bool)
    X[:, used], ok[:, used], _ = ef.triangulate_keypoints(
        points[:, train_index][:, :, used], weights[:, train_index][:, :, used], P[train_index],
        threshold=args.keypoint_threshold, min_views=args.keypoint_min_views)

    with torch.no_grad():
        joints_body = posed(values, all_joints=True)[1]
    rest = np.median(np.linalg.norm((joints_body[:, smplx_pairs[:, 1]] - joints_body[:, smplx_pairs[:, 0]]).cpu().numpy(), axis=-1), 0)
    target_np, valid_np = ef.bone_targets(chosen, X, ok, rest)
    target = torch.as_tensor(target_np, dtype=torch.float32, device=device)
    valid = torch.as_tensor(valid_np, device=device)
    pairs = torch.as_tensor(smplx_pairs, device=device)

    # Only the extremities' own joints move: masks on the body pose and the hand poses.
    body_mask = torch.zeros(63, device=device)
    for e in chosen:
        for joint in e.body_joints:
            body_mask[3 * (joint - 1):3 * joint] = 1
    hands = [e.hand_pose for e in chosen if e.hand_pose]
    names = ['body_pose', *hands]
    delta = {name: torch.zeros_like(values[name], requires_grad=True) for name in names}
    optimizer = torch.optim.Adam(list(delta.values()), lr=args.extremity_lr)
    with np.load(ctx.model_path, allow_pickle=False) as model_file:
        axes = {f'{side}_hand_pose': torch.as_tensor(ef.finger_axes(model_file[key]), dtype=torch.float32, device=device)
                for side, key in (('left', 'hands_meanl'), ('right', 'hands_meanr'))}
    moving = torch.as_tensor(sorted({int(j) for pair in smplx_pairs for j in pair}), device=device)
    use_wilor = bool(hands) and ctx.wilor and not args.no_wilor_hands and args.w_hand_target > 0
    hand_targets, hand_offsets = wilor_targets(ctx, frames, hands, args, device) if use_wilor else ({}, {})

    def current():
        out = dict(values)
        out['body_pose'] = values['body_pose'] + delta['body_pose'] * body_mask
        for name in hands:
            out[name] = values[name] + delta[name]
        return out
    log = []
    for step in range(args.extremity_iterations):
        state = current()
        vertices, joints = posed(state, all_joints=True)
        loss_direction = ef.direction_loss(joints, pairs, target, valid)
        loss_semantic = sampled_semantic(vertices) if args.w_extremity_semantic else vertices.sum() * 0
        change = torch.cat([delta['body_pose'] * body_mask, *[delta[n] for n in hands]], -1)
        loss_prior = change.square().sum(-1).mean()
        loss_finger = sum((ef.finger_prior(state[n], axes[n]) for n in hands), vertices.sum() * 0)
        loss_accel = acceleration(joints[:, moving] - joints_body[:, moving])
        # WiLoR finger rotations: mean (1 - cos) of the rotation angle to the fused target per joint.
        loss_target = vertices.sum() * 0
        for name, (goal, present) in hand_targets.items():
            if present.any():
                rotation = rotation_matrices((state[name] + hand_offsets[name]).view(-1, 15, 3))
                cosine = ((rotation * goal).sum((-1, -2)) - 1) / 2
                loss_target = loss_target + (1 - cosine[present]).mean() / len(hand_targets)
        loss = (args.w_direction * loss_direction + args.w_extremity_semantic * loss_semantic
                + args.w_hand_target * loss_target
                + args.w_extremity_prior * loss_prior + args.w_finger_prior * loss_finger
                + args.w_extremity_acceleration * loss_accel)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        terms = {'step': step, 'direction': loss_direction.item(), 'semantic': loss_semantic.item(),
                 'prior': loss_prior.item(), 'finger': loss_finger.item(), 'acceleration': loss_accel.item(),
                 **({'hand_target': loss_target.item()} if hand_targets else {})}
        log.append(terms)
        if step % 50 == 0 or step == args.extremity_iterations - 1:
            print('extremities ' + ' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}'
                                            for k, v in terms.items()), flush=True)
    refined = {name: value.detach() for name, value in current().items()}

    def errors(state):
        with torch.no_grad():
            joints = posed(state, all_joints=True)[1].double().cpu().numpy()
        train = ef.angle_errors(joints, smplx_pairs, target_np, valid_np)
        held = (ef.projected_angle_errors(joints, smplx_pairs, keypoint_pairs, points[:, held_index],
                                          weights[:, held_index], K[held_index], R[held_index], T[held_index])
                if held_index else None)
        return train, held

    report = {'bones_valid': int(valid_np.sum()), 'bones_total': int(valid_np.size),
              'keypoints_triangulated': int(ok[:, used].sum()), 'keypoints_total': int(ok[:, used].size),
              'wilor_hand_frames': {name: int(present.sum()) for name, (_, present) in hand_targets.items()},
              'loss_first': log[0] if log else None, 'loss_last': log[-1] if log else None, 'errors': {}}
    # Sums and counts so whole-sequence reports can pool chunks.
    for when, state in (('start', start_values), ('body', values), ('extremities', refined)):
        train, held = errors(state)
        rows = {}
        for i, e in enumerate(chosen):
            bones = owner == i
            row = {'train_sum': float(np.nansum(train[:, bones])), 'train_count': int(np.isfinite(train[:, bones]).sum())}
            if held is not None:
                row.update(heldout_sum=float(np.nansum(held[..., bones])), heldout_count=int(np.isfinite(held[..., bones]).sum()))
            rows[e.name] = row
        report['errors'][when] = rows
    report['values'] = refined
    return report


def landmark_diagnostics(ctx, params, rows, args, device):
    """Per-frame dense landmark reprojection error of the fit rows in params, fit_metrics' format, all cameras."""
    import torch
    vertices = load_fit(params, ctx.model_path, device, rows)[0]
    landmarks, weights, matrix = landmark_data(ctx.subject, ctx.cameras, rows, args.landmark_matrix)
    points = torch.einsum('kv,fvc->fkc', matrix.to(device), vertices).cpu().numpy()
    views = ((camera, landmarks[:, i].numpy(), np.reshape(ctx.calibration[camera]['K'], (3, 3)),
              world_to_camera(ctx.calibration[camera]), weights[:, i].numpy()) for i, camera in enumerate(ctx.cameras))
    return dense_reprojection(points, views, 'Same observations as the MAMMA fits.')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--subject-root', type=Path, required=True)
    parser.add_argument('--frame-range', type=int, nargs=2, metavar=('START', 'STOP'),
                        help='Only frame IDs START (inclusive) to STOP (exclusive); default: the whole sequence.')
    parser.add_argument('--params', type=Path, help='Starting fit; default: the confidence-filtered fit.')
    parser.add_argument('--smplx-model', type=Path, help='SMPLX_NEUTRAL.npz; default: the model the fit used.')
    parser.add_argument('--landmark-matrix', type=Path, help="MAMMA's verts_512.pkl; default: from the fit's run_args.")
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--holdout-every', type=int, default=0, help='Hold out cameras whose index %% N == N-1; 0 uses all.')
    parser.add_argument('--chunk-frames', type=int, default=40)
    parser.add_argument('--chunk-overlap', type=int, default=8)
    parser.add_argument('--long-edge', type=int, default=512)
    parser.add_argument('--tolerance-px', type=int, default=2)
    parser.add_argument('--min-confidence', type=float, default=.6)
    parser.add_argument('--iterations', type=int, default=200, help='Per chunk.')
    # 8 frames x 10 cameras peaks at ~20 GB GPU memory (16 frames: ~39 GB), so the same setting
    # runs on the 32 GB desktop GPUs; results match the 16-frame setting within ~0.5 mm.
    parser.add_argument('--frames-per-step', type=int, default=8)
    parser.add_argument('--cameras-per-step', type=int, default=10)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--w-semantic', type=float, default=20.)
    parser.add_argument('--w-landmarks', type=float, default=1.)
    parser.add_argument('--w-landmarks-3d', type=float, default=1.,
                        help='Landmarks triangulated from the training cameras; pseudo-Huber in units of --huber-3d.')
    parser.add_argument('--huber-3d', type=float, default=.02, help='Metres.')
    parser.add_argument('--w-pose-prior', type=float, default=.2, help='Per rad^2 of summed pose change per frame.')
    parser.add_argument('--w-transl-prior', type=float, default=50., help='Per m^2 of mean translation change.')
    parser.add_argument('--w-acceleration', type=float, default=1e3,
                        help='Per m^2 of mean second difference of the joint correction (not of the motion itself).')
    parser.add_argument('--no-hands', action='store_true', help='Keep finger poses fixed in the body stage.')
    parser.add_argument('--no-extremities', action='store_true',
                        help='Skip the hand and foot stage even when the subject has Sapiens2 keypoints.')
    parser.add_argument('--extremities', choices=('all', 'hands', 'feet'), default='all')
    parser.add_argument('--extremity-iterations', type=int, default=150, help='Per chunk.')
    parser.add_argument('--extremity-lr', type=float, default=.005)
    parser.add_argument('--w-direction', type=float, default=20., help='Per unit of mean (1 - cos) bone direction error.')
    parser.add_argument('--w-extremity-semantic', type=float, default=20.)
    parser.add_argument('--w-extremity-prior', type=float, default=.2, help='Per rad^2 of summed change per frame.')
    parser.add_argument('--w-finger-prior', type=float, default=1., help='Finger hinge joints: off-axis and backward bending.')
    parser.add_argument('--w-extremity-acceleration', type=float, default=1e3)
    parser.add_argument('--no-wilor-hands', action='store_true',
                        help='Ignore the WiLoR hand reconstructions even when the subject has them.')
    parser.add_argument('--w-hand-target', type=float, default=20.,
                        help='WiLoR finger rotations, per unit of mean (1 - cos) joint rotation error. 20 tested best '
                             'on held-out cameras; 60 fit WiLoR more closely but Sapiens2 and the masks worse.')
    parser.add_argument('--wilor-max-deg', type=float, default=25.,
                        help="Views whose WiLoR hand orientation is this far from the views' robust mean are ignored.")
    parser.add_argument('--keypoint-threshold', type=float, default=30.,
                        help='Views must reproject a triangulated keypoint within this many native pixels.')
    parser.add_argument('--keypoint-min-views', type=int, default=3)
    parser.add_argument('--no-reinit-limbs', action='store_true',
                        help='Skip re-initialising flipped/twisted limb segments from triangulated landmarks.')
    parser.add_argument('--reinit-min-points', type=int, default=5, help='Landmarks a segment needs for a reset.')
    parser.add_argument('--reinit-offset-angle', type=float, default=15.,
                        help='Also reset rotations above this many degrees when the segment is far off (see --reinit-offset-cm).')
    parser.add_argument('--reinit-offset-cm', type=float, default=4.)
    parser.add_argument('--reinit-min-gain', type=float,
                        help='If set, keep a limb reset only if it lowers the training-view semantic loss by this fraction.')
    parser.add_argument('--safety-tolerance', type=float,
                        help='Optional: keep the starting fit in frames whose training-view semantic loss rises by more '
                             'than this fraction. Off by default: on subject 001 it reverted good limb resets and '
                             'left isolated frames behind their neighbours.')
    parser.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    if args.chunk_frames < 3 or not 0 <= args.chunk_overlap < args.chunk_frames:
        parser.error('--chunk-frames must be >= 3 and --chunk-overlap in [0, chunk-frames)')
    return args


def main(argv=None):
    args = parse_args(argv)
    import torch
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    ctx = setup(args, device)
    ids = ctx.ids
    if args.frame_range:
        rows = np.nonzero((ids >= args.frame_range[0]) & (ids < args.frame_range[1]))[0]
    else:
        rows = np.arange(len(ids))
    if len(rows) < 3:
        raise SystemExit('Need at least 3 fitted frames')
    name = f'{args.frame_range[0]:06d}_{args.frame_range[1]:06d}' if args.frame_range else 'all'
    output = (args.output_dir or PROJECT / 'outputs/smplx_semantic_refine' / ctx.subject.name / name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f'{len(rows)} frames, {len(ctx.train)} training and {len(ctx.held_out)} held-out cameras', flush=True)

    # Chunks never span a gap in frame IDs; each run of consecutive IDs is chunked separately.
    runs = np.split(rows, np.nonzero(np.diff(ids[rows]) != 1)[0] + 1)
    reports, merged = [], {}
    for run in runs:
        if len(run) < 3:
            continue
        chunks = chunk_rows(len(run), args.chunk_frames, args.chunk_overlap)
        results = []
        for start, stop in chunks:
            values, report = refine_rows(ctx, run[start:stop], args, device, rng)
            results.append(values)
            reports.append(report)
            torch.cuda.empty_cache()
        blended = blend_chunks(chunks, results, len(run), list(results[0]))
        for key, value in blended.items():
            merged.setdefault(key, []).append((run, value))

    refined = {k: v.copy() for k, v in ctx.data.items()}
    done = np.concatenate([run for run, _ in next(iter(merged.values()))])
    for key, parts in merged.items():
        for run, value in parts:
            refined[key][run] = value
    refined['refined_frame_ids'] = ids[done]
    refined['reverted_frame_ids'] = np.asarray(sorted({f for r in reports for f in r['safety_reverted_frames']}), np.int64)
    temporary = output / (OUTPUT + '.tmp.npz')
    np.savez(temporary, **refined)
    temporary.replace(output / OUTPUT)

    diagnostics = landmark_diagnostics(ctx, output / OUTPUT, rows, args, device)
    summary = {'subject': ctx.subject.name, 'start_params': str(ctx.params), 'model': str(ctx.model_path),
               'frames': [int(ids[rows[0]]), int(ids[rows[-1]])], 'train_cameras': ctx.train, 'heldout_cameras': ctx.held_out,
               'settings': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               'limb_resets_kept': sum(item['accepted'] for r in reports for item in r['limb_reinitialisations']),
               'safety_reverted_frames': refined['reverted_frame_ids'].tolist(),
               'reprojection_error': diagnostics, 'chunks': reports}
    pooled = {}
    for report in reports:
        for when, rows in ((report.get('extremities') or {}).get('errors') or {}).items():
            for name, row in rows.items():
                target = pooled.setdefault(when, {}).setdefault(name, {})
                for key, value in row.items():
                    target[key] = target.get(key, 0) + value
    summary['extremity_errors_deg'] = {
        when: {name: {split: (row[f'{split}_sum'] / row[f'{split}_count'] if row.get(f'{split}_count') else None)
                      for split in ('train', 'heldout') if f'{split}_count' in row}
               | {'train_bones': row['train_count'], 'heldout_bones': row.get('heldout_count')}
               for name, row in rows.items()} for when, rows in pooled.items()}
    if len(reports) == 1:  # single-window runs keep the flat layout used by the evaluation scripts
        summary.update({k: v for k, v in reports[0].items() if k != 'frames'})
    (output / 'refine_report.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(f"Limb resets kept: {summary['limb_resets_kept']}; safety-reverted frames: {len(summary['safety_reverted_frames'])}")
    print(f'Wrote {output / OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
