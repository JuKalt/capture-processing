"""Shared hand and foot refinement against Sapiens2 keypoints.

Hands and feet use one mechanism, configured per extremity (``EXTREMITIES``):
which joints may rotate, and which bones (pairs of Sapiens2 keypoints with
their SMPL-X counterparts) constrain them.

The constraint is the 3D *direction* of each bone, triangulated from the
cameras. Directions do not depend on where the arm or leg ends, on hand size,
or on how far a shoe sticks out beyond the bare SMPL-X foot, so they carry
only what this stage should change: the articulation of fingers and feet.

Keypoints come from views that may show only part of the body. They are
triangulated robustly (``triangulate_keypoints``): each keypoint needs
several cameras that agree, which rejects left/right swaps and guesses for
body parts outside a close-up. A bone is used only if both ends triangulate
and its length roughly matches the SMPL-X bone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from capture_processing.utils.sapiens_keypoints import BODY, FINGERS, hand_keypoints

# SMPL-X output joints of the smplx package (55 skeleton joints, then vertex
# joints: face 55-59, feet 60-65, finger tips 66-75).
SMPLX_FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
_SMPLX_HAND_ORDER = ('index', 'middle', 'pinky', 'ring', 'thumb')   # skeleton order of finger joints 25-54
SMPLX_JOINTS = {'left_ankle': 7, 'right_ankle': 8, 'left_foot': 10, 'right_foot': 11,
                'left_wrist': 20, 'right_wrist': 21,
                'left_big_toe': 60, 'left_small_toe': 61, 'left_heel': 62,
                'right_big_toe': 63, 'right_small_toe': 64, 'right_heel': 65}
for _side, _first, _tips in (('left', 25, 66), ('right', 40, 71)):
    for _f, _finger in enumerate(_SMPLX_HAND_ORDER):
        for _k in range(3):
            SMPLX_JOINTS[f'{_side}_{_finger}{_k + 1}'] = _first + 3 * _f + _k
    for _f, _finger in enumerate(SMPLX_FINGERS):
        SMPLX_JOINTS[f'{_side}_{_finger}_tip'] = _tips + _f


@dataclass(frozen=True)
class Extremity:
    name: str
    body_joints: tuple      # SMPL-X body joints (1..21) whose rotation is refined
    hand_pose: str | None   # 'left_hand_pose' / 'right_hand_pose' when the fingers are refined
    bones: tuple            # ((sapiens a, sapiens b), (smplx a, smplx b)) per bone


def _hand(side):
    names = hand_keypoints(side)
    wrist = (BODY[f'{side}_wrist'], SMPLX_JOINTS[f'{side}_wrist'])
    bones = []
    for finger, smplx_finger in zip(FINGERS, SMPLX_FINGERS):
        # Sapiens2: knuckle (third_joint), 2, 3, tip (4). SMPL-X: 1, 2, 3, tip.
        chain = [wrist] + [(names[f'{side}_{finger}{k}'], SMPLX_JOINTS[f'{side}_{smplx_finger}{n}'])
                           for k, n in (('_third_joint', 1), ('2', 2), ('3', 3), ('4', '_tip'))]
        bones += [((a[0], b[0]), (a[1], b[1])) for a, b in zip(chain, chain[1:])]
    return Extremity(f'{side}_hand', (SMPLX_JOINTS[f'{side}_wrist'],), f'{side}_hand_pose', tuple(bones))


def _foot(side):
    point = {name: (BODY[f'{side}_{name}'], SMPLX_JOINTS[f'{side}_{name}']) for name in ('heel', 'big_toe', 'small_toe')}
    pairs = (('heel', 'big_toe'), ('heel', 'small_toe'), ('big_toe', 'small_toe'))
    bones = tuple(((point[a][0], point[b][0]), (point[a][1], point[b][1])) for a, b in pairs)
    return Extremity(f'{side}_foot', (SMPLX_JOINTS[f'{side}_ankle'], SMPLX_JOINTS[f'{side}_foot']), None, bones)


EXTREMITIES = (_hand('left'), _hand('right'), _foot('left'), _foot('right'))


def keypoint_indices(extremities=EXTREMITIES):
    """Sorted Sapiens2 keypoint indices the extremities use."""
    return sorted({i for e in extremities for (a, b), _ in e.bones for i in (a, b)})


def triangulate_keypoints(points, weights, P, threshold=30., min_views=3, min_weight=.5, samples=96, seed=0):
    """Robust multi-view triangulation by consensus.

    points [F,C,K,2] px, weights [F,C,K] in [0,1], P [C,3,4] projection matrices.
    Each keypoint is triangulated from pairs of confident views (all pairs, or
    ``samples`` random ones); the pair whose point most other views reproject
    to within ``threshold`` px wins, and the point is re-solved from those
    inliers. Swapped or guessed detections in a minority of views therefore do
    not bias it. Returns X [F,K,3], ok [F,K] (>= min_views inliers) and
    inliers [F,C,K].
    """
    points = np.asarray(points, np.float64)
    weights = np.asarray(weights, np.float64)
    use = (weights >= min_weight) & np.isfinite(points).all(-1)
    points = np.nan_to_num(points)
    P = np.asarray(P, np.float64)
    count = P.shape[0]

    def solve(mask):
        w = np.sqrt(np.where(mask, weights, 0))
        rows = [(points[..., axis, None] * P[None, :, None, 2] - P[None, :, None, axis]) * w[..., None]
                for axis in (0, 1)]
        A = np.concatenate(rows, 1).transpose(0, 2, 1, 3)  # [F,K,2C,4]
        _, _, vh = np.linalg.svd(A)
        X = vh[..., -1, :]
        return X[..., :3] / np.where(np.abs(X[..., 3:]) > 1e-12, X[..., 3:], 1e-12)

    def agreeing(X):
        h = np.concatenate([X, np.ones_like(X[..., :1])], -1)
        proj = np.einsum('cij,fkj->fcki', P, h)
        depth = proj[..., 2]
        uv = proj[..., :2] / np.where(np.abs(depth) > 1e-12, depth, 1e-12)[..., None]
        return use & (np.linalg.norm(uv - points, axis=-1) <= threshold) & (depth > 0)

    pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
    if len(pairs) > samples:
        rng = np.random.default_rng(seed)
        pairs = [pairs[i] for i in rng.choice(len(pairs), samples, replace=False)]
    best = np.full(points.shape[:1] + points.shape[2:3], -1)
    inliers = np.zeros_like(use)
    for i, j in pairs:
        both = use[:, i] & use[:, j]
        if not both.any():
            continue
        mask = np.zeros_like(use)
        mask[:, i], mask[:, j] = both, both
        candidate = agreeing(solve(mask))
        score = np.where(both, candidate.sum(1), -1)
        better = score > best
        best = np.where(better, score, best)
        inliers = np.where(better[:, None], candidate, inliers)
    X = np.zeros(points.shape[:1] + points.shape[2:3] + (3,))
    for _ in range(2):  # re-solve from all inliers, then re-select them once
        enough = inliers.sum(1) >= 2
        if not enough.any():
            break
        X = solve(inliers)
        inliers = agreeing(X) & enough[:, None]
    ok = inliers.sum(1) >= min_views
    if ok.any():
        X = solve(inliers)
    return np.where(ok[..., None], X, 0), ok, inliers


def bone_targets(extremities, X, ok, rest_lengths, length_range=(.5, 2.)):
    """Unit bone directions [F,B,3] and validity [F,B] from triangulated keypoints.

    X/ok are indexed by Sapiens2 keypoint (full 308 layout). rest_lengths [B]
    are the SMPL-X bone lengths; bones whose observed length is implausible are
    dropped (one end is wrong).
    """
    a, b = sapiens_bones(extremities).T
    vector = X[:, b] - X[:, a]
    length = np.linalg.norm(vector, axis=-1)
    ratio = length / np.maximum(np.asarray(rest_lengths)[None], 1e-6)
    valid = ok[:, a] & ok[:, b] & (ratio >= length_range[0]) & (ratio <= length_range[1])
    return np.where(valid[..., None], vector / np.maximum(length, 1e-9)[..., None], 0), valid


def smplx_bones(extremities):
    """SMPL-X joint index pairs [B,2] in bone order."""
    return np.array([pair[1] for e in extremities for pair in e.bones], np.int64)


def sapiens_bones(extremities):
    """Sapiens2 keypoint index pairs [B,2] in bone order."""
    return np.array([pair[0] for e in extremities for pair in e.bones], np.int64)


def bone_extremity(extremities):
    """Extremity index per bone [B]."""
    return np.array([i for i, e in enumerate(extremities) for _ in e.bones], np.int64)


def direction_loss(joints, pairs, target, valid):
    """Mean (1 - cos) between SMPL-X bone directions and targets over valid bones (torch)."""
    vector = joints[:, pairs[:, 1]] - joints[:, pairs[:, 0]]
    cosine = (vector * target).sum(-1) / vector.norm(dim=-1).clamp_min(1e-9)
    weight = valid.float()
    return ((1 - cosine) * weight).sum() / weight.sum().clamp_min(1)


def angle_errors(joints, pairs, target, valid):
    """Per-bone angle error in degrees (numpy), NaN where invalid."""
    vector = joints[:, pairs[:, 1]] - joints[:, pairs[:, 0]]
    cosine = (vector * target).sum(-1) / np.maximum(np.linalg.norm(vector, axis=-1), 1e-9)
    return np.where(valid, np.degrees(np.arccos(np.clip(cosine, -1, 1))), np.nan)


def projected_angle_errors(joints, smplx_pairs, keypoint_pairs, points, weights, K, R, T,
                           min_weight=.5, min_length_px=12.):
    """Per-view check: angle (deg) between each projected SMPL-X bone and the detected 2D bone.

    Used on held-out cameras, whose keypoints the fit never saw. joints [F,J,3],
    points [F,C,308,2], weights [F,C,308], cameras K/R/T [C,...]. Returns [F,C,B],
    NaN where a keypoint is not confident or the detected bone is too short.
    """
    camera = np.einsum('cij,fnj->fcni', R, joints) + T[None, :, None]
    pixels = np.einsum('cij,fcnj->fcni', K, camera)
    pixels = pixels[..., :2] / np.maximum(pixels[..., 2:], 1e-6)
    model = pixels[:, :, smplx_pairs[:, 1]] - pixels[:, :, smplx_pairs[:, 0]]
    a, b = keypoint_pairs[:, 0], keypoint_pairs[:, 1]
    detected = points[:, :, b] - points[:, :, a]
    length = np.linalg.norm(detected, axis=-1)
    valid = (weights[:, :, a] >= min_weight) & (weights[:, :, b] >= min_weight) & (length >= min_length_px)
    cosine = (model * detected).sum(-1) / np.maximum(np.linalg.norm(model, axis=-1) * length, 1e-9)
    return np.where(valid, np.degrees(np.arccos(np.clip(cosine, -1, 1))), np.nan)


def finger_axes(hands_mean):
    """Unit flexion axes [15,3] of one hand from SMPL-X's mean (relaxed, curled) hand pose."""
    mean = np.asarray(hands_mean, np.float64).reshape(15, 3)
    return mean / np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-9)


# Middle and end joints (2, 3) of index, middle, pinky and ring finger, in SMPL-X
# hand-pose order; they bend about one axis only.
HINGE_JOINTS = np.array([3 * f + k for f in range(4) for k in (1, 2)])


def finger_prior(hand_pose, axes, hyperextension=.15):
    """Penalty for finger hinge joints rotating off their flexion axis or bending backwards (torch).

    hand_pose [F,45] in the flat-hand convention; axes [15,3] torch.
    """
    rotation = hand_pose.view(hand_pose.shape[0], 15, 3)[:, HINGE_JOINTS]
    axis = axes[HINGE_JOINTS]
    flexion = (rotation * axis).sum(-1)
    off_axis = rotation - flexion[..., None] * axis
    backwards = (-flexion - hyperextension).clamp_min(0)
    return (off_axis.square().sum(-1) + backwards.square()).mean()
