"""Re-initialise flipped or twisted limb segments from triangulated landmarks.

Gradient-based refinement cannot undo a segment rotated by ~180 degrees (for
example a foot pointing backwards): every intermediate pose is worse. Here each
limb segment's landmarks are aligned rigidly (Kabsch) to multiview-triangulated
landmark positions. When the best rotation is large and the rigid alignment
explains the landmarks well, that rotation is applied to the segment's global
orientation and converted back to the joint's local rotation. Parents are
processed before children, re-posing the body after each level.
"""
from __future__ import annotations

import numpy as np

# Limb chains as SMPL-X joint levels, parents first. Each joint's segment is
# defined by landmarks dominated by these joints (a foot includes its toes).
LEVELS = ((1, 2, 16, 17), (4, 5, 18, 19), (7, 8, 20, 21))
SEGMENT_JOINTS = {1: (1,), 2: (2,), 16: (16,), 17: (17,), 4: (4,), 5: (5,), 18: (18,), 19: (19,),
                  7: (7, 10), 8: (8, 11), 20: (20, *range(25, 40)), 21: (21, *range(40, 55))}
JOINT_NAMES = {1: 'left_hip', 2: 'right_hip', 4: 'left_knee', 5: 'right_knee', 7: 'left_ankle', 8: 'right_ankle',
               16: 'left_shoulder', 17: 'right_shoulder', 18: 'left_elbow', 19: 'right_elbow',
               20: 'left_wrist', 21: 'right_wrist'}


def kabsch(source, target):
    """Rotation R minimising ||R (source - mean) - (target - mean)||; arrays [N,3]."""
    a = source - source.mean(0)
    b = target - target.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1, 1, d]) @ u.T


def rotation_angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def global_rotations(global_orient, body_pose, parents):
    """Global rotation matrices [F,22,3,3] for the body joints from axis-angle poses."""
    from scipy.spatial.transform import Rotation
    F = len(global_orient)
    local = Rotation.from_rotvec(np.concatenate([global_orient, body_pose], 1).reshape(-1, 3)).as_matrix().reshape(F, 22, 3, 3)
    world = np.empty_like(local)
    for j in range(22):
        world[:, j] = local[:, j] if parents[j] < 0 else world[:, parents[j]] @ local[:, j]
    return world


def reinitialise_limbs(pose_fn, global_orient, body_pose, parents, landmark_joints, targets, valid,
                       min_angle=45., min_points=8, max_residual=.03, accept=None,
                       offset_angle=None, offset_cm=None, offset_gain=.5):
    """Correct large limb-segment rotations frame by frame.

    pose_fn(body_pose) -> posed landmark positions [F,K,3] for the current pose;
    landmark_joints [K]: dominant SMPL-X joint per landmark; targets [F,K,3] and
    valid [F,K]: triangulated landmarks. accept(frame_index, old_row, new_row) -> (bool, info)
    may veto a correction using independent evidence (landmarks can agree across
    views and still be wrong). A segment is reset when its best rotation exceeds
    min_angle, or, if offset_angle is set, when it exceeds offset_angle while the
    segment is more than offset_cm off and the rotation removes at least
    offset_gain of that offset. Returns (new body_pose, corrections list).
    """
    from scipy.spatial.transform import Rotation
    body_pose = np.array(body_pose, dtype=np.float64, copy=True)
    corrections = []
    for level in LEVELS:
        points = pose_fn(body_pose)
        world = global_rotations(global_orient, body_pose, parents)
        for joint in level:
            selected = np.isin(landmark_joints, SEGMENT_JOINTS[joint])
            for f in range(len(body_pose)):
                ok = selected & valid[f]
                if ok.sum() < min_points:
                    continue
                source, target = points[f, ok], targets[f, ok]
                R = kabsch(source, target)
                angle = rotation_angle(R)
                aligned = (source - source.mean(0)) @ R.T + target.mean(0)
                residual = float(np.median(np.linalg.norm(aligned - target, axis=1)))
                before = float(np.median(np.linalg.norm(source - target, axis=1)))
                large = angle >= min_angle
                offset = (offset_angle is not None and angle >= offset_angle and before * 100 >= offset_cm
                          and residual <= (1 - offset_gain) * before)
                if not (large or offset) or residual > max_residual or residual >= before:
                    continue
                new_world = R @ world[f, joint]
                local = world[f, parents[joint]].T @ new_world
                candidate = body_pose[f].copy()
                candidate[3 * (joint - 1):3 * joint] = Rotation.from_matrix(local).as_rotvec()
                record = {'frame_index': f, 'joint': JOINT_NAMES[joint], 'angle_deg': round(angle, 1),
                          'median_cm_before': round(100 * before, 1), 'median_cm_rigid': round(100 * residual, 1)}
                if accept is not None:
                    accepted, info = accept(f, body_pose[f].copy(), candidate)
                    record.update(info, accepted=bool(accepted))
                    if not accepted:
                        corrections.append(record)
                        continue
                body_pose[f] = candidate
                corrections.append({**record, 'accepted': True})
    return body_pose, corrections
