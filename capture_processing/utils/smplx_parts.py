"""Shared body-part taxonomy for SMPL-X renders and dome29 semantic labels.

SMPL-X ships no part segmentation we may redistribute, so vertex parts are
derived at runtime from the model's own skinning weights: a vertex belongs to
the joint that moves it most. Nothing derived from the model is stored.
Parts are anatomical; left/right never refers to the image side.
"""
from __future__ import annotations

import numpy as np

from capture_processing.utils.semantic_schema import FINE

PARTS = ('head', 'torso',
         'left_upper_arm', 'left_lower_arm', 'left_hand',
         'right_upper_arm', 'right_lower_arm', 'right_hand',
         'left_upper_leg', 'left_lower_leg', 'left_foot',
         'right_upper_leg', 'right_lower_leg', 'right_foot')
NP = len(PARTS)
BACKGROUND = len(PARTS)    # Rendered: no body surface.
COVERED = len(PARTS) + 1   # Labelled: clothing, hair or accessories hide the body part.
IGNORE = 255               # Labelled: unknown or not foreground.
MIRROR_PAIRS = tuple((PARTS.index(f'left_{name}'), PARTS.index(f'right_{name}'))
                     for name in ('upper_arm', 'lower_arm', 'hand', 'upper_leg', 'lower_leg', 'foot'))

# SMPL-X joint order: 22 body joints, jaw, two eyes, 15 left and 15 right finger joints.
_BODY_JOINT_PARTS = ('torso', 'left_upper_leg', 'right_upper_leg', 'torso', 'left_lower_leg',
                     'right_lower_leg', 'torso', 'left_foot', 'right_foot', 'torso', 'left_foot',
                     'right_foot', 'head', 'torso', 'torso', 'head', 'left_upper_arm',
                     'right_upper_arm', 'left_lower_arm', 'right_lower_arm', 'left_hand',
                     'right_hand', 'head', 'head', 'head')
JOINT_PARTS = np.array([PARTS.index(name) for name in _BODY_JOINT_PARTS]
                       + [PARTS.index('left_hand')] * 15 + [PARTS.index('right_hand')] * 15, dtype=np.uint8)

_FINE_PARTS = {
    'face_neck': 'head', 'lower_lip': 'head', 'upper_lip': 'head', 'lower_teeth': 'head',
    'upper_teeth': 'head', 'tongue': 'head', 'torso': 'torso',
    'left_shoe': 'left_foot', 'left_sock': 'left_foot', 'right_shoe': 'right_foot', 'right_sock': 'right_foot'}
_COVERING = ('apparel', 'eyeglass', 'hair', 'upper_clothing', 'lower_clothing')


def fine_label_lut() -> np.ndarray:
    """uint8[256] mapping dome29 fine label IDs to PARTS, COVERED or IGNORE."""
    lut = np.full(256, IGNORE, dtype=np.uint8)
    for index, name in enumerate(FINE):
        if name in _COVERING:
            lut[index] = COVERED
        elif name in PARTS or name in _FINE_PARTS:
            lut[index] = PARTS.index(_FINE_PARTS.get(name, name))
    return lut


def vertex_parts(lbs_weights) -> np.ndarray:
    weights = np.asarray(lbs_weights)
    if weights.ndim != 2 or weights.shape[1] != len(JOINT_PARTS):
        raise ValueError(f'Expected SMPL-X skinning weights [vertices, {len(JOINT_PARTS)}]')
    return JOINT_PARTS[weights.argmax(1)]


def face_parts(faces, vertex_part) -> np.ndarray:
    """Majority part of each triangle's vertices (first vertex when all differ)."""
    corners = np.asarray(vertex_part)[np.asarray(faces)]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    return np.where(b == c, b, a).astype(np.uint8)
