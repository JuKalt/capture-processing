"""Sapiens2 whole-body keypoints per capture view, as an independent resumable stage.

The 308-keypoint Sapiens2 pose model runs on a crop around the person in each
view (from the capture mask; no person detector). Views can show only part of
the body or nobody at all (close-up cameras the person walked out of), so each
keypoint carries a ``valid`` flag besides the model score: the view shows a
person, and the keypoint lies inside the image (away from its border) and on or
next to the person's mask. Cross-view consistency is checked when keypoints are
used (``capture_processing.utils.extremity_fit``).

Output, one archive per camera: ``sapiens_keypoints/<camera>.npz`` with
``frame_ids`` [F], ``keypoints`` [F,308,2] (native pixels), ``scores`` [F,308],
``valid`` [F,308] and ``person`` [F]. ``manifest.json`` records a signature
per camera (model, settings, code and the stamps of its images and masks).
"""
from __future__ import annotations

from capture_processing.utils.subject_lock import subject_locked
from dataclasses import asdict, dataclass, field
import hashlib
import os
from pathlib import Path
import zipfile

from capture_processing.utils.semantic_parsing import (
    PROJECT, atomic_json, default_semantic_python, digest, inventory, read_json)
from capture_processing.utils.stage_cache import file_stamp

MODEL_ID = 'facebook/sapiens2-pose-1b'
MODEL_REVISION = 'f5fed8b97b99698d5eea1d14ff0855d0b4c3f000'
MODEL_FILES = ('config.json', 'preprocessor_config.json', 'model.safetensors')
MODEL_HASHES = {
    'config.json': '7c7cbfe722c167c3d6b3dc9e269667103d7ef57ccc19dd821b11d5d554599bb9',
    'preprocessor_config.json': 'c63123e8d940368bb27f2011cfb45e23f5add5d0a73c10b717f114b2ec1dc858',
    'model.safetensors': '2dab7014a17e99e460c18817325a71dd7a81ce48d87027f01c2ee7d7b3af969f',
}
ROOT = 'sapiens_keypoints'
NUM_KEYPOINTS = 308
VERSION = 1
CODE = ('capture_processing/tools/run_sapiens_keypoints.py', 'capture_processing/utils/sapiens_keypoints.py')

# Sapiens2 308-keypoint (Goliath) indices used by the fits. Fingers run from the
# tip (4) to the knuckle (third_joint); left/right are the person's sides.
BODY = {'left_wrist': 62, 'right_wrist': 41, 'left_ankle': 13, 'right_ankle': 14,
        'left_big_toe': 15, 'left_small_toe': 16, 'left_heel': 17,
        'right_big_toe': 18, 'right_small_toe': 19, 'right_heel': 20}
FINGERS = ('thumb', 'forefinger', 'middle_finger', 'ring_finger', 'pinky_finger')


def hand_keypoints(side):
    """{name: index} of one hand's 20 finger keypoints (wrist excluded)."""
    first = 42 if side == 'left' else 21
    names = {}
    for f, finger in enumerate(FINGERS):
        for j, joint in enumerate(('4', '3', '2', '_third_joint')):
            names[f'{side}_{finger}{joint}'] = first + 4 * f + j
    return names


def default_model():
    return os.environ.get('VCI_SAPIENS2_POSE_MODEL', str(PROJECT / 'models/sapiens2-pose-1b'))


@dataclass(frozen=True)
class KeypointOptions:
    enabled: bool = True
    python: str = field(default_factory=default_semantic_python)
    model: str = field(default_factory=default_model)
    device: str | None = None
    batch_size: int = 8
    min_component_fraction: float = .02   # mask parts smaller than this share of the largest are specks
    min_person_pixels: int = 20000        # smaller masks: no person in this view
    border_fraction: float = .01          # keypoints this close to the image border are discarded
    mask_tolerance_px: int = 48           # keypoints farther than this from the mask are discarded
    force: bool = False

    def validate(self):
        if (self.batch_size < 1 or not 0 <= self.min_component_fraction < 1 or self.min_person_pixels < 1
                or not 0 <= self.border_fraction < .5 or self.mask_tolerance_px < 0):
            raise ValueError('Invalid Sapiens2 keypoint options')

    def settings(self):
        """Options that change the saved keypoints."""
        return {k: v for k, v in asdict(self).items() if k not in ('enabled', 'python', 'model', 'device', 'force')}


def options_from_args(args):
    from dataclasses import replace
    existing = getattr(args, 'keypoint_options', None)
    if existing is not None:
        return replace(existing, device=getattr(args, 'device', existing.device))
    return KeypointOptions(
        enabled=getattr(args, 'sapiens_keypoints', True) and getattr(args, 'semantic_refinement', True),
        python=getattr(args, 'semantic_python', default_semantic_python()),
        model=str(getattr(args, 'keypoint_model', None) or default_model()),
        device=getattr(args, 'device', None),
        force=getattr(args, 'keypoint_force', False))


def add_arguments(parser):
    import argparse
    parser.add_argument('--sapiens-keypoints', action=argparse.BooleanOptionalAction, default=True,
                        help='Detect Sapiens2 hand and foot keypoints for the semantic refinement; enabled by default.')
    parser.add_argument('--keypoint-model', type=Path, default=None,
                        help='Local Sapiens2 pose snapshot; defaults to VCI_SAPIENS2_POSE_MODEL or models/sapiens2-pose-1b.')
    parser.add_argument('--keypoint-force', action='store_true', help='Recompute the Sapiens2 keypoints only.')


def verify_model_assets(model_path):
    from capture_processing.utils import semantic_parsing
    semantic_parsing.check_model_assets(model_path, MODEL_ID, MODEL_REVISION, MODEL_FILES, MODEL_HASHES,
                                        label='Sapiens2 pose')


def stage_signature(options):
    code = {name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() for name in CODE}
    return digest({'version': VERSION, 'model': {'id': MODEL_ID, 'revision': MODEL_REVISION, 'sha256': MODEL_HASHES},
                   'settings': options.settings(), 'code': code})


def camera_views(subject):
    """{camera: [view, ...]} sorted by frame."""
    cameras = {}
    for view in inventory(subject).values():
        cameras.setdefault(view['camera'], []).append(view)
    return {camera: sorted(views, key=lambda view: view['frame']) for camera, views in sorted(cameras.items())}


def camera_signature(signature, views):
    return digest([signature, [(view['frame'], file_stamp(view['image']), file_stamp(view['mask'])) for view in views]])


def output_path(subject, camera):
    return Path(subject) / ROOT / f'{camera}.npz'


def keypoints_complete(subject, options=None):
    options = options or KeypointOptions()
    if not options.enabled:
        return True
    if options.force:
        return False
    try:
        subject = Path(subject).resolve()
        manifest = read_json(subject / ROOT / 'manifest.json')
        if manifest.get('complete') is not True:
            return False
        signature = stage_signature(options)
        cameras = camera_views(subject)
        records = manifest.get('cameras', {})
        return set(records) == set(cameras) and all(
            records[camera].get('signature') == camera_signature(signature, views)
            and records[camera].get('stamp') == file_stamp(output_path(subject, camera))
            for camera, views in cameras.items())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def manifest_stamp(subject):
    """Stamp of the keypoint manifest for downstream signatures (None without keypoints)."""
    return file_stamp(Path(subject) / ROOT / 'manifest.json')


def ensure_sapiens_keypoints(subject, args):
    options = args if isinstance(args, KeypointOptions) else options_from_args(args)
    if not options.enabled:
        return
    return _ensure_sapiens_keypoints(subject, options)


@subject_locked
def _ensure_sapiens_keypoints(subject, options):
    subject = Path(subject).resolve()
    if keypoints_complete(subject, options):
        print(f'Using complete Sapiens2 keypoints: {subject / ROOT}', flush=True)
        return
    camera_views(subject)
    root = subject / ROOT
    root.mkdir(parents=True, exist_ok=True)
    from capture_processing.utils.semantic_parsing import run_worker
    run_worker(subject, root, options, 'capture_processing.tools.run_sapiens_keypoints', 'Sapiens2 keypoints',
               'Sapiens2 keypoint detection failed')
    from dataclasses import replace
    if not keypoints_complete(subject, replace(options, force=False)):
        raise RuntimeError(f'Sapiens2 keypoints failed completion validation: {root}')


def load_keypoints(subject, cameras, frame_ids):
    """(keypoints [F,C,308,2], weights [F,C,308]) for the given cameras and frame IDs.

    Weights are the model score where the keypoint is valid, else 0. Cameras or
    frames without keypoints get zero weight.
    """
    import numpy as np
    frame_ids = np.asarray(frame_ids, np.int64)
    points = np.zeros((len(frame_ids), len(cameras), NUM_KEYPOINTS, 2), np.float32)
    weights = np.zeros((len(frame_ids), len(cameras), NUM_KEYPOINTS), np.float32)
    for c, camera in enumerate(cameras):
        path = output_path(subject, camera)
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            rows = {int(frame): i for i, frame in enumerate(data['frame_ids'])}
            index = np.array([rows.get(int(frame), -1) for frame in frame_ids])
            found = index >= 0
            points[found, c] = data['keypoints'][index[found]]
            weights[found, c] = np.where(data['valid'][index[found]], data['scores'][index[found]], 0)
    return points, np.clip(np.nan_to_num(weights), 0, 1)


def valid_archive(path, frames):
    import numpy as np
    try:
        with np.load(path, allow_pickle=False) as data:
            count = len(frames)
            return (np.array_equal(data['frame_ids'], np.asarray(frames, np.int64))
                    and data['keypoints'].shape == (count, NUM_KEYPOINTS, 2)
                    and data['scores'].shape == data['valid'].shape == (count, NUM_KEYPOINTS)
                    and data['person'].shape == (count,) and np.isfinite(data['keypoints']).all())
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False


def write_manifest(subject, records, signature):
    atomic_json(Path(subject) / ROOT / 'manifest.json',
                {'complete': True, 'version': VERSION, 'signature': signature, 'model': MODEL_ID,
                 'revision': MODEL_REVISION, 'cameras': records})
