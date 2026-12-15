"""WiLoR hand reconstructions per capture view, as an independent resumable stage.

WiLoR (Potamias et al., CVPR 2025) predicts MANO finger rotations from a hand
crop. Crops come from the Sapiens2 hand keypoints of each view, so the stage
runs after ``sapiens_keypoints``. The semantic refinement fuses the views of a
frame into one finger pose per hand (``fuse_hand_targets``) and uses it as an
extra target in its hand stage, next to the triangulated Sapiens2 bones.

WiLoR and the MANO model are licensed for non-commercial research only, and
MANO needs an account (https://mano.is.tue.mpg.de), so the stage is opt-in
(``--wilor-hands``). Setup: ``scripts/setup/download_mano.sh`` and
``scripts/setup/setup_wilor_env.sh``.

Output, one archive per camera: ``wilor_hands/<camera>.npz`` with one row per
hand crop: ``frame`` [N], ``right`` [N] (1 right, 0 left hand), ``box_center``
[N,2], ``box_size`` [N], ``hand_pose`` [N,15,3] (axis-angle, MANO/SMPL-X
flat-hand convention), ``orient`` [N,3,3] (hand root rotation in the camera
frame) and ``keypoints`` [N,21,2] (OpenPose hand order, native pixels).
``manifest.json`` records a signature per camera (model, settings, code and
the stamps of its images and keypoints).
"""
from __future__ import annotations

from capture_processing.utils.subject_lock import subject_locked
from dataclasses import asdict, dataclass, field, replace
import hashlib
import os
from pathlib import Path
import shlex
import sys
import zipfile

from capture_processing.utils.semantic_parsing import PROJECT, atomic_json, digest, read_json
from capture_processing.utils.stage_cache import file_stamp

REPOSITORY = 'https://github.com/rolpotamias/WiLoR.git'
COMMIT = 'fcb911312a38fa8badd30d9656a167485d61b8f9'
CHECKPOINT = 'pretrained_models/wilor_final.ckpt'
CONFIG = 'pretrained_models/model_config.yaml'
HASHES = {
    CHECKPOINT: '3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2',
    CONFIG: '64e75699eb7f1234ee16ba1bbb983db35e03f584fe4bd524559432b1efec3d2c',
}
MANO_FILE = 'MANO_RIGHT.pkl'
MANO_HASH = '45d60aa3b27ef9107a7afd4e00808f307fd91111e1cfa35afd5c4a62de264767'
ROOT = 'wilor_hands'
VERSION = 1
CODE = ('capture_processing/tools/run_wilor_hands.py', 'capture_processing/utils/wilor_hands.py')


def default_repo():
    return os.environ.get('VCI_WILOR_REPO', str(PROJECT / 'external/WiLoR'))


def default_mano_dir():
    return os.environ.get('VCI_MANO_DIR', str(PROJECT / 'models/mano'))


def default_python():
    if os.environ.get('VCI_WILOR_PYTHON'):
        return os.environ['VCI_WILOR_PYTHON']
    prefix = Path(sys.prefix)
    environments = prefix.parent if prefix.parent.name == 'envs' else prefix / 'envs'
    interpreter = environments / os.environ.get('VCI_WILOR_ENV', 'wilor') / 'bin/python'
    if interpreter.is_file():
        return shlex.quote(str(interpreter))
    return 'conda run -n wilor python'


@dataclass(frozen=True)
class WilorOptions:
    enabled: bool = False
    python: str = field(default_factory=default_python)
    repo: str = field(default_factory=default_repo)
    mano_dir: str = field(default_factory=default_mano_dir)
    device: str | None = None
    batch_size: int = 64
    min_points: int = 6          # Sapiens2 finger keypoints a hand needs for a crop
    min_score: float = .5        # ... with at least this score
    box_scale: float = 1.2       # keypoint extent -> detector-like box
    rescale: float = 2.0         # WiLoR's crop padding around a detector box
    min_size: float = 24.        # smaller boxes (native px, before rescale) are skipped
    force: bool = False

    def validate(self):
        if (self.batch_size < 1 or not 1 <= self.min_points <= 20 or not 0 <= self.min_score < 1
                or self.box_scale <= 0 or self.rescale <= 0 or self.min_size < 0):
            raise ValueError('Invalid WiLoR hand options')

    def settings(self):
        """Options that change the saved reconstructions."""
        return {k: v for k, v in asdict(self).items()
                if k not in ('enabled', 'python', 'repo', 'mano_dir', 'device', 'force')}


def options_from_args(args):
    existing = getattr(args, 'wilor_options', None)
    if existing is not None:
        return replace(existing, device=getattr(args, 'device', existing.device))
    from capture_processing.utils.sapiens_keypoints import options_from_args as keypoint_options
    return WilorOptions(
        # Crops come from the Sapiens2 keypoints and only the refinement uses the result.
        enabled=bool(getattr(args, 'wilor_hands', False)) and keypoint_options(args).enabled,
        python=getattr(args, 'wilor_python', None) or default_python(),
        repo=str(getattr(args, 'wilor_repo', None) or default_repo()),
        mano_dir=str(getattr(args, 'mano_dir', None) or default_mano_dir()),
        device=getattr(args, 'device', None),
        force=getattr(args, 'wilor_force', False))


def add_arguments(parser):
    import argparse
    parser.add_argument('--wilor-hands', action=argparse.BooleanOptionalAction, default=False,
                        help='Reconstruct the hands in every view with WiLoR and use the fused finger poses as an '
                             'extra target in the hand stage of the semantic refinement. Off by default: WiLoR and '
                             'MANO are non-commercial research licenses and MANO needs an account '
                             '(scripts/setup/setup_wilor_env.sh).')
    parser.add_argument('--wilor-python', default=None,
                        help='Interpreter of the WiLoR environment; defaults to VCI_WILOR_PYTHON or the wilor conda env.')
    parser.add_argument('--wilor-repo', type=Path, default=None,
                        help='WiLoR checkout with its weights; defaults to VCI_WILOR_REPO or external/WiLoR.')
    parser.add_argument('--mano-dir', type=Path, default=None,
                        help='Folder with MANO_RIGHT.pkl; defaults to VCI_MANO_DIR or models/mano.')
    parser.add_argument('--wilor-force', action='store_true', help='Recompute the WiLoR hands only.')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def verify_assets(options):
    """Check the pinned WiLoR checkout, weights and MANO model; raise with the setup command otherwise."""
    import subprocess
    repo = Path(options.repo)
    hint = 'Set up with: bash scripts/setup/setup_wilor_env.sh'
    try:
        head = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        raise RuntimeError(f'No WiLoR checkout at {repo}. {hint}') from None
    if head != COMMIT:
        raise RuntimeError(f'WiLoR checkout {repo} is at {head}, expected {COMMIT}. {hint}')
    for name, expected in HASHES.items():
        if not (repo / name).is_file() or sha256(repo / name) != expected:
            raise RuntimeError(f'Missing or changed WiLoR file {repo / name}. {hint}')
    mano = Path(options.mano_dir) / MANO_FILE
    if not mano.is_file() or sha256(mano) != MANO_HASH:
        raise RuntimeError(f'Missing or changed MANO model {mano}. Download it with scripts/setup/download_mano.sh')
    return mano.resolve()


def stage_signature(options):
    code = {name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() for name in CODE}
    return digest({'version': VERSION, 'model': {'repository': REPOSITORY, 'commit': COMMIT, 'sha256': HASHES,
                                                 'mano': MANO_HASH},
                   'settings': options.settings(), 'code': code})


def camera_views(subject):
    from capture_processing.utils.sapiens_keypoints import camera_views as views
    return views(subject)


def camera_signature(subject, signature, camera, views):
    """Inputs of one camera: its images and its Sapiens2 keypoints (the crops)."""
    from capture_processing.utils.sapiens_keypoints import output_path as keypoint_path
    return digest([signature, file_stamp(keypoint_path(subject, camera)),
                   [(view['frame'], file_stamp(view['image'])) for view in views]])


def output_path(subject, camera):
    return Path(subject) / ROOT / f'{camera}.npz'


def wilor_complete(subject, options=None):
    options = options or WilorOptions(enabled=True)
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
            records[camera].get('signature') == camera_signature(subject, signature, camera, views)
            and records[camera].get('stamp') == file_stamp(output_path(subject, camera))
            for camera, views in cameras.items())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def manifest_stamp(subject):
    """Stamp of the WiLoR manifest for downstream signatures (None without WiLoR hands)."""
    return file_stamp(Path(subject) / ROOT / 'manifest.json')


def ensure_wilor_hands(subject, args):
    options = args if isinstance(args, WilorOptions) else options_from_args(args)
    if not options.enabled:
        return
    return _ensure_wilor_hands(subject, options)


@subject_locked
def _ensure_wilor_hands(subject, options):
    subject = Path(subject).resolve()
    if wilor_complete(subject, options):
        print(f'Using complete WiLoR hands: {subject / ROOT}', flush=True)
        return
    from capture_processing.utils.sapiens_keypoints import keypoints_complete
    if not keypoints_complete(subject):
        raise RuntimeError('WiLoR hands need complete Sapiens2 keypoints (their hand crops)')
    verify_assets(options)
    root = subject / ROOT
    root.mkdir(parents=True, exist_ok=True)
    from capture_processing.utils.semantic_parsing import run_worker
    try:
        run_worker(subject, root, options, 'capture_processing.tools.run_wilor_hands', 'WiLoR hands',
                   'WiLoR hand reconstruction failed')
    except RuntimeError as exc:
        raise RuntimeError(f'{exc}; WiLoR setup: bash scripts/setup/setup_wilor_env.sh') from exc.__cause__
    if not wilor_complete(subject, replace(options, force=False)):
        raise RuntimeError(f'WiLoR hands failed completion validation: {root}')


FIELDS = {'frame': (), 'right': (), 'box_center': (2,), 'box_size': (), 'hand_pose': (15, 3), 'orient': (3, 3),
          'keypoints': (21, 2)}


def valid_archive(path, frames):
    import numpy as np
    try:
        with np.load(path, allow_pickle=False) as data:
            count = len(data['frame'])
            return (all(data[key].shape == (count, *shape) for key, shape in FIELDS.items())
                    and set(np.unique(data['frame']).tolist()) <= set(int(f) for f in frames)
                    and all(np.isfinite(data[key]).all() for key in ('hand_pose', 'orient', 'keypoints')))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False


def write_manifest(subject, records, signature):
    atomic_json(Path(subject) / ROOT / 'manifest.json',
                {'complete': True, 'version': VERSION, 'signature': signature, 'repository': REPOSITORY,
                 'commit': COMMIT, 'cameras': records})


def robust_mean(rotations, max_deg=25., min_count=2):
    """Chordal mean of rotations [N,3,3] after dropping those more than max_deg from it.

    Returns (mean or None when fewer than min_count agree, kept mask).
    """
    import numpy as np
    keep = np.ones(len(rotations), bool)
    mean = None
    for _ in range(3):
        if keep.sum() < min_count:
            return None, keep
        U, _, Vt = np.linalg.svd(rotations[keep].sum(0))
        mean = U @ np.diag([1., 1., np.linalg.det(U @ Vt)]) @ Vt
        cosine = (np.einsum('nij,ij->n', rotations, mean) - 1) / 2
        new = np.degrees(np.arccos(np.clip(cosine, -1, 1))) <= max_deg
        if (new == keep).all():
            break
        keep = new
    return (mean, keep) if keep.sum() >= min_count else (None, keep)


def fuse_hand_targets(subject, cameras, rotations, frame_ids, max_deg=25., min_views=2):
    """Per-frame finger poses fused over the given cameras.

    cameras: camera names; rotations: their world-to-camera rotations [C,3,3].
    A hand's views first agree on its world orientation (views more than
    max_deg off the robust mean are dropped as misdetections, e.g. a swapped or
    mirrored hand); the finger rotations of the remaining views are then
    averaged joint by joint. Returns {'left'|'right': (pose [F,15,3] axis-angle in
    the flat-hand convention, valid [F])}.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    frame_ids = np.asarray(frame_ids, np.int64)
    row = {int(f): i for i, f in enumerate(frame_ids)}
    found = {0: [], 1: []}
    for c, camera in enumerate(cameras):
        path = output_path(subject, camera)
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            world = np.einsum('ji,njk->nik', np.asarray(rotations[c], np.float64), data['orient'].astype(np.float64))
            for n, (frame, right) in enumerate(zip(data['frame'], data['right'])):
                if int(frame) in row:
                    found[int(right)].append((row[int(frame)], world[n], data['hand_pose'][n].astype(np.float64)))
    out = {}
    for side, right in (('left', 0), ('right', 1)):
        pose = np.zeros((len(frame_ids), 15, 3), np.float32)
        valid = np.zeros(len(frame_ids), bool)
        per_frame = {}
        for i, orient, fingers in found[right]:
            per_frame.setdefault(i, []).append((orient, fingers))
        for i, views in per_frame.items():
            if len(views) < min_views:
                continue
            mean, keep = robust_mean(np.stack([v[0] for v in views]), max_deg, min_views)
            if mean is None:
                continue
            fingers = np.stack([v[1] for v, k in zip(views, keep) if k])
            matrices = Rotation.from_rotvec(fingers.reshape(-1, 3)).as_matrix().reshape(len(fingers), 15, 3, 3)
            for j in range(15):
                joint, _ = robust_mean(matrices[:, j], max_deg, 1)
                if joint is None:  # no view near the mean: keep the plain mean
                    joint, _ = robust_mean(matrices[:, j], 180., 1)
                pose[i, j] = Rotation.from_matrix(joint).as_rotvec()
            valid[i] = True
        out[side] = (pose, valid)
    return out
