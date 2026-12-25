"""Direct MHR fit to MAMMA's multi-view landmarks, run after the official conversion.

The official SMPL-X → MHR conversion fits MHR to the SMPL-X surface. This stage
starts from that conversion and fits MHR to MAMMA's 512 multi-view 2D landmark
detections directly (capture_processing/tools/fit_mhr_mamma.py), which removes
the SMPL-X fitting error from the MHR parameters. It writes
mhr_mamma_params.npz in the layout of mhr_from_smplx_params.npz and runs on the
CPU in the official MHR environment.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

from capture_processing.utils.subject_lock import subject_locked

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_NAME = 'mhr_mamma_params.npz'
REPORT_NAME = 'mhr_mamma_fit.json'
LOG_NAME = 'mhr_mamma_fit.log'
INIT_NAME = 'mhr_from_smplx_params.npz'
TOOL = 'capture_processing/tools/fit_mhr_mamma.py'
LANDMARKS = 'data/body_models/downsampled_verts/verts_512.pkl'
MAPPING = 'tools/mhr_smpl_conversion/assets/mhr2smplx_mapping.npz'
MODEL_ASSETS = ('assets/lod1.fbx', 'assets/compact_v6_1.model', 'assets/corrective_blendshapes_lod1.npz')


@dataclass(frozen=True)
class FitOptions:
    enabled: bool = True
    iterations: int = 300
    holdout_every: int = 6
    threads: int = 8
    force: bool = False


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--skip-mhr-mamma-fit', action='store_true',
                        help='Skip the direct MHR fit to the MAMMA landmarks (enabled by default; '
                             'needs the official SMPL-X to MHR conversion).')
    parser.add_argument('--mhr-mamma-fit-iterations', type=int, default=FitOptions.iterations,
                        help='Optimisation steps of the direct MHR fit.')
    parser.add_argument('--mhr-mamma-fit-holdout-every', type=int, default=FitOptions.holdout_every,
                        help='Leave every n-th camera out of the fit to report held-out errors (0: use all).')
    parser.add_argument('--mhr-mamma-fit-threads', type=int, default=FitOptions.threads,
                        help='CPU threads of the direct MHR fit.')
    parser.add_argument('--mhr-mamma-fit-force', action='store_true', help='Recompute the direct MHR fit.')


def options_from_args(args) -> FitOptions:
    conversion = getattr(args, 'smplx_mhr_options', None)
    return FitOptions(
        enabled=bool(conversion and conversion.enabled) and not getattr(args, 'skip_mhr_mamma_fit', False),
        iterations=getattr(args, 'mhr_mamma_fit_iterations', FitOptions.iterations),
        holdout_every=getattr(args, 'mhr_mamma_fit_holdout_every', FitOptions.holdout_every),
        threads=getattr(args, 'mhr_mamma_fit_threads', FitOptions.threads),
        force=getattr(args, 'mhr_mamma_fit_force', False))


def detection_root(subject: Path) -> Path:
    roots = sorted((Path(subject) / 'mamma_output/ma_2d').glob('*/*/images'))
    if len(roots) != 1:
        raise SystemExit(f'Direct MHR fit needs exactly one MAMMA detection folder in {subject}/mamma_output/ma_2d')
    return roots[0]


def fit_signature(subject: Path, mhr_repo: Path, mamma_repo: Path, options: FitOptions) -> str:
    """Identifies the fit by the content of everything it reads; independent of worker paths."""
    from capture_processing.utils.stage_cache import content_digest, fit_digest
    subject = Path(subject)
    revision = subprocess.check_output(['git', '-C', str(mhr_repo), 'rev-parse', 'HEAD'], text=True).strip()
    detections = detection_root(subject)
    payload = {
        'schema': 1,
        'code': content_digest(PROJECT_ROOT / TOOL),
        'init': fit_digest(subject / INIT_NAME),
        'calibration': content_digest(subject / 'calibration.json'),
        'detections': {path.name: content_digest(path) for path in sorted(detections.glob('cam*.npz'))},
        'landmarks': content_digest(mamma_repo / LANDMARKS),
        'mhr': {'revision': revision, 'mapping': content_digest(mhr_repo / MAPPING),
                'assets': {name: content_digest(mhr_repo / name) for name in MODEL_ASSETS}},
        'settings': {'iterations': options.iterations, 'holdout_every': options.holdout_every, 'device': 'cpu'},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def fit_complete(subject: Path, signature: str | None = None) -> bool:
    from capture_processing.utils.subject_validation import converted_mhr_complete
    subject = Path(subject)
    return converted_mhr_complete(subject / OUTPUT_NAME, signature) and (subject / REPORT_NAME).is_file()


def resolve_repos(args) -> tuple[Path, Path]:
    from capture_processing.utils.mamma import resolve_mamma_repo
    conversion = getattr(args, 'smplx_mhr_options', None)
    mhr_repo = Path(conversion.repo_path or os.environ.get('MHR_REPO', PROJECT_ROOT / 'external/MHR')).expanduser().resolve()
    return mhr_repo, resolve_mamma_repo(getattr(args, 'mamma_repo_path', None))


def ensure_mhr_mamma_fit(subject_root: Path, args) -> Path | None:
    options = options_from_args(args)
    if not options.enabled:
        return None
    return _ensure(Path(subject_root), args, options)


@subject_locked
def _ensure(subject_root: Path, args, options: FitOptions) -> Path:
    from capture_processing.utils.subject_validation import converted_mhr_complete
    if not converted_mhr_complete(subject_root / INIT_NAME):
        raise SystemExit(f'Direct MHR fit needs the official conversion {subject_root / INIT_NAME}')
    mhr_repo, mamma_repo = resolve_repos(args)
    signature = fit_signature(subject_root, mhr_repo, mamma_repo, options)
    output = subject_root / OUTPUT_NAME
    if not options.force and fit_complete(subject_root, signature):
        print(f'Using existing complete direct MHR fit: {output}', flush=True)
        return output
    python_cmd = shlex.split(args.smplx_mhr_options.python)
    threads = str(max(1, options.threads))
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads)
    env['PYTHONPATH'] = str(PROJECT_ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    cmd = [*python_cmd, '-m', 'capture_processing.tools.fit_mhr_mamma', '--subject-root', str(subject_root.resolve()),
           '--output', str(output), '--mhr-repo', str(mhr_repo), '--mamma-repo', str(mamma_repo),
           '--iterations', str(options.iterations), '--holdout-every', str(options.holdout_every),
           '--device', 'cpu', '--signature', signature]
    print(f'Running direct MHR fit to the MAMMA landmarks: {subject_root.name}', flush=True)
    log_path = subject_root / LOG_NAME
    try:
        with log_path.open('w') as log:
            subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'Direct MHR fit failed; see {log_path}. {exc}') from exc
    if not fit_complete(subject_root, signature):
        raise SystemExit(f'Direct MHR fit did not write a complete matching output: {output}')
    return output
