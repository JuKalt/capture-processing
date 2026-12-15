"""Independent lifecycle for the semantic refinement of the confidence-filtered fit.

The stage refines smpl_params_confidence.npz with the subject's semantic labels,
capture masks and MAMMA's cached landmarks, then the hands and feet with
Sapiens2 keypoints when the subject has them, optionally also against WiLoR
finger poses (tools/refine_smplx_semantic.py),
and writes smpl_params_semantic.npz. Neither input fit is modified. A signature over
the inputs, models, settings and code decides whether a saved result is reused.
"""
from __future__ import annotations

from capture_processing.utils.subject_lock import subject_locked
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

from capture_processing.core.vci_resume import valid_smplx
from capture_processing.utils.mamma_additional_fit import (
    _fit_complete, _fit_env, _frame_count, _read_manifest, _validate_metrics, _write_manifest)
from capture_processing.utils.stage_cache import atomic_json, content_stamp, file_digest, file_stamp

KIND = 'smplx_semantic'
PARAMS = 'smpl_params_semantic.npz'
MANIFEST = 'mamma_semantic_fit.json'
OUTPUT = 'mamma_semantic_output'
DIAGNOSTICS = 'smplx_semantic_fit_diagnostics.json'
PROJECT = Path(__file__).resolve().parents[2]
VERSION = 2
CODE = ('capture_processing/tools/refine_smplx_semantic.py', 'capture_processing/tools/diagnose_smplx_semantic.py',
        'capture_processing/utils/extremity_fit.py', 'capture_processing/utils/sapiens_keypoints.py',
        'capture_processing/utils/wilor_hands.py',
        'capture_processing/utils/semantic_losses.py', 'capture_processing/utils/limb_reinit.py',
        'capture_processing/utils/nvdiff_render.py', 'capture_processing/utils/smplx_parts.py',
        'capture_processing/utils/semantic_schema.py', 'capture_processing/utils/semantic_part_metrics.py',
        'capture_processing/utils/mamma_confidence.py', 'capture_processing/utils/fit_metrics.py',
        'capture_processing/utils/camera.py')


def requested(args):
    from capture_processing.utils.mamma_additional_fit import requested as confidence_requested
    from capture_processing.utils.semantic_parsing import options_from_args
    return (getattr(args, 'semantic_refinement', True) and confidence_requested(args)
            and options_from_args(args).enabled)


def uses_keypoints(subject, keypoints=True):
    """Whether the refinement includes the hand and foot stage: keypoints enabled and present."""
    from capture_processing.utils.sapiens_keypoints import manifest_stamp
    return bool(keypoints) and manifest_stamp(subject) is not None


def uses_wilor(subject, keypoints=True, wilor=False):
    """Whether the hand stage also uses WiLoR finger poses: requested and present."""
    from capture_processing.utils.wilor_hands import manifest_stamp
    return bool(wilor) and uses_keypoints(subject, keypoints) and manifest_stamp(subject) is not None


def inputs(subject, repo, tag='vci', keypoints=True, wilor=False):
    """(confidence params, SMPL-X model, landmark matrix, signature)."""
    from capture_processing.utils.mamma_additional_fit import PARAMS as CONFIDENCE, _assets
    subject = Path(subject)
    confidence = subject / CONFIDENCE
    run_args = sorted((subject / 'mamma_confidence_output' / 'ma_3d').glob('*/*/images/run_args.json'))
    semantic = subject / 'semantic_parsing' / 'manifest.json'
    if not confidence.is_file() or len(run_args) != 1 or not semantic.is_file():
        raise ValueError('Semantic refinement requires the confidence fit and semantic labels')
    from capture_processing.utils.smplx_hands import hands_flat
    if not hands_flat(confidence):
        # Fits from before the flat-hand convention; the pipeline or fit_mamma_confidence re-exports them.
        raise ValueError(f'{confidence} uses the old MAMMA hand convention; update the confidence fit first')
    original = json.loads(run_args[0].read_text())
    model_root, matrix = _assets(repo, original)
    model = model_root / 'smplx' / 'SMPLX_NEUTRAL.npz'
    landmarks = Path(original['ma_2d_dir']) / original['seq_name']
    paths = [confidence, subject / 'calibration.json', semantic, run_args[0]]
    paths += [landmarks / f'{camera}.npz' for camera in original['cam_names']]
    if any(not path.is_file() for path in [*paths, model, matrix]):
        raise ValueError('Missing semantic refinement inputs, landmarks or models')
    # Shared subject inputs by stamp; worker-local models and code by content.
    from capture_processing.utils.sapiens_keypoints import manifest_stamp
    from capture_processing.utils.wilor_hands import manifest_stamp as wilor_stamp
    payload = {'version': VERSION, 'inputs': [file_stamp(path) for path in paths],
               'keypoints': manifest_stamp(subject) if uses_keypoints(subject, keypoints) else None,
               'wilor': wilor_stamp(subject) if uses_wilor(subject, keypoints, wilor) else None,
               'models': [content_stamp(model), content_stamp(matrix)],
               'code': [file_digest(PROJECT / name) for name in CODE]}
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return confidence, model, matrix, signature


def semantic_fit_complete(subject, repo=None, tag='vci', keypoints=True, wilor=False):
    signature = (lambda: inputs(subject, repo, tag, keypoints, wilor)[-1]) if repo is not None else None
    return _fit_complete(subject, PARAMS, _read_manifest(subject, MANIFEST), signature,
                         {PARAMS, DIAGNOSTICS, f'{OUTPUT}/refine_report.json'})


def ensure_semantic_fit(subject, args):
    if not requested(args):
        return
    return _ensure_semantic_fit(subject, args)


@subject_locked
def _ensure_semantic_fit(subject, args):
    from capture_processing.utils.mamma import resolve_mamma_repo
    from capture_processing.utils.mamma_additional_fit import _avoid_hugepage_stalls
    from capture_processing.utils.smplx_hands import hands_flat
    _avoid_hugepage_stalls()
    subject = Path(subject).resolve()
    repo = resolve_mamma_repo(getattr(args, 'mamma_repo_path', None))
    tag = getattr(args, 'mamma_out_tag', 'vci')
    from capture_processing.utils.sapiens_keypoints import options_from_args as keypoint_options
    from capture_processing.utils.wilor_hands import options_from_args as wilor_options
    keypoints, wilor = keypoint_options(args).enabled, wilor_options(args).enabled
    confidence, model, matrix, signature = inputs(subject, repo, tag, keypoints, wilor)
    if not getattr(args, 'mamma_force', False) and semantic_fit_complete(subject, repo, tag, keypoints, wilor):
        print(f'Using complete semantic SMPL-X refinement: {subject / PARAMS}', flush=True)
        return
    root = subject / OUTPUT
    if root.exists():
        shutil.rmtree(root)
    for name in (PARAMS, DIAGNOSTICS):
        (subject / name).unlink(missing_ok=True)
    root.mkdir(parents=True)
    manifest = {'complete': False, 'signature': signature, 'start': str(confidence), 'artifacts': {}}
    _write_manifest(subject, manifest, MANIFEST)
    env = _fit_env(args, MAMMA_REPO_PATH=str(repo))
    command = [*shlex.split(getattr(args, 'mamma_python', 'conda run -n mamma python')),
               '-m', 'capture_processing.tools.refine_smplx_semantic', '--subject-root', str(subject),
               '--params', str(confidence), '--smplx-model', str(model), '--landmark-matrix', str(matrix),
               '--output-dir', str(root)]
    if not uses_keypoints(subject, keypoints):
        command.append('--no-extremities')
    if not uses_wilor(subject, keypoints, wilor):
        command.append('--no-wilor-hands')
    log = root / 'refine.log'
    print(f'Semantic SMPL-X refinement: {log}', flush=True)
    with log.open('w') as output:
        try:
            subprocess.run(command, cwd=PROJECT, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f'Semantic SMPL-X refinement failed; earlier fits are unchanged. See {log}') from exc
    result = root / PARAMS
    if not valid_smplx(result, _frame_count(subject)) or not hands_flat(result):
        raise ValueError(f'Invalid semantic refinement output: {result}')
    temporary = subject / (PARAMS + '.tmp.npz')
    shutil.copyfile(result, temporary)
    temporary.replace(subject / PARAMS)
    report = json.loads((root / 'refine_report.json').read_text())
    diagnostics = {'source_sha256': file_digest(subject / PARAMS), 'metrics': {'reprojection_error': report['reprojection_error']},
                   'unavailable': {}}
    if not diagnostics['metrics']['reprojection_error'].get('summary', {}).get('count'):
        raise ValueError('Semantic refinement reprojection validation failed')
    atomic_json(subject / DIAGNOSTICS, diagnostics)
    artifacts = [subject / PARAMS, subject / DIAGNOSTICS, root / 'refine_report.json']
    manifest['artifacts'] = {str(path.relative_to(subject)): file_stamp(path) for path in artifacts}
    manifest['limb_resets_kept'] = report.get('limb_resets_kept')
    manifest['safety_reverted_frames'] = report.get('safety_reverted_frames')
    manifest['extremity_errors_deg'] = report.get('extremity_errors_deg')
    manifest['complete'] = True
    _write_manifest(subject, manifest, MANIFEST)
    print(f'Semantic SMPL-X refinement ready: {subject / PARAMS}', flush=True)


def validate_semantic_metrics(subject, report_path):
    _validate_metrics(subject, report_path, KIND, 'Semantic refinement')
