"""Add the semantic refinement of the confidence-filtered fit to a processed subject.

Detects the Sapiens2 hand and foot keypoints first unless --no-sapiens-keypoints,
and with --wilor-hands also the WiLoR hand reconstructions.
"""
from __future__ import annotations
import argparse
from types import SimpleNamespace
from capture_processing.utils.mamma_semantic_fit import ensure_semantic_fit, validate_semantic_metrics
from capture_processing.utils.fit_metrics import write_fit_metrics
from capture_processing.utils.silhouette_metrics import SilhouetteOptions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from capture_processing.utils.mamma_additional_fit import add_backfill_arguments
    add_backfill_arguments(parser, 'Recompute only the semantic refinement.')
    from capture_processing.utils.sapiens_keypoints import add_arguments as add_keypoint_arguments
    from capture_processing.utils.semantic_parsing import default_semantic_python
    parser.add_argument('--semantic-python', default=default_semantic_python())
    add_keypoint_arguments(parser)
    from capture_processing.utils.wilor_hands import add_arguments as add_wilor_arguments
    add_wilor_arguments(parser)
    args = parser.parse_args()
    subject = args.subject_root.expanduser().resolve()
    if not (subject / 'smpl_params_confidence.npz').is_file() or not (subject / 'semantic_parsing/manifest.json').is_file():
        parser.error('The subject needs the confidence fit and semantic labels; run fit_mamma_confidence and '
                     'parse_subject_semantics first.')
    fit_args = SimpleNamespace(smplx_source='mamma', mamma_confidence_fit=True, semantic_refinement=True,
                               semantic_parsing=True, mamma_repo_path=args.mamma_repo_path, mamma_out_tag=args.mamma_out_tag,
                               mamma_python=args.mamma_python, mamma_force=False, device=args.device,
                               semantic_python=args.semantic_python, sapiens_keypoints=args.sapiens_keypoints,
                               keypoint_model=args.keypoint_model, keypoint_force=args.keypoint_force,
                               wilor_hands=args.wilor_hands, wilor_python=args.wilor_python, wilor_repo=args.wilor_repo,
                               mano_dir=args.mano_dir, wilor_force=args.wilor_force)
    # Bring subjects processed before the flat-hand convention up to date, as a pipeline rerun would:
    # the baseline export is converted and the confidence fit re-exported from its cached MAMMA output.
    from capture_processing.utils.mamma import resolve_mamma_repo
    from capture_processing.utils.mamma_additional_fit import ensure_confidence_fit
    from capture_processing.utils.smplx_hands import needs_hand_conversion, normalize_subject_hands
    if needs_hand_conversion(subject):
        normalize_subject_hands(subject, resolve_mamma_repo(args.mamma_repo_path), args.mamma_out_tag)
    ensure_confidence_fit(subject, fit_args)
    from capture_processing.utils.sapiens_keypoints import ensure_sapiens_keypoints
    ensure_sapiens_keypoints(subject, fit_args)
    from capture_processing.utils.wilor_hands import ensure_wilor_hands, options_from_args as wilor_options
    wilor = wilor_options(fit_args).enabled
    ensure_wilor_hands(subject, fit_args)
    fit_args.mamma_force = args.force
    ensure_semantic_fit(subject, fit_args)
    report = write_fit_metrics(subject, SilhouetteOptions(smplx_python=args.mamma_python,
        official_python=args.official_python, sam3d_python=args.mhr_python))
    validate_semantic_metrics(subject, report)
    from capture_processing.utils.subject_manifest import record_backfill
    stages = ['smplx_confidence', *(['sapiens_keypoints'] if args.sapiens_keypoints else []),
              *(['wilor_hands'] if wilor else []), 'smplx_semantic', 'fit_metrics']
    record_backfill(subject, stages, 'fit_semantic_refinement')


if __name__ == '__main__':
    main()
