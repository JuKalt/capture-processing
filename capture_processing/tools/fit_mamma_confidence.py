"""Add the confidence-filtered fit to an already processed MAMMA subject."""
from __future__ import annotations
import argparse
from types import SimpleNamespace
from capture_processing.utils.mamma_additional_fit import (
    add_backfill_arguments, ensure_confidence_fit, validate_confidence_metrics)
from capture_processing.utils.fit_metrics import write_fit_metrics
from capture_processing.utils.silhouette_metrics import SilhouetteOptions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_backfill_arguments(parser, 'Recompute only the additional fit.')
    parser.add_argument('--metrics-max-frames', type=int, help='Limit the common metric evaluation subset; default: all frames.')
    parser.add_argument('--metrics-cameras', nargs='+', help='Common metric camera subset; default: all cameras.')
    args = parser.parse_args()
    if args.metrics_max_frames is not None and args.metrics_max_frames < 1:
        parser.error('--metrics-max-frames must be positive')
    subject = args.subject_root.expanduser().resolve()
    fit_args = SimpleNamespace(smplx_source='mamma', mamma_confidence_fit=True,
        mamma_repo_path=args.mamma_repo_path, mamma_out_tag=args.mamma_out_tag,
        mamma_python=args.mamma_python, mamma_force=args.force, device=args.device)
    ensure_confidence_fit(subject, fit_args)
    report = write_fit_metrics(subject, SilhouetteOptions(smplx_python=args.mamma_python,
        official_python=args.official_python, sam3d_python=args.mhr_python,
        cameras=tuple(args.metrics_cameras) if args.metrics_cameras else None,
        max_frames=args.metrics_max_frames))
    validate_confidence_metrics(subject, report)
    steps = ['smplx_confidence']
    if args.metrics_max_frames is None and args.metrics_cameras is None:
        steps.append('fit_metrics')  # Subset metrics are not the pipeline's validated report.
    from capture_processing.utils.subject_manifest import record_backfill
    record_backfill(subject, steps, 'fit_mamma_confidence')


if __name__ == '__main__':
    main()
