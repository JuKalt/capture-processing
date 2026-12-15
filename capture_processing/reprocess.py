"""Refit sequences of any Multiview Data dataset with the VCI pipeline.

Without --subjects every sequence in the dataset is refit; without --cameras
and --frames all calibrated cameras and all observed frames are used.
"""

import argparse
from pathlib import Path
import sys

from multiview_data import AVAILABLE_DATASETS, open_dataset
from capture_processing.cli import main as process
from capture_processing.core.dataset_pipeline import FIXED_OPTIONS, describe_selection, run_dataset_refit
from capture_processing.utils.paths import paths_overlap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        index = argv.index("--")
        argv, options = argv[:index], argv[index + 1:]
    else:
        options = []
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=sorted(AVAILABLE_DATASETS))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--subjects", "--subject", nargs="+", help="Sequence IDs to refit (default: all).")
    parser.add_argument("--cameras", nargs="+", help="Source camera IDs (default: all calibrated cameras).")
    parser.add_argument("--frames", nargs="+", type=int, help="Source frame IDs (default: all observed frames).")
    parser.add_argument("--staging-dir", type=Path,
                        help="Parent for the temporary lossless staging copy (default: the system temp dir). "
                             "Whole sequences need room for one sequence as PNG.")
    parser.add_argument("--dry-run", action="store_true", help="List the selected sequences and views, then exit.")
    parser.add_argument("--trusted-pickles", action="store_true")
    parser.epilog = "Pass normal VCI processing options after --, e.g. -- --device 0 --workers 8."
    args = parser.parse_args(argv)
    if args.subjects and any(not subject or Path(subject).name != subject or subject in (".", "..")
                             for subject in args.subjects):
        parser.error("Subject IDs must be single directory names")
    if args.cameras is not None and len(set(args.cameras)) != len(args.cameras):
        parser.error("Use unique cameras")
    if args.frames is not None and (any(frame < 0 for frame in args.frames) or sorted(set(args.frames)) != args.frames):
        parser.error("Use increasing nonnegative frame IDs")
    if paths_overlap(args.dataset.resolve(), args.output.resolve()):
        parser.error("External dataset and output roots must be disjoint")
    if any(flag.partition("=")[0] in FIXED_OPTIONS for flag in options):
        parser.error("Refitting fixes the input layout, uses full media validation and processes "
                     "one sequence at a time; run several commands with --subjects to use more GPUs")
    if args.staging_dir is not None and not args.staging_dir.is_dir():
        parser.error(f"Not a directory: {args.staging_dir}")
    sequences = open_dataset(args.kind, args.dataset, trusted_pickles=args.trusted_pickles)
    if args.dry_run:
        selected = [s for s in sequences if not args.subjects or s.id in args.subjects]
        for sequence in selected:
            print(describe_selection(sequence, args.cameras, args.frames))
        return 0
    try:
        return run_dataset_refit(args.kind, args.dataset, args.output, options, subjects=args.subjects,
                                 cameras=args.cameras, frames=args.frames, staging_dir=args.staging_dir,
                                 process=process, sequences=sequences)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
