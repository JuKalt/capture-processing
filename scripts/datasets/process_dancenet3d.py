#!/usr/bin/env python3
"""Extract DanceNet3D into the processed layout; then refit it with capture-reprocess dancenet3d."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from capture_processing.core.dancenet3d_pipeline import process_dancenet3d


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--session", choices=("s4", "s5", "s6"), required=True)
    parser.add_argument("--sequences", nargs="+")
    parser.add_argument("--cameras", nargs="+")
    parser.add_argument("--extracted-root", type=Path)
    parser.add_argument("--skip-extraction", action="store_true")
    parser.add_argument("--skip-smplx", action="store_true", help=argparse.SUPPRESS)  # Always skipped now.
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()
    if args.parallel <= 0:
        parser.error("--parallel must be positive")
    return args


def main() -> int:
    args = parse_args()
    subjects = process_dancenet3d(args)
    print("\nDanceNet3D extraction complete:")
    for subject in subjects:
        print(f"  - {subject}")
    print(f"Refit with: capture-reprocess dancenet3d {args.output_root} <output>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
