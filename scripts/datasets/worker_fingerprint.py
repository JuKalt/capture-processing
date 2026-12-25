#!/usr/bin/env python3
"""Print this worker's dependency fingerprint as one JSON line.

Takes the arguments of process_vci_subject.py without the subject. The
distribution controller compares the output across machines before it starts
subjects, so that every machine produces stages the others accept as complete.
"""
import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_root', type=Path)
    parser.add_argument('output_root', type=Path)
    parser.add_argument('options', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    options = args.options[1:] if args.options[:1] == ['--'] else args.options
    from capture_processing.cli import parse_args
    from capture_processing.utils.smplx_mhr import options_from_args
    from capture_processing.utils.worker_fingerprint import worker_fingerprint
    pipeline = parse_args([str(args.input_root), str(args.output_root), *options])
    pipeline.smplx_mhr_options = options_from_args(pipeline)
    print(json.dumps(worker_fingerprint(pipeline), sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
