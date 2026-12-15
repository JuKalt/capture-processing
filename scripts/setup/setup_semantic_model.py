#!/usr/bin/env python3
"""Download the pinned official HF Sapiens2 snapshots and verify their content hashes.

Two models: body-part segmentation (semantic labels) and 308-keypoint pose
(hand and foot keypoints for the semantic refinement).
"""
import argparse
import json
from pathlib import Path
import sys
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from capture_processing.utils import sapiens_keypoints, semantic_parsing
from capture_processing.utils.semantic_parsing import atomic_json, file_digest as checksum

MODELS = {
    'segmentation': dict(module=semantic_parsing, architecture='Sapiens2ForSemanticSegmentation', labels=29,
                         receipt={'label_schema': 'sapiens2_dome29'}),
    'pose': dict(module=sapiens_keypoints, architecture='Sapiens2ForPoseEstimation', labels=308,
                 receipt={'keypoint_schema': 'sapiens2_goliath308'}),
}


def check_config(destination, spec):
    config = json.loads((destination / 'config.json').read_text())
    if config.get('architectures') != [spec['architecture']] or len(config.get('id2label', {})) != spec['labels']:
        raise ValueError(f'Unexpected {spec["architecture"]} architecture/taxonomy')


def setup(destination, check=False, kind='segmentation'):
    spec = MODELS[kind]
    module = spec['module']
    destination = Path(destination).expanduser().resolve()
    receipt = destination / 'vci_model.json'
    if check:
        record = json.loads(receipt.read_text())
        if (record.get('model_id') != module.MODEL_ID or record.get('revision') != module.MODEL_REVISION
                or any(record.get(k) != v for k, v in spec['receipt'].items())
                or record.get('sha256') != module.MODEL_HASHES):
            raise ValueError(f'Sapiens2 {kind} model receipt does not match the pinned snapshot')
        for name in module.MODEL_FILES:
            if checksum(destination / name) != record['sha256'][name]:
                raise ValueError(f'Invalid Sapiens2 asset checksum: {name}')
        check_config(destination, spec)
        record['verified_files'] = {name: [(destination / name).stat().st_size,
            (destination / name).stat().st_mtime_ns] for name in module.MODEL_FILES}
        atomic_json(receipt, record)
        return
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().model_info(module.MODEL_ID, revision=module.MODEL_REVISION, files_metadata=True)
    expected = {f.rfilename: f.lfs.sha256 for f in info.siblings if f.lfs}
    destination.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in module.MODEL_FILES:
        path = destination / name
        if not path.is_file() or checksum(path) != module.MODEL_HASHES[name]:
            path = Path(hf_hub_download(module.MODEL_ID, name, revision=module.MODEL_REVISION, local_dir=destination))
        hashes[name] = checksum(path)
        if hashes[name] != module.MODEL_HASHES[name] or (name in expected and hashes[name] != expected[name]):
            raise ValueError(f'Download checksum mismatch: {name}')
    check_config(destination, spec)
    atomic_json(receipt, {'model_id': module.MODEL_ID, 'revision': module.MODEL_REVISION, **spec['receipt'],
                          'sha256': hashes})
    setup(destination, check=True, kind=kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=PROJECT / 'models/sapiens2-seg-1b')
    parser.add_argument('--pose-model-dir', type=Path, default=PROJECT / 'models/sapiens2-pose-1b')
    parser.add_argument('--skip-pose', action='store_true', help='Only the segmentation model.')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    targets = [('segmentation', args.model_dir)] + ([] if args.skip_pose else [('pose', args.pose_model_dir)])
    for kind, directory in targets:
        try:
            setup(directory, args.check, kind)
        except Exception as exc:
            parser.exit(1, f'Sapiens2 {kind} model setup failed: {exc}\n')
        print(f'Verified Sapiens2 {kind} assets: {directory}')


if __name__ == '__main__':
    main()
