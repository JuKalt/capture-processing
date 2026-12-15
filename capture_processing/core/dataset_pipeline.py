"""Refit sequences of any dataset readable by Multiview Data.

Each selected sequence is read through the uniform `multiview_data` reader,
staged as lossless, undistorted image/mask pairs with a VCI calibration, and
processed by the normal VCI pipeline. All fits (baseline and confidence MAMMA,
the semantic refinement, MHR) and annotations are therefore identical in kind
to those of a VCI capture. Original sequence, camera and frame IDs are recorded
in the calibration metadata and the subject manifest.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

from capture_processing.utils.paths import paths_overlap
from capture_processing.utils.semantic_parsing import atomic_json
from capture_processing.utils.subject_lock import SUBJECT_BUSY_EXIT, SubjectBusyError, subject_lock

# VCI options that the staged layout fixes or that only apply to batch runs.
FIXED_OPTIONS = frozenset({"--calibration", "--skip-images", "--resume-validation", "--devices", "--gpu-workers",
                           "--max-subjects"})


def default_views(sequence, cameras=None, frames=None):
    """Return (cameras, frames); defaults are all calibrated cameras and every frame any of them observed."""
    if cameras is None:
        cameras = [camera for camera in sequence.camera_ids if sequence.read_camera(camera) is not None]
    if frames is None:
        frames = sorted({int(frame) for camera in cameras for frame in sequence.frame_ids(camera)})
    return list(cameras), list(frames)


def stage_sequence(sequence, stage, cameras, frames):
    """Stage lossless, undistorted image/mask pairs and record original IDs."""
    records = []
    for index, camera_id in enumerate(cameras):
        name = f"C{index:04d}"
        calibration = sequence.read_camera(camera_id)
        if calibration is None:
            raise ValueError(f"No calibration for {sequence.id}/{camera_id}")
        size = None
        maps = None
        for local_frame, source_frame in enumerate(frames):
            view = sequence.read_observation(camera_id, source_frame)
            if view.image is None or view.mask is None:
                continue
            image, mask = view.image, view.mask.astype(np.uint8) * 255
            dimensions = image.shape[1], image.shape[0]
            if size is None:
                size = dimensions
                if np.any(calibration.distortion):
                    import cv2

                    maps = cv2.initUndistortRectifyMap(
                        calibration.K, calibration.distortion, None, calibration.K, size, cv2.CV_32FC1
                    )
            if size != dimensions:
                raise ValueError(f"Image dimensions changed within camera {camera_id}")
            if maps is not None:
                import cv2

                image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
                mask = cv2.remap(mask, *maps, cv2.INTER_NEAREST)
            for folder, stem, pixels in (("image", "color", image), ("mask", "mask", mask)):
                target = stage / f"frame_{local_frame:08d}" / folder / f"{stem}_{name}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels).save(target)
        if size is None:
            raise ValueError(f"No selected image/mask pairs for camera {camera_id}")
        extrinsics = np.eye(4)
        extrinsics[:3, :3] = calibration.R
        extrinsics[:3, 3] = calibration.T
        records.append({"camera_id": name, "intrinsics": {"camera_matrix": calibration.K.tolist(),
                        "resolution": list(size)}, "extrinsics": {"view_matrix": extrinsics.tolist()}})
    staged_frames = {int(path.name.removeprefix("frame_")) for path in stage.glob("frame_*")}
    if staged_frames != set(range(len(frames))):
        missing = [frame for index, frame in enumerate(frames) if index not in staged_frames]
        raise ValueError(f"No image/mask pairs in selected source frames: {missing}")
    provenance = {"dataset": sequence.kind, "subject_id": sequence.id, "frame_ids": frames,
                  "camera_ids": {record["camera_id"]: camera for record, camera in zip(records, cameras)}}
    atomic_json(stage / "calibration_dome.json", {"cameras": records, "meta": {"imported": provenance}})


def refit_sequence(sequence, output_root, options, *, cameras=None, frames=None, staging_dir=None, process=None):
    """Stage one sequence and run the VCI pipeline on it. Returns the output subject directory."""
    if process is None:
        from capture_processing.cli import main as process
    output = Path(output_root).expanduser().resolve() / sequence.id
    # Sequence IDs become directory names; reject anything that is not one path component.
    if Path(sequence.id).name != sequence.id or sequence.id in ("", ".", ".."):
        raise ValueError(f"Sequence ID is not a valid directory name: {sequence.id!r}")
    if output.is_symlink() or paths_overlap(sequence.root, output):
        raise ValueError("Output subject must be a separate directory")
    # Prevent two different selections from writing the same subject concurrently.
    with subject_lock(output, "dataset refit"), \
            tempfile.TemporaryDirectory(prefix="capture-import-", dir=staging_dir) as staging:
        with sequence:
            cameras, frames = default_views(sequence, cameras, frames)
            if not cameras or not frames:
                raise ValueError(f"No calibrated cameras or frames in {sequence.id}")
            stage_sequence(sequence, Path(staging) / sequence.id, cameras, frames)
        process([staging, str(Path(output_root).expanduser().resolve()), *options])
    return output


def run_dataset_refit(kind, dataset, output_root, options=(), *, subjects=None, cameras=None, frames=None,
                      staging_dir=None, trusted_pickles=False, process=None, sequences=None):
    """Refit the selected sequences one at a time; a failing sequence does not stop the others.

    Returns 0 when all succeeded, SUBJECT_BUSY_EXIT when the only problems were
    subjects locked by another process, and 1 otherwise.
    """
    if sequences is None:
        from multiview_data import open_dataset

        sequences = open_dataset(kind, dataset, trusted_pickles=trusted_pickles)
    by_id = {sequence.id: sequence for sequence in sequences}
    if subjects:
        unknown = [subject for subject in subjects if subject not in by_id]
        if unknown:
            raise ValueError(f"Unknown subject(s): {', '.join(unknown)}")
        selected = [by_id[subject] for subject in subjects]
    else:
        selected = list(sequences)
    if not selected:
        raise ValueError(f"No {kind} sequences found in {dataset}")
    print(f"Refitting {len(selected)} {kind} sequence(s) into {output_root}", flush=True)
    busy, failed = [], []
    for number, sequence in enumerate(selected, 1):
        print(f"[{number}/{len(selected)}] {sequence.id}", flush=True)
        try:
            refit_sequence(sequence, output_root, list(options), cameras=cameras, frames=frames,
                           staging_dir=staging_dir, process=process)
        except SubjectBusyError as exc:
            print(f"[busy] {exc}", file=sys.stderr, flush=True)
            busy.append(sequence.id)
        except (OSError, ValueError, RuntimeError, SystemExit) as exc:
            if isinstance(exc, SystemExit) and exc.code in (None, 0):
                continue
            message = str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__
            print(f"[failed] {sequence.id}: {message}", file=sys.stderr, flush=True)
            failed.append(sequence.id)
    done = len(selected) - len(busy) - len(failed)
    print(f"Refit finished: {done} complete, {len(busy)} busy, {len(failed)} failed", flush=True)
    if failed:
        print("Failed: " + " ".join(failed), file=sys.stderr)
        return 1
    return SUBJECT_BUSY_EXIT if busy else 0


def describe_selection(sequence, cameras=None, frames=None):
    """Summarise what a refit would stage, for --dry-run."""
    with sequence:
        cameras, frames = default_views(sequence, cameras, frames)
    span = f"{frames[0]}..{frames[-1]}" if frames else "none"
    return json.dumps({"subject": sequence.id, "cameras": len(cameras), "frames": len(frames), "frame_ids": span})
