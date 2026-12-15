import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from capture_processing.reprocess import main


def write_subject(root, name, frames=(18,), cameras=("cam07",)):
    subject = root / "source" / name
    for camera in cameras:
        for kind, mode, value in (("images", "RGB", (255, 0, 0)), ("masks", "L", 1)):
            folder = subject / kind / camera
            folder.mkdir(parents=True, exist_ok=True)
            for frame in frames:
                Image.new(mode, (8, 6), value).save(folder / f"{frame:08d}.png")
    (subject / "calibration.json").write_text(json.dumps({camera: {
        "K": [10, 0, 4, 0, 10, 3, 0, 0, 1], "R": [1, 0, 0, 0, 1, 0, 0, 0, 1], "T": [0, 0, 0]
    } for camera in cameras}))
    return subject


def imported(argv, name):
    stage = Path(argv[0]) / name
    return json.loads((stage / "calibration_dome.json").read_text())["meta"]["imported"]


class ReprocessingTests(unittest.TestCase):
    def test_external_reader_materializes_calibrated_pair_and_retains_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subject = write_subject(root, "actor")
            before = {p: p.stat().st_mtime_ns for p in subject.rglob("*") if p.is_file()}

            def inspect(argv):
                frame = Path(argv[0]) / "actor" / "frame_00000000"
                with Image.open(frame / "mask/mask_C0000.png") as mask:
                    self.assertEqual(mask.getextrema(), (255, 255))
                source = imported(argv, "actor")
                self.assertEqual(source["frame_ids"], [18])
                self.assertEqual(source["camera_ids"], {"C0000": "cam07"})
                self.assertIn("--no-semantic-parsing", argv)

            with patch("capture_processing.reprocess.process", side_effect=inspect) as process:
                self.assertEqual(main(["thuman", str(subject.parent), str(root / "output"),
                                      "--subject", "actor", "--cameras", "cam07", "--frames", "18",
                                      "--", "--no-semantic-parsing"]), 0)
                process.assert_called_once()
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in before})

    def test_whole_dataset_defaults_to_every_sequence_camera_and_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_subject(root, "a", frames=(3, 4, 5), cameras=("cam00", "cam01"))
            write_subject(root, "b", frames=(0, 1))
            seen = {}

            def inspect(argv):
                name = next(Path(argv[0]).iterdir()).name
                seen[name] = imported(argv, name)
                self.assertEqual(argv[1], str((root / "output").resolve()))

            with patch("capture_processing.reprocess.process", side_effect=inspect):
                self.assertEqual(main(["thuman", str(root / "source"), str(root / "output")]), 0)
            self.assertEqual(sorted(seen), ["a", "b"])
            self.assertEqual(seen["a"]["frame_ids"], [3, 4, 5])
            self.assertEqual(seen["a"]["camera_ids"], {"C0000": "cam00", "C0001": "cam01"})
            self.assertEqual(seen["b"]["frame_ids"], [0, 1])

    def test_failed_sequence_does_not_stop_the_rest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_subject(root, "a")
            write_subject(root, "b")
            calls = []

            def process(argv):
                name = next(Path(argv[0]).iterdir()).name
                calls.append(name)
                if name == "a":
                    raise RuntimeError("Required fit metrics are incomplete")

            with patch("capture_processing.reprocess.process", side_effect=process), \
                    contextlib.redirect_stderr(io.StringIO()) as stderr, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["thuman", str(root / "source"), str(root / "output")]), 1)
            self.assertEqual(calls, ["a", "b"])
            self.assertIn("[failed] a", stderr.getvalue())

    def test_rejects_unknown_subjects_and_batch_only_options(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_subject(root, "a")
            with patch("capture_processing.reprocess.process") as process:
                for extra in (["--subjects", "missing"], ["--", "--devices", "0,1"], ["--", "--resume-validation", "quick"]):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        main(["thuman", str(root / "source"), str(root / "output"), *extra])
                process.assert_not_called()

    def test_dry_run_lists_selection_without_processing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_subject(root, "a", frames=(2, 9))
            with patch("capture_processing.reprocess.process") as process, \
                    contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["thuman", str(root / "source"), str(root / "output"), "--dry-run"]), 0)
            process.assert_not_called()
            self.assertEqual(json.loads(stdout.getvalue()),
                             {"subject": "a", "cameras": 1, "frames": 2, "frame_ids": "2..9"})
