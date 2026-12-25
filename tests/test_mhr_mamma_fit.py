"""The direct MHR fit runs after the official conversion, is cached by content and can be skipped."""
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from capture_processing.cli import parse_args
from capture_processing.utils import mhr_mamma_fit
from capture_processing.utils.smplx_mhr import ConversionOptions, options_from_args as conversion_options

REAL_RUN = subprocess.run


def write_mhr(path, frames=3, signature=None):
    extra = {} if signature is None else {'conversion_signature': np.array(signature)}
    np.savez(path, lbs_model_params=np.zeros((frames, 204), np.float32), identity_coeffs=np.zeros((frames, 45), np.float32),
             face_expr_coeffs=np.zeros((frames, 72), np.float32), frame_ids=np.arange(frames), complete=np.array(True),
             **extra)


class DirectFitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.subject = root / 'subject'
        detections = self.subject / 'mamma_output/ma_2d/vci/subject/images'
        detections.mkdir(parents=True)
        for camera in ('cam00', 'cam01'):
            np.savez(detections / f'{camera}.npz', landmarks=np.zeros((3, 1, 512, 3)), visibilities=np.ones((3, 1, 512)))
        (self.subject / 'calibration.json').write_text('{}')
        write_mhr(self.subject / mhr_mamma_fit.INIT_NAME, signature='official')
        self.mhr = root / 'MHR'
        for name in (mhr_mamma_fit.MAPPING, *mhr_mamma_fit.MODEL_ASSETS):
            (self.mhr / name).parent.mkdir(parents=True, exist_ok=True)
            (self.mhr / name).write_bytes(name.encode())
        subprocess.run(['git', 'init', '-q', str(self.mhr)], check=True)
        subprocess.run(['git', '-C', str(self.mhr), '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q',
                        '--allow-empty', '-m', 'pin'], check=True)
        self.mamma = root / 'mamma'
        (self.mamma / mhr_mamma_fit.LANDMARKS).parent.mkdir(parents=True)
        (self.mamma / mhr_mamma_fit.LANDMARKS).write_bytes(b'landmarks')
        self.args = SimpleNamespace(smplx_mhr_options=ConversionOptions(repo_path=self.mhr, python='python'),
                                    mamma_repo_path=self.mamma)
        self.runs = []

    def fake_run(self, cmd, **kwargs):
        if '--signature' not in cmd:  # git rev-parse
            return REAL_RUN(cmd, **kwargs)
        self.runs.append(cmd)
        signature = cmd[cmd.index('--signature') + 1]
        output = Path(cmd[cmd.index('--output') + 1])
        write_mhr(output, signature=signature)
        (output.parent / mhr_mamma_fit.REPORT_NAME).write_text('{}')
        self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
        return subprocess.CompletedProcess(cmd, 0)

    def ensure(self):
        with patch('capture_processing.utils.mamma.resolve_mamma_repo', return_value=self.mamma), \
             patch('capture_processing.utils.mhr_mamma_fit.subprocess.run', side_effect=self.fake_run):
            return mhr_mamma_fit.ensure_mhr_mamma_fit(self.subject, self.args)

    def test_enabled_by_default_and_skippable(self):
        args = parse_args(['in', 'out'])
        args.smplx_mhr_options = conversion_options(args)
        self.assertTrue(mhr_mamma_fit.options_from_args(args).enabled)
        args = parse_args(['in', 'out', '--skip-mhr-mamma-fit'])
        args.smplx_mhr_options = conversion_options(args)
        self.assertFalse(mhr_mamma_fit.options_from_args(args).enabled)
        args = parse_args(['in', 'out', '--skip-smplx-to-mhr'])  # Needs the official conversion.
        args.smplx_mhr_options = conversion_options(args)
        self.assertFalse(mhr_mamma_fit.options_from_args(args).enabled)

    def test_runs_once_and_reruns_when_detections_change(self):
        output = self.ensure()
        self.assertEqual(output, self.subject / mhr_mamma_fit.OUTPUT_NAME)
        self.assertEqual(len(self.runs), 1)
        self.assertIn('--device', self.runs[0])
        self.ensure()
        self.assertEqual(len(self.runs), 1)
        detection = next(self.subject.rglob('cam00.npz'))
        np.savez(detection, landmarks=np.ones((3, 1, 512, 3)), visibilities=np.ones((3, 1, 512)))
        self.ensure()
        self.assertEqual(len(self.runs), 2)

    def test_settings_change_the_signature(self):
        base = mhr_mamma_fit.fit_signature(self.subject, self.mhr, self.mamma, mhr_mamma_fit.FitOptions())
        other = mhr_mamma_fit.fit_signature(self.subject, self.mhr, self.mamma, mhr_mamma_fit.FitOptions(iterations=10))
        self.assertNotEqual(base, other)
        threads = mhr_mamma_fit.fit_signature(self.subject, self.mhr, self.mamma, mhr_mamma_fit.FitOptions(threads=2))
        self.assertEqual(base, threads)

    def test_needs_the_official_conversion(self):
        (self.subject / mhr_mamma_fit.INIT_NAME).unlink()
        with self.assertRaises(SystemExit):
            self.ensure()
        self.assertFalse(self.runs)

    def test_incomplete_output_fails(self):
        def broken(cmd, **kwargs):
            return REAL_RUN(cmd, **kwargs) if '--signature' not in cmd else subprocess.CompletedProcess(cmd, 0)
        with patch('capture_processing.utils.mamma.resolve_mamma_repo', return_value=self.mamma), \
             patch('capture_processing.utils.mhr_mamma_fit.subprocess.run', side_effect=broken), \
             self.assertRaisesRegex(SystemExit, 'complete matching output'):
            mhr_mamma_fit.ensure_mhr_mamma_fit(self.subject, self.args)


if __name__ == '__main__':
    unittest.main()
