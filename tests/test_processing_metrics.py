"""Successful processing requires every requested fit's silhouette metrics."""
import json
from pathlib import Path
import tempfile
import unittest

from capture_processing.utils.fit_metrics import validate_fit_metrics


class ProcessingMetricsTests(unittest.TestCase):
    def test_rejects_missing_invalid_and_incomplete_requested_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fit_metrics.json'
            fit = {'status': 'complete', 'metrics': {'silhouette_iou': {}, 'silhouette_error': {}}}
            report = {'complete': True, 'silhouette_evaluation': {'complete_comparison': True},
                      'fits': {'smplx': fit}}
            path.write_text(json.dumps(report))
            validate_fit_metrics(path, ['smplx'])
            with self.assertRaisesRegex(RuntimeError, 'Required fit metrics'):
                validate_fit_metrics(path, ['smplx', 'mhr'])
            del fit['metrics']['silhouette_error']
            path.write_text(json.dumps(report))
            with self.assertRaises(RuntimeError):
                validate_fit_metrics(path, ['smplx'])
            for contents in ('[]', 'broken json', '{"complete": false}'):
                path.write_text(contents)
                with self.assertRaises(RuntimeError):
                    validate_fit_metrics(path, ['smplx'])
            path.unlink()
            with self.assertRaises(RuntimeError):
                validate_fit_metrics(path, ['smplx'])
