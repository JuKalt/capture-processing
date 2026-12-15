"""Setup checks verify pinned model hashes without updating existing environments."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from scripts.setup.setup_semantic_model import MODELS, setup


class SemanticSetupTests(unittest.TestCase):
    def test_model_checks_use_their_own_pins_and_detect_corrupt_weights(self):
        from unittest.mock import patch
        from capture_processing.utils import sapiens_keypoints, semantic_parsing
        for kind, module, other in (('segmentation', semantic_parsing, 'pose'), ('pose', sapiens_keypoints, 'segmentation')):
            spec = MODELS[kind]
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                hashes = {}
                for name in module.MODEL_FILES:
                    path = root / name
                    path.write_bytes(json.dumps({'architectures': [spec['architecture']],
                        'id2label': {str(i): str(i) for i in range(spec['labels'])}}).encode()
                        if name == 'config.json' else b'verified fixture')
                    hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                (root / 'vci_model.json').write_text(json.dumps({
                    'model_id': module.MODEL_ID, 'revision': module.MODEL_REVISION, **spec['receipt'], 'sha256': hashes}))
                with patch.object(module, 'MODEL_HASHES', hashes):
                    setup(root, check=True, kind=kind)
                    module.verify_model_assets(root)
                    with self.assertRaisesRegex(ValueError, 'receipt'):
                        setup(root, check=True, kind=other)
                    (root / 'model.safetensors').write_bytes(b'corrupted')
                    with self.assertRaisesRegex(ValueError, 'checksum'):
                        setup(root, check=True, kind=kind)

    def test_check_mode_never_installs_and_checks_model_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            executable = root / 'conda'
            log = root / 'calls.jsonl'
            executable.write_text(f'#!{sys.executable}\nimport json,os,sys\n'
                'with open(os.environ["SEMANTIC_TEST_LOG"],"a") as f:f.write(json.dumps(sys.argv[1:])+"\\n")\n')
            executable.chmod(0o755)
            result = subprocess.run(['bash', 'scripts/setup/setup_semantic_parsing_env.sh', '--check',
                '--model-dir', str(root / 'model with spaces')], env={**os.environ,
                'PATH': str(root) + os.pathsep + os.environ['PATH'], 'SEMANTIC_TEST_LOG': str(log)},
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertFalse(any('create' in c or 'install' in c for c in calls))
            self.assertIn('--check', calls[-1])
            self.assertIn(str(root / 'model with spaces'), calls[-1])
