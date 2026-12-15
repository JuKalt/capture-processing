"""Limb resets, semantic losses, chunk blending and the semantic-refinement stage contract."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from capture_processing.tools.refine_smplx_semantic import blend_chunks, blend_rotvecs, chunk_rows
from capture_processing.utils.limb_reinit import global_rotations, kabsch, reinitialise_limbs, rotation_angle
from capture_processing.utils.semantic_losses import IGNORE_TARGET, encode_targets, semantic_loss
from capture_processing.utils.smplx_parts import BACKGROUND, COVERED, PARTS

PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
P = {name: i for i, name in enumerate(PARTS)}


class Chain:
    """Toy kinematic body: each landmark is a fixed offset rotated by its joint's global rotation."""

    def __init__(self, joints, per_joint=8, seed=0):
        rng = np.random.default_rng(seed)
        self.joints = np.repeat(joints, per_joint)
        self.offsets = rng.normal(size=(len(self.joints), 3)) * .05 + [0, -.2, 0]

    def __call__(self, body_pose, global_orient):
        world = global_rotations(global_orient, body_pose, PARENTS)
        return np.einsum('fkij,kj->fki', world[:, self.joints], self.offsets)


class LimbResetTests(unittest.TestCase):
    def setUp(self):
        self.chain = Chain([2, 5, 8])  # right hip, knee, ankle
        self.orient = np.zeros((2, 3))
        self.true = np.zeros((2, 63))
        self.true[:, 3 * 4:3 * 5] = [.6, 0, 0]  # bent right knee
        self.targets = self.chain(self.true, self.orient)
        self.valid = np.ones(self.targets.shape[:2], bool)

    def reset(self, start, **kwargs):
        pose, corrections = reinitialise_limbs(lambda p: self.chain(p, self.orient), self.orient, start,
                                               PARENTS, self.chain.joints, self.targets, self.valid, **kwargs)
        error = np.linalg.norm(self.chain(pose, self.orient) - self.targets, axis=-1).max()
        return pose, corrections, error

    def test_kabsch_recovers_rotation(self):
        R = Rotation.from_rotvec([.3, -1.2, .5]).as_matrix()
        points = np.random.default_rng(1).normal(size=(20, 3))
        np.testing.assert_allclose(kabsch(points, points @ R.T + 2), R, atol=1e-8)
        self.assertAlmostEqual(rotation_angle(R), np.degrees(np.linalg.norm([.3, -1.2, .5])), places=6)

    def test_flipped_foot_is_restored(self):
        start = self.true.copy()
        start[:, 3 * 7:3 * 8] = [0, np.pi * .95, 0]  # right ankle turned ~170 degrees
        _, corrections, error = self.reset(start)
        self.assertLess(error, 1e-6)
        self.assertEqual({c['joint'] for c in corrections}, {'right_ankle'})

    def test_parent_corrected_before_child(self):
        start = self.true.copy()
        start[:, 3 * 1:3 * 2] = [0, 0, 1.2]   # right hip twisted
        start[:, 3 * 4:3 * 5] = [-.6, 0, 0]   # knee bent the wrong way
        _, corrections, error = self.reset(start)
        self.assertLess(error, 1e-6)
        self.assertEqual([c['joint'] for c in corrections if c['frame_index'] == 0], ['right_hip', 'right_knee'])

    def test_moderate_offsets_need_the_offset_trigger(self):
        start = self.true.copy()
        start[:, 3 * 1:3 * 2] = [0, 0, .55]   # ~32 degrees at the hip
        _, corrections, _ = self.reset(start)
        self.assertEqual(corrections, [])
        _, corrections, error = self.reset(start, offset_angle=15., offset_cm=1.)
        self.assertLess(error, 1e-6)
        self.assertTrue(corrections)

    def test_too_few_landmarks_and_veto_keep_the_pose(self):
        start = self.true.copy()
        start[:, 3 * 7:3 * 8] = [0, np.pi * .95, 0]
        pose, corrections, _ = self.reset(start, min_points=20)
        np.testing.assert_array_equal(pose, start)
        pose, corrections, _ = self.reset(start, accept=lambda f, old, new: (False, {'reason': 'images disagree'}))
        np.testing.assert_array_equal(pose, start)
        self.assertTrue(corrections and not any(c['accepted'] for c in corrections))


class SemanticLossTests(unittest.TestCase):
    def test_target_roles(self):
        label = np.full((12, 12), 255, np.uint8)
        label[3:9, 3:6] = P['left_hand']
        label[3:9, 6:9] = COVERED
        mask = np.zeros((12, 12), bool)
        mask[3:9, 3:9] = True
        confidence = np.ones((12, 12), np.float32)
        confidence[3, 3] = .1
        target, weight = encode_targets(label, confidence, mask, tolerance_px=1, min_confidence=.6, band_px=2)
        self.assertEqual(target[4, 4], P['left_hand'])
        self.assertEqual(target[3, 3], IGNORE_TARGET)        # low confidence
        self.assertEqual(target[4, 7], IGNORE_TARGET)        # clothing is never a target
        self.assertEqual(target[2, 5], IGNORE_TARGET)        # inside the mask tolerance band
        self.assertEqual(target[1, 5], BACKGROUND)           # background within the band
        self.assertEqual(target[0, 11], IGNORE_TARGET)       # far background
        self.assertEqual(float(weight[1, 5]), 1.)
        self.assertEqual(target[0, 5], IGNORE_TARGET)        # beyond the band

    def test_loss_rewards_correct_parts_and_ignores_clothing(self):
        target = torch.full((1, 16, 16), BACKGROUND, dtype=torch.uint8)
        target[0, 4:12, 4:8] = P['torso']
        target[0, 4:12, 8:12] = IGNORE_TARGET               # clothing over the right half
        weight = torch.ones(1, 16, 16)
        rendered = torch.zeros(1, 16, 16, len(PARTS))
        rendered[0, 4:12, 4:12, P['torso']] = 1             # body under the clothing too
        perfect = semantic_loss(rendered, target, weight, sigmas=(1.,))
        wrong = rendered.clone()
        wrong[0, 4:12, 4:8] = 0
        wrong[0, 4:12, 4:8, P['left_hand']] = 1
        self.assertLess(float(perfect), 1e-6)
        self.assertGreater(float(semantic_loss(wrong, target, weight, sigmas=(1.,))), .1)
        outside = rendered.clone()
        outside[0, 0:2, 4:8, P['torso']] = 1                # body on labelled background
        self.assertGreater(float(semantic_loss(outside, target, weight, sigmas=(1.,))), float(perfect))


class ChunkTests(unittest.TestCase):
    def test_chunks_cover_and_overlap(self):
        self.assertEqual(chunk_rows(30, 40, 8), [(0, 30)])
        chunks = chunk_rows(100, 40, 8)
        self.assertEqual(chunks[0], (0, 40))
        self.assertEqual(chunks[-1][1], 100)
        self.assertTrue(all(b[0] < a[1] for a, b in zip(chunks, chunks[1:])))
        self.assertGreaterEqual(chunks[-1][1] - chunks[-1][0], 3)

    def test_blending_is_continuous(self):
        a = np.zeros((4, 6), np.float32)
        b = np.tile(np.float32([0, 0, 1, 0, 1, 0]), (4, 1))
        np.testing.assert_allclose(blend_rotvecs(a, b, np.zeros(4)), a, atol=1e-6)
        np.testing.assert_allclose(blend_rotvecs(a, b, np.ones(4)), b, atol=1e-6)
        np.testing.assert_allclose(blend_rotvecs(a, b, np.full(4, .5)), b / 2, atol=1e-6)
        chunks = [(0, 6), (4, 10)]
        results = [{'body_pose': np.zeros((6, 3), np.float32), 'transl': np.zeros((6, 3), np.float32)},
                   {'body_pose': np.full((6, 3), .3, np.float32), 'transl': np.ones((6, 3), np.float32)}]
        merged = blend_chunks(chunks, results, 10, ['body_pose', 'transl'])
        np.testing.assert_allclose(merged['transl'][:, 0], [0, 0, 0, 0, 1 / 3, 2 / 3, 1, 1, 1, 1], atol=1e-6)
        self.assertTrue(np.all(np.diff(merged['body_pose'][:, 0]) >= -1e-6))


class SemanticStageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.subject = Path(temporary.name) / 'subject'
        self.subject.mkdir()
        self.fields = {'global_orient': np.zeros((2, 3)), 'transl': np.zeros((2, 3)), 'body_pose': np.zeros((2, 63)),
                       'jaw_pose': np.zeros((2, 3)), 'left_hand_pose': np.zeros((2, 45)),
                       'right_hand_pose': np.zeros((2, 45)), 'betas': np.zeros((1, 16)), 'expression': np.zeros((2, 10))}
        np.savez(self.subject / 'smpl_params.npz', **self.fields)
        np.savez(self.subject / 'smpl_params_confidence.npz', **self.fields, flat_hand_mean=True)
        self.args = SimpleNamespace(smplx_source='mamma', mamma_confidence_fit=True, semantic_parsing=True,
                                    mamma_repo_path=None, mamma_out_tag='vci', mamma_python='python',
                                    mamma_force=False, device='cpu')
        self.calls = 0
        self.signature = 'inputs-v1'

    def refine(self, command, **kwargs):
        self.calls += 1
        output = Path(command[command.index('--output-dir') + 1])
        np.savez(output / 'smpl_params_semantic.npz', **{**self.fields, 'body_pose': np.full((2, 63), .1)},
                 flat_hand_mean=True)
        (output / 'refine_report.json').write_text(json.dumps({
            'reprojection_error': {'units': 'px', 'summary': {'count': 2, 'mean': 10.}, 'per_frame': [10., 10.]},
            'limb_resets_kept': 1, 'safety_reverted_frames': []}))

    def ensure(self):
        from capture_processing.utils import mamma_semantic_fit as stage
        with patch.object(stage, 'inputs', lambda *a: (self.subject / 'smpl_params_confidence.npz', None, None, self.signature)), \
             patch('capture_processing.utils.mamma.resolve_mamma_repo', return_value=self.subject), \
             patch('capture_processing.utils.mamma._mamma_subprocess_env', return_value={}), \
             patch.object(stage.subprocess, 'run', side_effect=self.refine):
            stage.ensure_semantic_fit(self.subject, self.args)

    def test_requested_needs_confidence_fit_and_semantic_labels(self):
        from capture_processing.utils.mamma_semantic_fit import requested
        self.assertTrue(requested(self.args))
        for name, value in (('semantic_refinement', False), ('mamma_confidence_fit', False),
                            ('semantic_parsing', False), ('smplx_source', 'smplx')):
            self.assertFalse(requested(SimpleNamespace(**{**vars(self.args), name: value})), name)

    def test_stage_writes_outputs_reuses_them_and_reruns_on_new_inputs(self):
        from capture_processing.utils.mamma_semantic_fit import DIAGNOSTICS, PARAMS, semantic_fit_complete
        self.assertFalse(semantic_fit_complete(self.subject))
        self.ensure()
        self.assertEqual(self.calls, 1)
        self.assertTrue(semantic_fit_complete(self.subject))
        diagnostics = json.loads((self.subject / DIAGNOSTICS).read_text())
        self.assertEqual(diagnostics['source_sha256'], hashlib.sha256((self.subject / PARAMS).read_bytes()).hexdigest())
        self.ensure()
        self.assertEqual(self.calls, 1)
        self.signature = 'inputs-v2'
        self.ensure()
        self.assertEqual(self.calls, 2)
        (self.subject / PARAMS).write_bytes(b'damaged')
        self.assertFalse(semantic_fit_complete(self.subject))

    def test_failed_refinement_keeps_earlier_fits(self):
        from capture_processing.utils.mamma_semantic_fit import PARAMS
        import subprocess
        def fail(*args, **kwargs):
            raise subprocess.CalledProcessError(1, 'refine')
        self.refine = fail
        with self.assertRaisesRegex(RuntimeError, 'earlier fits are unchanged'):
            self.ensure()
        self.assertFalse((self.subject / PARAMS).exists())
        self.assertTrue((self.subject / 'smpl_params_confidence.npz').is_file())

    def test_old_hand_convention_fails_before_refining(self):
        from capture_processing.utils import mamma_semantic_fit as stage
        np.savez(self.subject / 'smpl_params_confidence.npz', **self.fields)
        (self.subject / 'semantic_parsing').mkdir()
        (self.subject / 'semantic_parsing/manifest.json').write_text('{}')
        run = self.subject / 'mamma_confidence_output/ma_3d/vci/subject/images/run_args.json'
        run.parent.mkdir(parents=True)
        run.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'old MAMMA hand convention'):
            stage.inputs(self.subject, self.subject)
        with patch('capture_processing.utils.mamma.resolve_mamma_repo', return_value=self.subject), \
             patch.object(stage.subprocess, 'run', side_effect=self.refine):
            with self.assertRaises(ValueError):
                stage.ensure_semantic_fit(self.subject, self.args)
        self.assertEqual(self.calls, 0)

    def test_fit_metrics_reports_the_refined_fit(self):
        from capture_processing.utils.fit_metrics import _expected_ids, _fit
        self.ensure()
        entry = _fit(self.subject, 'smplx_semantic', _expected_ids(self.subject))
        self.assertEqual(entry['status'], 'complete')
        self.assertIn('reprojection_error', entry['metrics'])


if __name__ == '__main__':
    unittest.main()
