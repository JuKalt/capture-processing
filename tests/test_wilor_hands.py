"""Optional WiLoR hand stage: options, crops, multi-view fusion and the refinement's finger target."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from capture_processing.utils import wilor_hands as wh


def random_rotations(count, seed):
    return Rotation.random(count, random_state=seed).as_matrix()


class OptionTests(unittest.TestCase):
    def test_stage_is_opt_in_and_needs_the_keypoints(self):
        self.assertFalse(wh.options_from_args(SimpleNamespace()).enabled)
        self.assertTrue(wh.options_from_args(SimpleNamespace(wilor_hands=True)).enabled)
        for name in ('sapiens_keypoints', 'semantic_refinement'):
            self.assertFalse(wh.options_from_args(SimpleNamespace(wilor_hands=True, **{name: False})).enabled, name)

    def test_cli_flags(self):
        parser = argparse.ArgumentParser()
        wh.add_arguments(parser)
        self.assertFalse(parser.parse_args([]).wilor_hands)
        args = parser.parse_args(['--wilor-hands', '--wilor-repo', '/x/WiLoR', '--mano-dir', '/x/mano'])
        options = wh.options_from_args(args)
        self.assertTrue(options.enabled)
        self.assertEqual((options.repo, options.mano_dir), ('/x/WiLoR', '/x/mano'))

    def test_settings_exclude_machine_paths(self):
        a = wh.WilorOptions(enabled=True, repo='/a', mano_dir='/a', python='p', device='cuda:1')
        b = wh.WilorOptions(enabled=True, repo='/b', mano_dir='/b', python='q', device=None)
        self.assertEqual(wh.stage_signature(a), wh.stage_signature(b))
        self.assertNotEqual(wh.stage_signature(a), wh.stage_signature(wh.WilorOptions(batch_size=8)))
        with self.assertRaises(ValueError):
            wh.WilorOptions(min_points=0).validate()

    def test_missing_checkout_names_the_setup_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'setup_wilor_env.sh'):
                wh.verify_assets(wh.WilorOptions(repo=tmp, mano_dir=tmp))


class CropTests(unittest.TestCase):
    def test_hand_boxes_need_enough_confident_keypoints(self):
        from capture_processing.tools.run_wilor_hands import HANDS, hand_boxes
        points = np.zeros((2, 308, 2))
        usable = np.zeros((2, 308), bool)
        right = HANDS[1]
        points[0, right] = np.stack([np.linspace(100, 300, 21), np.linspace(200, 260, 21)], -1)
        usable[0, right[:6]] = True                 # frame 0: right hand with six keypoints
        usable[1, HANDS[0][:5]] = True              # frame 1: left hand with only five
        options = wh.WilorOptions()
        boxes = hand_boxes([10, 11], points, usable, options)
        self.assertEqual(len(boxes), 1)
        row, is_right, centre, size = boxes[0]
        used = points[0, right[:6]]
        extent = (used.max(0) - used.min(0)).max()
        self.assertEqual((row, is_right), (0, 1))
        np.testing.assert_allclose(centre, (used.min(0) + used.max(0)) / 2)
        self.assertAlmostEqual(size, extent * options.box_scale * options.rescale)
        self.assertEqual(hand_boxes([10, 11], points, usable, wh.WilorOptions(min_size=1e3)), [])

    def test_ray_rotation_points_the_optical_axis_at_the_crop(self):
        from capture_processing.tools.run_wilor_hands import ray_rotation
        K = np.array([[1000., 0, 640], [0, 1000., 360], [0, 0, 1]])
        for uv in ((640, 360), (100, 50), (1200, 700)):
            R = ray_rotation(K, uv)
            ray = np.linalg.solve(K, [*uv, 1.])
            np.testing.assert_allclose(R @ [0, 0, 1], ray / np.linalg.norm(ray), atol=1e-12)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.subject = Path(self.tmp.name)
        (self.subject / wh.ROOT).mkdir()
        self.cameras = ['cam00', 'cam01', 'cam02', 'cam03']
        self.R = random_rotations(4, 0)                       # world -> camera
        self.orient = random_rotations(1, 1)[0]               # true right-hand orientation (world)
        self.fingers = Rotation.random(15, random_state=2).as_rotvec() * .3

    def write(self, camera, rows):
        """rows: (frame, right, world orientation, finger rotvecs [15,3])."""
        c = self.cameras.index(camera)
        np.savez(wh.output_path(self.subject, camera),
                 frame=np.array([r[0] for r in rows], np.int64), right=np.array([r[1] for r in rows], np.uint8),
                 box_center=np.zeros((len(rows), 2), np.float32), box_size=np.ones(len(rows), np.float32),
                 orient=np.array([self.R[c] @ r[2] for r in rows], np.float32),
                 hand_pose=np.array([r[3] for r in rows], np.float32), keypoints=np.zeros((len(rows), 21, 2), np.float32))

    def tearDown(self):
        self.tmp.cleanup()

    def test_views_that_disagree_on_the_hand_are_dropped(self):
        flipped = Rotation.from_euler('y', 180, degrees=True).as_matrix() @ self.orient
        noisy = Rotation.from_rotvec(np.full(3, .02)).as_matrix() @ self.orient
        wrong = -self.fingers
        self.write('cam00', [(5, 1, self.orient, self.fingers), (6, 1, self.orient, self.fingers)])
        self.write('cam01', [(5, 1, noisy, self.fingers)])
        self.write('cam02', [(5, 1, flipped, wrong), (5, 0, self.orient, wrong)])
        self.write('cam03', [(9, 1, self.orient, self.fingers)])          # frame outside the fit
        fused = wh.fuse_hand_targets(self.subject, self.cameras, self.R, [5, 6, 7])
        pose, valid = fused['right']
        np.testing.assert_array_equal(valid, [True, False, False])       # frame 6 has one view only
        np.testing.assert_allclose(pose[0], self.fingers, atol=1e-5)     # the flipped view is ignored
        self.assertFalse(fused['left'][1].any())                         # one left view is not enough

    def test_missing_cameras_are_skipped(self):
        self.write('cam00', [(5, 1, self.orient, self.fingers)])
        self.write('cam01', [(5, 1, self.orient, self.fingers)])
        fused = wh.fuse_hand_targets(self.subject, self.cameras, self.R, [5])
        self.assertTrue(fused['right'][1][0])

    def test_archive_validation(self):
        self.write('cam00', [(5, 1, self.orient, self.fingers)])
        path = wh.output_path(self.subject, 'cam00')
        self.assertTrue(wh.valid_archive(path, [5]))
        self.assertFalse(wh.valid_archive(path, [6]))
        path.write_bytes(b'damaged')
        self.assertFalse(wh.valid_archive(path, [5]))

    def test_robust_mean(self):
        base = random_rotations(1, 3)[0]
        near = np.stack([Rotation.from_rotvec(v).as_matrix() @ base for v in np.random.default_rng(0).normal(0, .02, (5, 3))])
        far = Rotation.from_euler('x', 90, degrees=True).as_matrix() @ base
        mean, keep = wh.robust_mean(np.concatenate([near, far[None]]))
        np.testing.assert_array_equal(keep, [True] * 5 + [False])
        self.assertLess(np.degrees(Rotation.from_matrix(mean @ base.T).magnitude()), 2)
        self.assertIsNone(wh.robust_mean(near[:1])[0])


class RefinementTests(unittest.TestCase):
    def test_rotation_matrices_match_scipy(self):
        import torch
        from capture_processing.tools.refine_smplx_semantic import rotation_matrices
        rotvec = Rotation.random(20, random_state=4).as_rotvec()
        rotvec[0] = 0
        np.testing.assert_allclose(rotation_matrices(torch.as_tensor(rotvec)).numpy(),
                                   Rotation.from_rotvec(rotvec).as_matrix(), atol=1e-6)

    def test_refinement_flags(self):
        from capture_processing.tools.refine_smplx_semantic import parse_args
        args = parse_args(['--subject-root', '/x'])
        self.assertEqual((args.no_wilor_hands, args.w_hand_target, args.wilor_max_deg), (False, 20., 25.))
        self.assertTrue(parse_args(['--subject-root', '/x', '--no-wilor-hands']).no_wilor_hands)

    def test_semantic_fit_uses_wilor_only_when_requested_and_present(self):
        from capture_processing.utils.mamma_semantic_fit import uses_wilor
        with tempfile.TemporaryDirectory() as tmp:
            subject = Path(tmp)
            for root in ('sapiens_keypoints', wh.ROOT):
                (subject / root).mkdir()
                (subject / root / 'manifest.json').write_text(json.dumps({'complete': True}))
            self.assertTrue(uses_wilor(subject, keypoints=True, wilor=True))
            self.assertFalse(uses_wilor(subject, keypoints=True, wilor=False))
            self.assertFalse(uses_wilor(subject, keypoints=False, wilor=True))
            (subject / wh.ROOT / 'manifest.json').unlink()
            self.assertFalse(uses_wilor(subject, keypoints=True, wilor=True))


if __name__ == '__main__':
    unittest.main()
