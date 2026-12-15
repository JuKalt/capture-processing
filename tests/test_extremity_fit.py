"""Hand/foot keypoint stage: detection bookkeeping, robust triangulation and the shared bone losses."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from capture_processing.utils import extremity_fit as ef
from capture_processing.utils import sapiens_keypoints as sk


def cameras(count=6, radius=3.):
    """Cameras on a circle looking at the origin: K [C,3,3], R [C,3,3], T [C,3], P [C,3,4]."""
    K, R, T = [], [], []
    for i in range(count):
        angle = 2 * np.pi * i / count
        centre = np.array([radius * np.sin(angle), 0., radius * np.cos(angle)])
        z = -centre / np.linalg.norm(centre)
        x = np.cross([0., 1., 0.], z)
        x /= np.linalg.norm(x)
        rotation = np.stack([x, np.cross(z, x), z])
        K.append(np.array([[1000., 0, 500], [0, 1000., 500], [0, 0, 1]]))
        R.append(rotation)
        T.append(-rotation @ centre)
    K, R, T = map(np.array, (K, R, T))
    return K, R, T, np.einsum('cij,cjk->cik', K, np.concatenate([R, T[..., None]], -1))


def project(P, X):
    h = np.concatenate([X, np.ones_like(X[..., :1])], -1)
    p = np.einsum('cij,fkj->fcki', P, h)
    return p[..., :2] / p[..., 2:]


class LayoutTests(unittest.TestCase):
    def test_hands_and_feet_share_one_bone_layout(self):
        names = [e.name for e in ef.EXTREMITIES]
        self.assertEqual(names, ['left_hand', 'right_hand', 'left_foot', 'right_foot'])
        for e in ef.EXTREMITIES:
            side = e.name.split('_')[0]
            self.assertEqual(len(e.bones), 20 if 'hand' in e.name else 3)
            for (a, b), (ja, jb) in e.bones:
                self.assertTrue(0 <= a < sk.NUM_KEYPOINTS and 0 <= b < sk.NUM_KEYPOINTS)
                # SMPL-X joints of this side only.
                inverse = {v: k for k, v in ef.SMPLX_JOINTS.items()}
                self.assertTrue(inverse[ja].startswith(side) and inverse[jb].startswith(side))
        # Each finger chain starts at the wrist and ends at its tip.
        hand = ef.EXTREMITIES[0]
        self.assertEqual(hand.bones[0][0][0], sk.BODY['left_wrist'])
        self.assertEqual(hand.bones[3][1][1], ef.SMPLX_JOINTS['left_thumb_tip'])
        self.assertEqual(len(set(sk.hand_keypoints('left').values()) | set(sk.hand_keypoints('right').values())), 40)


class TriangulationTests(unittest.TestCase):
    def test_rejects_swapped_views_and_needs_three_agreeing_cameras(self):
        K, R, T, P = cameras(8)
        X = np.array([[[0., 0., 0.], [.4, .2, 0.]]])   # left and right hand
        points = project(P, X)
        weights = np.ones(points.shape[:3])
        # Two cameras swap the keypoints (left/right confusion); one sees nothing.
        points[:, [1, 4]] = points[:, [1, 4]][..., ::-1, :]
        weights[:, 6] = 0
        found, ok, inliers = ef.triangulate_keypoints(points, weights, P)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(found, X, atol=1e-6)
        self.assertFalse(inliers[0, [1, 4, 6]].any())
        # A keypoint confidently seen by only two cameras is not trusted.
        weights[:] = 0
        weights[:, :2] = 1
        self.assertFalse(ef.triangulate_keypoints(points, weights, P)[1].any())


class LossTests(unittest.TestCase):
    def test_direction_targets_drop_implausible_bones(self):
        extremity = ef.EXTREMITIES[2]
        X = np.zeros((1, sk.NUM_KEYPOINTS, 3))
        ok = np.zeros((1, sk.NUM_KEYPOINTS), bool)
        heel, big, small = (sk.BODY[f'left_{n}'] for n in ('heel', 'big_toe', 'small_toe'))
        X[0, heel], X[0, big], X[0, small] = [0, 0, 0], [.2, 0, 0], [.18, 0, -.06]
        ok[0, [heel, big, small]] = True
        rest = np.array([.2, .19, .063])
        target, valid = ef.bone_targets((extremity,), X, ok, rest)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(target[0, 0], [1, 0, 0])
        X[0, small] = [3, 0, 0]  # wrong detection: bones to it become far too long
        self.assertEqual(ef.bone_targets((extremity,), X, ok, rest)[1].tolist(), [[True, False, False]])

    def test_losses_vanish_at_the_target_and_finger_prior_allows_flexion(self):
        import torch
        joints = torch.tensor([[[0., 0, 0], [1., 0, 0], [1., 1, 0]]])
        pairs = torch.tensor([[0, 1], [1, 2]])
        target = torch.tensor([[[1., 0, 0], [0., 1, 0]]])
        valid = torch.ones(1, 2, dtype=torch.bool)
        self.assertAlmostEqual(float(ef.direction_loss(joints, pairs, target, valid)), 0, places=6)
        errors = ef.angle_errors(joints.numpy(), pairs.numpy(), np.array([[[0., 1, 0], [0., 1, 0]]]), valid.numpy())
        np.testing.assert_allclose(errors, [[90, 0]], atol=1e-6)
        mean = np.tile([0., 0., .3], 15)
        axes = torch.as_tensor(ef.finger_axes(mean), dtype=torch.float32)
        flexed = torch.as_tensor(np.tile([0., 0., .8], 15), dtype=torch.float32)[None]
        twisted = torch.as_tensor(np.tile([.8, 0., 0.], 15), dtype=torch.float32)[None]
        backwards = torch.as_tensor(np.tile([0., 0., -.8], 15), dtype=torch.float32)[None]
        self.assertAlmostEqual(float(ef.finger_prior(flexed, axes)), 0, places=6)
        self.assertGreater(float(ef.finger_prior(twisted, axes)), .5)
        self.assertGreater(float(ef.finger_prior(backwards, axes)), .3)

    def test_held_out_check_compares_projected_and_detected_bones(self):
        K, R, T, P = cameras(4)
        joints = np.zeros((1, 80, 3))
        joints[0, 1] = [.1, 0, 0]
        pairs = np.array([[0, 1]])
        keypoint_pairs = np.array([[5, 6]])
        points = np.zeros((1, 4, sk.NUM_KEYPOINTS, 2))
        points[:, :, [5, 6]] = project(P, joints[:, :2])
        weights = np.ones((1, 4, sk.NUM_KEYPOINTS))
        errors = ef.projected_angle_errors(joints, pairs, keypoint_pairs, points, weights, K, R, T)
        np.testing.assert_allclose(errors[np.isfinite(errors)], 0, atol=1e-6)
        weights[:, 0, 6] = .1
        self.assertTrue(np.isnan(errors).sum() < np.isnan(
            ef.projected_angle_errors(joints, pairs, keypoint_pairs, points, weights, K, R, T)).sum())


class KeypointStageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.subject = Path(temporary.name) / 'subject'
        for camera in ('cam00', 'cam01'):
            for frame in (0, 1):
                (self.subject / 'images' / camera).mkdir(parents=True, exist_ok=True)
                (self.subject / 'masks' / camera).mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (64, 48), (90, 90, 90)).save(self.subject / 'images' / camera / f'color_{frame:08d}.jpg')
                mask = np.zeros((48, 64), np.uint8)
                if not (camera == 'cam01' and frame == 1):   # the person left this close-up
                    mask[8:40, 20:44] = 255
                mask[0, 0] = 255                              # a speck at the border
                Image.fromarray(mask).save(self.subject / 'masks' / camera / f'mask_{frame:08d}.png')

    def options(self):
        return sk.KeypointOptions(batch_size=2, min_person_pixels=50, border_fraction=.05, mask_tolerance_px=4)

    def test_person_box_ignores_specks_and_empty_views(self):
        from capture_processing.tools.run_sapiens_keypoints import person_box
        mask = np.zeros((48, 64), bool)
        mask[0, 0] = True
        self.assertIsNone(person_box(mask, self.options()))
        mask[8:40, 20:44] = True
        np.testing.assert_array_equal(person_box(mask, self.options()), [20, 8, 24, 32])

    def test_run_records_absent_people_and_invalid_keypoints(self):
        from capture_processing.tools import run_sapiens_keypoints as worker
        calls = []

        def predictor(crops, boxes):
            calls.append(len(crops))
            points = np.tile(np.array([[30., 20.]], np.float32), (len(crops), sk.NUM_KEYPOINTS, 1))
            points[:, 1] = [1., 1.]      # at the image border
            points[:, 2] = [60., 45.]    # far from the person
            return points, np.ones((len(crops), sk.NUM_KEYPOINTS), np.float32)

        with contextlib.redirect_stdout(io.StringIO()):
            worker.run(self.subject, self.options(), predictor=predictor, workers=0)
        self.assertEqual(sum(calls), 3)
        self.assertTrue(sk.keypoints_complete(self.subject, self.options()))
        points, weights = sk.load_keypoints(self.subject, ['cam00', 'cam01', 'cam09'], [0, 1, 7])
        self.assertEqual(weights.shape, (3, 3, sk.NUM_KEYPOINTS))
        self.assertTrue((weights[:2, 0, 0] == 1).all())
        self.assertEqual(float(weights[1, 1].max()), 0)         # nobody in cam01 frame 1
        self.assertEqual(float(weights[0, 0, 1]), 0)            # border
        self.assertEqual(float(weights[0, 0, 2]), 0)            # off the mask
        self.assertEqual(float(weights[:, 2].max()), 0)         # unknown camera
        self.assertEqual(float(weights[2].max()), 0)            # unknown frame
        # A changed mask invalidates only that camera.
        manifest = json.loads((self.subject / sk.ROOT / 'manifest.json').read_text())
        Image.new('L', (64, 48), 0).save(self.subject / 'masks' / 'cam00' / 'mask_00000000.png')
        self.assertFalse(sk.keypoints_complete(self.subject, self.options()))
        calls.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            worker.run(self.subject, self.options(), predictor=predictor, workers=0)
        self.assertEqual(sum(calls), 1)
        self.assertEqual(json.loads((self.subject / sk.ROOT / 'manifest.json').read_text())['cameras']['cam01'],
                         manifest['cameras']['cam01'])


if __name__ == '__main__':
    unittest.main()
