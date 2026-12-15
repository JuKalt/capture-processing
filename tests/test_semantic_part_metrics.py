"""Part taxonomy, view counts, aggregation and projection for the semantic SMPL-X diagnosis."""
import unittest

import numpy as np
import torch

from capture_processing.tools.diagnose_smplx_semantic import build_report, load_view
from capture_processing.utils.camera import resize_to_long_edge
from capture_processing.utils.nvdiff_render import clip_positions, scale_intrinsics
from capture_processing.utils.semantic_part_metrics import (
    NP, SCALARS, derived, frame_swap_votes, joint_jitter, robust_z, view_counts)
from capture_processing.utils.semantic_schema import FINE
from capture_processing.utils.smplx_parts import (
    BACKGROUND, COVERED, IGNORE, JOINT_PARTS, MIRROR_PAIRS, PARTS, face_parts, fine_label_lut, vertex_parts)

P = {name: i for i, name in enumerate(PARTS)}


class TaxonomyTests(unittest.TestCase):
    def test_every_fine_label_has_a_role(self):
        lut = fine_label_lut()
        roles = {FINE[i]: int(lut[i]) for i in range(len(FINE))}
        self.assertEqual(roles['background'], IGNORE)
        self.assertEqual(roles['upper_clothing'], COVERED)
        self.assertEqual(roles['hair'], COVERED)
        self.assertEqual(roles['left_shoe'], P['left_foot'])
        self.assertEqual(roles['right_lower_arm'], P['right_lower_arm'])
        self.assertEqual(roles['tongue'], P['head'])
        self.assertEqual(lut[255], IGNORE)
        self.assertTrue(all(value != IGNORE for name, value in roles.items() if name != 'background'))

    def test_joint_parts_are_anatomical_and_mirrored(self):
        self.assertEqual(len(JOINT_PARTS), 55)
        self.assertEqual(JOINT_PARTS[16], P['left_upper_arm'])   # left shoulder moves the upper arm
        self.assertEqual(JOINT_PARTS[5], P['right_lower_leg'])   # right knee moves the shin
        self.assertTrue((JOINT_PARTS[25:40] == P['left_hand']).all())
        self.assertTrue((JOINT_PARTS[40:55] == P['right_hand']).all())
        for left, right in MIRROR_PAIRS:
            self.assertEqual(PARTS[left].replace('left_', ''), PARTS[right].replace('right_', ''))

    def test_vertex_and_face_parts(self):
        weights = np.zeros((4, 55))
        weights[[0, 1, 2, 3], [20, 20, 18, 0]] = 1
        parts = vertex_parts(weights)
        np.testing.assert_array_equal(parts, [P['left_hand'], P['left_hand'], P['left_lower_arm'], P['torso']])
        np.testing.assert_array_equal(face_parts([[0, 1, 2], [2, 3, 0], [2, 0, 1]], parts),
                                      [P['left_hand'], P['left_lower_arm'], P['left_hand']])
        with self.assertRaises(ValueError):
            vertex_parts(np.zeros((4, 24)))


def _views(rendered, mask, label, confidence=None, tolerance=0):
    rendered, mask, label = (torch.as_tensor(np.asarray(a))[None] for a in (rendered, mask, label))
    confidence = torch.ones(label.shape) if confidence is None else torch.as_tensor(confidence)[None]
    return view_counts(rendered, mask, label, confidence, tolerance_px=tolerance, min_confidence=.5)


class CountTests(unittest.TestCase):
    def test_containment_coverage_and_parts(self):
        B, H, LA, RA, C = BACKGROUND, P['head'], P['left_lower_arm'], P['right_lower_arm'], COVERED
        rendered = [[H, H, LA, B],
                    [H, H, LA, B],
                    [B, B, B, LA]]
        mask = [[1, 1, 1, 1],
                [1, 1, 1, 1],
                [0, 0, 0, 0]]
        label = [[H, C, RA, LA],
                 [H, C, LA, LA],
                 [IGNORE] * 4]
        scalars, confusion, areas = _views(rendered, mask, label)
        s = dict(zip(SCALARS, scalars[0]))
        self.assertEqual(s['rendered_px'], 7)
        self.assertEqual(s['outside_px'], 1)            # bottom-right body pixel outside the mask
        self.assertEqual(s['skin_px'], 6)               # clothing is never skin
        self.assertEqual(s['uncovered_px'], 2)          # labelled arm right of the render
        self.assertEqual(confusion[0, H, H], 2)
        self.assertEqual(confusion[0, RA, LA], 1)       # labelled right arm rendered as left arm
        self.assertEqual(confusion[0, LA, BACKGROUND], 2)
        self.assertEqual(areas[0, LA], 3)
        d = derived(scalars[0], confusion[0], min_part_px=1)
        self.assertAlmostEqual(d['outside_fraction'], 1 / 7)
        self.assertAlmostEqual(d['uncovered_skin_fraction'], 2 / 6)
        self.assertAlmostEqual(d['part_recall'][LA], 1 / 3)
        self.assertAlmostEqual(d['part_iou'][LA], 1 / 4)

    def test_tolerance_and_confidence(self):
        B, LA = BACKGROUND, P['left_lower_arm']
        rendered = [[LA, B, B]]
        label = [[LA, LA, LA]]
        scalars, confusion, _ = _views(rendered, [[1, 1, 1]], label, tolerance=1)
        s = dict(zip(SCALARS, scalars[0]))
        self.assertEqual(s['uncovered_px'], 1)          # only the pixel beyond one pixel tolerance
        self.assertEqual(confusion[0, LA, BACKGROUND], 1)
        self.assertEqual(confusion[0, LA, LA], 1)
        scalars, _, _ = _views(rendered, [[1, 1, 1]], label, confidence=[[1., .2, .2]])
        self.assertEqual(dict(zip(SCALARS, scalars[0]))['skin_px'], 1)

    def test_part_boundaries_are_not_compared(self):
        LU, LL = P['left_upper_arm'], P['left_lower_arm']
        scalars, confusion, _ = _views([[LU, LU, LL, LL]], [[1] * 4], [[LU, LL, LL, LL]], tolerance=1)
        # The mislabelled pixel 1 sits next to the boundary; only the outer pixels count.
        self.assertEqual(confusion[0].sum(), 2)
        self.assertEqual(confusion[0, LU, LU], 1)
        self.assertEqual(confusion[0, LL, LL], 1)


class AggregationTests(unittest.TestCase):
    def test_swap_votes_separate_fit_and_label_swaps(self):
        swaps = np.full((8, len(MIRROR_PAIRS)), np.nan)
        swaps[:4, 0] = [.9, .8, .7, .1]                 # frame 0: three of four cameras swapped
        swaps[4:, 0] = [.9, .0, .0, .0]                 # frame 1: one camera swapped
        swapped, seen, fit = frame_swap_votes(swaps, [0] * 4 + [1] * 4, [0, 1])
        np.testing.assert_array_equal(seen[:, 0], [4, 4])
        np.testing.assert_array_equal(swapped[:, 0], [3, 1])
        np.testing.assert_array_equal(fit[:, 0], [True, False])

    def test_jitter_needs_consecutive_frames(self):
        joints = np.zeros((5, 1, 3))
        joints[2, 0, 0] = 1.
        jitter = joint_jitter(joints, [0, 1, 2, 3, 5])
        self.assertTrue(np.isnan(jitter[0]) and np.isnan(jitter[3]) and np.isnan(jitter[4]))
        self.assertAlmostEqual(jitter[2], 1.)
        self.assertAlmostEqual(jitter[1], .5)

    def test_robust_z_floor(self):
        values = np.array([.001, .0011, .0009, .001, .001, .003])
        self.assertGreater(robust_z(values)[-1], 4)
        self.assertLess(robust_z(values, floor=.01)[-1], 1)

    def test_report_flags_swaps_and_outliers(self):
        frames = list(range(10))
        view_frames = np.repeat(frames, 4)
        cameras = ['cam00', 'cam01', 'cam02', 'cam03'] * 10
        scalars = np.tile([1000, 1000, 900, 1100, 0, 500, 0, 500], (40, 1)).astype(float)
        confusion = np.zeros((40, NP, NP + 1))
        left, right = MIRROR_PAIRS[0]
        confusion[:, left, left] = confusion[:, right, right] = 250
        confusion[np.arange(40) // 4 == 7] = 0          # frame 7: every camera swapped
        confusion[np.arange(40) // 4 == 7, left, right] = 250
        confusion[np.arange(40) // 4 == 7, right, left] = 250
        scalars[np.arange(40) // 4 == 3, 4] = 300       # frame 3: body far outside the mask
        jitter = {'body': np.full(10, .001), 'hands': np.full(10, .001)}
        settings = {'min_part_px': 50, 'outlier_z': 4., 'overlays': 2}
        report = build_report('smplx', frames, view_frames, cameras, scalars, confusion, jitter, None, settings)
        flagged = {f['frame_id']: f['reasons'] for f in report['flagged_frames']}
        self.assertIn('outside_fraction', flagged[3])
        self.assertIn('fit_swap_upper_arm', flagged[7])
        self.assertEqual(report['mirror_swaps']['upper_arm']['fit_swap_frames'], [7])
        self.assertEqual(set(report['worst_frames']), {3, 7})


class ProjectionTests(unittest.TestCase):
    def test_clip_space_matches_opencv_pixels(self):
        K = torch.tensor([[[100., 0, 31.5], [0, 120., 23.5], [0, 0, 1]]])
        R, T = torch.eye(3)[None], torch.tensor([[0., 0, 2]])
        vertices = torch.tensor([[0., 0, 0], [.3, -.2, 1.]])
        clip = clip_positions(vertices, K, R, T, 48, 64)[0]
        ndc = clip[:, :2] / clip[:, 3:]
        pixels = (vertices + T) @ K[0].T
        uv = pixels[:, :2] / pixels[:, 2:]
        expected = torch.stack([(2 * uv[:, 0] + 1) / 64 - 1, (2 * uv[:, 1] + 1) / 48 - 1], -1)
        torch.testing.assert_close(ndc, expected)
        depth = clip[:, 2] / clip[:, 3]
        self.assertTrue(((depth > -1) & (depth < 1)).all())

    def test_scaled_intrinsics_preserve_pixel_centres(self):
        K = scale_intrinsics([[1000, 0, 499.5], [0, 1000, 399.5], [0, 0, 1]], .5, .5)
        self.assertAlmostEqual(K[0, 2], 249.5)
        self.assertAlmostEqual(K[1, 1], 500)
        self.assertEqual(resize_to_long_edge(5328, 4608, 1024), (1024, 886))
        self.assertEqual(resize_to_long_edge(100, 50, 1024), (100, 50))


class LoadTests(unittest.TestCase):
    def test_load_view_maps_labels_confidence_and_mask(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            label = np.full((8, 8), FINE.index('upper_clothing'), np.uint8)
            label[:, :4] = FINE.index('left_hand')
            Image.fromarray(label).save(root / 'label.png')
            Image.fromarray(np.full((8, 8), 65535, np.uint16)).save(root / 'confidence.png')
            Image.fromarray(np.full((8, 8), 255, np.uint8)).save(root / 'mask.png')
            parts, confidence, mask = load_view(root / 'label.png', root / 'confidence.png', root / 'mask.png',
                                                (4, 4), fine_label_lut())
        self.assertEqual(parts.shape, (4, 4))
        self.assertTrue((parts[:, :2] == P['left_hand']).all() and (parts[:, 2:] == COVERED).all())
        self.assertTrue(np.allclose(confidence, 1) and mask.all())


if __name__ == '__main__':
    unittest.main()
