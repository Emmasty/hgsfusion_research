"""Check teacher geometry assumptions without datasets, CUDA or model weights."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('offline_supervision_audit',
    ROOT / 'tools/research/audit_diffusion_supervision.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class SurfaceTeacherTests(unittest.TestCase):
    def test_reachable_surface_is_considered_before_pixel_nearness(self):
        depth = np.zeros((7, 7), np.float32)
        depth[3, 3], depth[3, 4] = 30., 10.2
        target, valid, _ = audit.feasible_first_targets(depth, np.array([[3., 3.]]),
            np.array([10.]), np.array([-1.]), np.array([1.]), 2)
        self.assertTrue(valid.item())
        self.assertAlmostEqual(target.item(), 10.2, places=5)
        depth[3, 3], depth[3, 4] = 10., 13.
        _, valid, _ = audit.feasible_first_targets(depth, np.array([[3., 3.]]),
            np.array([10.]), np.array([-3.]), np.array([3.]), 2)
        self.assertFalse(valid.item())

    def test_inverse_depth_plane_and_no_extrapolation(self):
        pixels = np.array([[0., 0.], [8., 0.], [0., 8.], [8., 8.]])
        depths = 1 / (.1 + .0001 * pixels[:, 0] + .0002 * pixels[:, 1])
        queries = np.array([[1., 1.], [4., 5.], [7., 7.], [9., 9.]])
        target, valid = audit.interpolate_teacher(pixels, depths, queries)
        np.testing.assert_array_equal(valid, [True, True, True, False])
        expected = 1 / (.1 + .0001 * queries[:3, 0] + .0002 * queries[:3, 1])
        np.testing.assert_allclose(target[:3], expected, rtol=1e-12)
        self.assertEqual(target[3], 0.)

    def test_discontinuity_and_large_holes_are_rejected(self):
        pixels = np.array([[0., 0.], [8., 0.], [0., 8.], [8., 8.]])
        _, accepted = audit.interpolate_teacher(pixels, np.array([10., 10., 20., 20.]),
                                                np.array([[2., 2.], [6., 6.]]))
        self.assertFalse(accepted.any())
        _, accepted = audit.interpolate_teacher(pixels * 10, np.full(4, 10.),
                                                np.array([[20., 20.]]))
        self.assertFalse(accepted.any())

    def test_camera_box_uses_bottom_center_and_yaw(self):
        box = SimpleNamespace(loc=np.array([0., 1., 10.]), l=4., w=2., h=2., ry=np.pi / 2)
        points = np.array([[0., 0., 11.5], [1.5, 0., 10.], [0., 1.1, 10.], [0., -1.1, 10.]])
        np.testing.assert_array_equal(audit.object_ids(points, [box]), [0, -1, -1, -1])


if __name__ == '__main__':
    unittest.main()
