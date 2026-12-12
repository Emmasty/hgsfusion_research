import unittest

import numpy as np

from pcdet.datasets.augmentor.augmentor_utils import random_flip_along_x
from pcdet.datasets.augmentor.data_augmentor import DataAugmentor


class FusionFlipTest(unittest.TestCase):
    def test_world_transform_applied_once(self):
        aug = DataAugmentor.__new__(DataAugmentor)
        for flip in (False, True):
            boxes = np.array([[10., 2., .5, 4., 2., 1., .3]])
            points = boxes[:, :3].copy()
            random_flip_along_x(boxes, points, enable=flip)
            image = np.arange(24).reshape(3, 8)
            data = dict(gt_boxes=boxes, points=points, flip_x=flip,
                        gt_boxes2d=np.array([[1., 0., 4., 2.]]),
                        images=image, depth_maps=image, foreground=image)
            result = aug.random_image_flip_fusion(data, {'ALONG_AXIS_LIST': ['horizontal']})
            np.testing.assert_allclose(result['gt_boxes'][:, :3], points)
            self.assertEqual(result['gt_boxes'][0, 6], -.3 if flip else .3)
            for key in ('images', 'foreground', 'depth_maps'):
                np.testing.assert_array_equal(result[key], image[:, ::-1] if flip else image)
            np.testing.assert_allclose(result['gt_boxes2d'][0, [0, 2]], [4, 7] if flip else [1, 4])

    def test_projection_after_rotation_scaling_and_flip(self):
        import torch
        from diffusion_online.image_depth_supervision import reflect_image_sampling_grid
        from pcdet.datasets.dataset import DatasetTemplate

        # A world point projects to pixel 2 in a 9-pixel-wide camera.
        camera = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
        point = np.array([10., 2., 0.])
        for flip in (False, True):
            data = dict(flip_x=flip, noise_rot=.21, noise_scale=1.03)
            transform = DatasetTemplate.set_lidar_aug_matrix(None, data)['lidar_aug_matrix']
            angle = data['noise_rot']
            c, s = np.cos(angle), np.sin(angle)
            actual = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ (
                point * [1, -1 if flip else 1, 1]) * data['noise_scale']
            original = (np.linalg.inv(transform) @ np.r_[actual, 1])[:3]
            x, y, z = camera @ original
            u = 4 + 10*x/z
            grid = torch.tensor([u / 4 - 1, y, z]).reshape(1, 1, 1, 1, 3)
            reflected = reflect_image_sampling_grid(grid, torch.tensor([[5, 9]]), torch.tensor([flip]))
            self.assertAlmostEqual(float((reflected[..., 0]+1)*4), 6 if flip else 2, places=5)
            self.assertAlmostEqual(float(reflected[..., 2]), 10, places=5)
