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
