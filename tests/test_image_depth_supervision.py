"""Sparse image targets, valid-only focal loss and equivalent deferred lifting."""
import ast
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from kornia.losses import FocalLoss

from diffusion_online.image_depth_supervision import (
    sparse_image_depth_targets, image_boxes_to_feature_grid, reflect_image_sampling_grid,
)
from pcdet.utils import transform_utils


ROOT = Path(__file__).resolve().parents[1]
FFN = 'pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/'
F2V = 'pcdet/models/backbones_3d/vfe/image_vfe_modules/f2v/'


def definition(path, name, scope):
    """Use production definitions without importing the CUDA detector package."""
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    scope = dict(scope)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), scope)
    return scope[name]


compute_fg_mask = definition('pcdet/utils/loss_utils.py', 'compute_fg_mask', dict(torch=torch))
Balancer = definition(FFN + 'ddn_loss/balancer.py', 'Balancer',
    dict(torch=torch, nn=nn, loss_utils=SimpleNamespace(compute_fg_mask=compute_fg_mask)))
DDNLoss = definition(FFN + 'ddn_loss/ddn_loss.py', 'DDNLoss',
    dict(torch=torch, nn=nn, Balancer=Balancer, FocalLoss=FocalLoss, transform_utils=transform_utils))
DepthFFN = definition(FFN + 'depth_ffn.py', 'DepthFFN', dict(torch=torch, nn=nn, F=F,
    sparse_image_depth_targets=sparse_image_depth_targets, image_boxes_to_feature_grid=image_boxes_to_feature_grid))
Sampler = definition(F2V + 'sampler.py', 'Sampler', dict(torch=torch, nn=nn, F=F, partial=partial))
Projection = definition(F2V + 'frustum_to_voxel_multi_scale.py', 'FrustumToVoxelMultiScale',
    dict(torch=torch, nn=nn, F=F, checkpoint=checkpoint,
         reflect_image_sampling_grid=reflect_image_sampling_grid))
Collapse = definition('pcdet/models/backbones_3d/vfe/radar_occupancy_2d_v2.py',
                      'Conv2DCollapse', dict(torch=torch, nn=nn, F=F))


class ImageDepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_nearest_positive_depth_survives_downsampling_without_zero_averaging(self):
        depth = torch.zeros(1, 5, 9, requires_grad=True)
        with torch.no_grad():
            depth[0, 0, 0] = 10
            depth[0, 0, 1] = 5  # same output cell: nearest visible surface wins
            depth[0, 4, 8] = 20
            depth[0, 3, 4] = float('nan')
        target = sparse_image_depth_targets(depth, (3, 5), (5, 9), torch.tensor([[5, 9]]))
        self.assertFalse(target.requires_grad)
        self.assertEqual(float(target[0, 0, 0]), 5)
        self.assertEqual(float(target[0, 2, 4]), 20)
        self.assertEqual(int((target > 0).sum()), 2)

    def test_horizontal_flip_is_inside_valid_image_before_batch_padding(self):
        depth = torch.zeros(2, 3, 7)
        depth[:, 1, 1] = 12
        depth[0, 1, 6] = 99  # padding outside the first image must be ignored
        shapes = torch.tensor([[3, 5], [3, 7]])
        target = sparse_image_depth_targets(depth, (3, 7), (3, 7), shapes, torch.tensor([True, False]))
        self.assertEqual(float(target[0, 1, 3]), 12)
        self.assertEqual(float(target[1, 1, 1]), 12)
        self.assertEqual(int((target[0] > 0).sum()), 1)

    def test_grid_reflection_matches_target_flip_with_padding_and_keeps_depth(self):
        grid = torch.zeros(2, 1, 1, 1, 3)
        grid[..., 0] = 2 * 1 / 6 - 1  # original u=1 in padded width 7
        grid[..., 2] = .7
        result = reflect_image_sampling_grid(grid, torch.tensor([[3, 5], [3, 7]]),
                                             torch.tensor([True, False]))
        self.assertAlmostEqual(float(result[0, 0, 0, 0, 0]), 0., places=6)  # flipped u=3
        torch.testing.assert_close(result[1], grid[1])
        torch.testing.assert_close(result[..., 1:], grid[..., 1:])

    def test_box_scaling_does_not_mutate_augmented_boxes(self):
        boxes = torch.tensor([[[0., 0., 8., 4.]]])
        target = image_boxes_to_feature_grid(boxes, (3, 5), (5, 9))
        torch.testing.assert_close(target, torch.tensor([[[0., 0., 4., 2.]]]))
        torch.testing.assert_close(boxes, torch.tensor([[[0., 0., 8., 4.]]]))

    def test_sparse_focal_ignores_missing_out_of_range_and_nonfinite_labels(self):
        loss_fn = DDNLoss(weight=3., alpha=.25, gamma=2.,
            disc_cfg=dict(mode='UD', depth_min=1., depth_max=9., num_bins=4),
            fg_weight=13., bg_weight=1., downsample_factor=1, sparse_valid_only=True)
        logits = torch.zeros(1, 5, 2, 4, requires_grad=True)
        target = torch.tensor([[[3., 0., 12., float('nan')], [7., 0., 0., 0.]]])
        boxes = torch.tensor([[[0., 0., 1., 1.]]])
        loss, metrics = loss_fn(logits, target, boxes)
        binned = transform_utils.bin_depths(target, **loss_fn.disc_cfg, target=True)
        raw = loss_fn.loss_func(logits.float(), binned)
        expected = 3. * (13. * raw[0, 0, 0] + raw[0, 1, 0]) / 2
        torch.testing.assert_close(loss, expected)
        self.assertEqual(metrics['image_depth_valid_count'], 2)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(float(logits.grad[0, 1, 0, 0]), 0.)
        self.assertLess(float(logits.grad[0, 3, 1, 0]), 0.)
        self.assertEqual(float(logits.grad[:, :, :, 1:].abs().sum()), 0.)

    def test_empty_sparse_teacher_has_finite_zero_loss_and_gradients(self):
        loss_fn = DDNLoss(weight=3., alpha=.25, gamma=2.,
            disc_cfg=dict(mode='LID', depth_min=1., depth_max=51.2, num_bins=80),
            fg_weight=13., bg_weight=1., downsample_factor=1, sparse_valid_only=True)
        logits = torch.randn(1, 81, 2, 4, requires_grad=True)
        loss, metrics = loss_fn(logits, torch.zeros(1, 2, 4), torch.zeros(1, 0, 4))
        self.assertEqual(float(loss), 0.)
        self.assertEqual(metrics['image_depth_valid_count'], 0)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_deferred_depth_lift_matches_materialized_output_and_gradients(self):
        for use_checkpoint in (False, True):
            with self.subTest(checkpoint=use_checkpoint):
                torch.manual_seed(42)
                model = Projection.__new__(Projection)
                nn.Module.__init__(model)
                model.use_depth = True
                model.use_checkpoint = use_checkpoint
                model.depth_channel_chunk = 1
                model.sampler = Sampler()
                model.channel_reduce = nn.Sequential(nn.Conv3d(4, 3, 1), nn.Identity(), nn.Identity())
                features = [torch.randn(1, 2, 4, 5, requires_grad=True),
                            torch.randn(1, 2, 2, 3, requires_grad=True)]
                logits = torch.randn(1, 5, 4, 5, requires_grad=True)
                grid = torch.rand(1, 3, 2, 2, 3) * 2 - 1
                sampled = []
                for feature in features:
                    resized = F.interpolate(logits, feature.shape[-2:], mode='bilinear', align_corners=False)
                    volume = feature.unsqueeze(2) * resized.softmax(1)[:, :-1].unsqueeze(1)
                    sampled.append(model.sampler(volume, grid).permute(0, 1, 4, 3, 2))
                conv = model.channel_reduce[0]
                expected = F.conv3d(torch.cat(sampled, 1), conv.weight, conv.bias)
                actual = model.sample_and_project_concat(grid, *features, depth_logits=logits)
                torch.testing.assert_close(actual, expected)
                parameters = features + [logits, conv.weight, conv.bias]
                actual.square().mean().backward()
                a = [p.grad.detach().clone() for p in parameters]
                for parameter in parameters:
                    parameter.grad = None
                expected.square().mean().backward()
                b = [p.grad for p in parameters]
                for actual_grad, expected_grad in zip(a, b):
                    torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-5, atol=1e-6)

    def test_depth_disabled_projection_matches_conv3d_output_and_gradients(self):
        for use_checkpoint in (False, True):
            with self.subTest(checkpoint=use_checkpoint):
                torch.manual_seed(42)
                model = Projection.__new__(Projection)
                nn.Module.__init__(model)
                model.use_depth = False
                model.use_checkpoint = use_checkpoint
                model.sampler = Sampler()
                model.channel_reduce = nn.Sequential(nn.Conv3d(4, 3, 1).double(),
                                                     nn.Identity(), nn.Identity())
                features = [torch.randn(1, 2, 4, 5, dtype=torch.double, requires_grad=True),
                            torch.randn(1, 2, 2, 3, dtype=torch.double, requires_grad=True)]
                grid = (torch.rand(1, 3, 2, 2, 3, dtype=torch.double) * 3 - 1.5).requires_grad_()
                sampled = [model.sampler(feature.unsqueeze(2), grid).permute(0, 1, 4, 3, 2)
                           for feature in features]
                conv = model.channel_reduce[0]
                expected = F.conv3d(torch.cat(sampled, 1), conv.weight, conv.bias)
                actual = model.sample_and_project_concat(grid, *features)
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                parameters = features + [grid, conv.weight, conv.bias]
                actual.square().mean().backward()
                actual_gradients = [p.grad.detach().clone() for p in parameters]
                for parameter in parameters:
                    parameter.grad = None
                expected.square().mean().backward()
                for actual_grad, parameter in zip(actual_gradients, parameters):
                    self.assertTrue(torch.isfinite(actual_grad).all())
                    torch.testing.assert_close(actual_grad, parameter.grad, rtol=1e-12, atol=1e-12)

    def test_split_bev_collapse_matches_wide_convolution_and_gradients(self):
        for chunk in (1, 2, 8):
            with self.subTest(chunk=chunk):
                torch.manual_seed(42)
                model = Collapse.__new__(Collapse)
                nn.Module.__init__(model)
                model.block = nn.Module()
                model.block.conv = nn.Conv2d(5 * 3, 4, 1).double()
                model.block.bn = nn.Identity()
                model.block.relu = nn.ReLU()
                # Non-divisible chunk size and non-contiguous voxel layout.
                voxels = torch.randn(2, 5, 4, 6, 3, dtype=torch.double).permute(0, 1, 4, 2, 3)
                voxels = voxels.detach().requires_grad_()
                conv = model.block.conv
                expected = F.relu(F.conv2d(voxels.flatten(1, 2), conv.weight, conv.bias))
                actual = model.collapse_in_channel_chunks(voxels, channel_chunk_size=chunk)
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                parameters = (voxels, conv.weight, conv.bias)
                actual.square().mean().backward()
                actual_gradients = [p.grad.detach().clone() for p in parameters]
                for parameter in parameters:
                    parameter.grad = None
                expected.square().mean().backward()
                for actual_grad, parameter in zip(actual_gradients, parameters):
                    torch.testing.assert_close(actual_grad, parameter.grad, rtol=1e-12, atol=1e-12)

    def test_depth_ffn_exposes_attention_features_and_reads_lidar_only_during_training(self):
        class TinyDDN(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Conv2d(3, 4, 1)
                self.depth = nn.Conv2d(4, 81, 1)

            def forward(self, images):
                feature = F.avg_pool2d(self.features(images), 2)
                return dict(a=feature, b=F.avg_pool2d(feature, 2), logits=self.depth(feature))

        model = DepthFFN.__new__(DepthFFN)
        nn.Module.__init__(model)
        model.ddn = TinyDDN()
        model.use_depth = model.use_multi_scale_features = model.defer_frustum = True
        model.use_lidar_depth = model.use_pooling = model.use_foreground = False
        model.depth_target_source = 'diffusion_depth_map'
        model.feature_extract_layers = ['a', 'b']
        model.channel_reduce = nn.ModuleList([nn.Identity(), nn.Identity()])
        model.forward_ret_dict = {}
        batch = dict(images=torch.randn(1, 3, 8, 12), image_shape=torch.tensor([[8, 12]]),
                     gt_boxes2d=torch.zeros(1, 0, 4), diffusion_depth_map=torch.zeros(1, 8, 12))
        batch['diffusion_depth_map'][0, 3, 4] = 12.
        result = model(batch)
        self.assertEqual(len(result['features']), 2)
        self.assertIn('image_depth_logits', result)
        self.assertNotIn('frustum_features', result)
        self.assertEqual(int((model.forward_ret_dict['depth_maps'] > 0).sum()), 1)
        model.eval()
        with torch.no_grad():
            prediction = model(dict(images=batch['images'], image_shape=batch['image_shape']))
        torch.testing.assert_close(prediction['image_depth_logits'], result['image_depth_logits'])

    def test_projection_bias_does_not_promote_autocast_output_to_float32(self):
        model = Projection.__new__(Projection)
        nn.Module.__init__(model)
        model.use_depth = True
        model.sampler = Sampler()
        with torch.cpu.amp.autocast(dtype=torch.bfloat16):
            result = model.sample_depth_and_project_feature(
                torch.zeros(1, 2, 2, 2, 3), torch.randn(1, 2, 3, 4),
                torch.randn(1, 5, 3, 4), torch.randn(3, 2, 1, 1, 1), torch.randn(3))
        self.assertEqual(result.dtype, torch.bfloat16)


if __name__ == '__main__':
    unittest.main()
