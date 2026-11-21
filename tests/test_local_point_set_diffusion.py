"""Joint XYZ diffusion, measured-set teachers, production Reader and label isolation."""
import ast
from collections import defaultdict
import copy
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import torch
from easydict import EasyDict

from diffusion_online.point_set_diffusion import LocalImagePointSetDenoiser, group_candidates
from diffusion_online.point_set_teacher import local_lidar_point_sets, point_set_geometry_loss
from test_online_lidar_geometry import OnlineRadarDiffusion, load_module
from test_diffusion_image_attention import ATTENTION, batch_with_features
from test_diffusion_random_initialization import random_config
from test_optimizer_parameter_coverage import build_optimizer, config as optimizer_config
from pcdet.config import cfg_from_yaml_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/research'))
from check_diffusion_hgsfusion_backend import assert_backend_matches


def point_config(**overrides):
    cfg = random_config(X0_TARGET='lidar_local_xyz_set', RAY_CONSTRAINTS=False,
        WEAK_TEACHER='none', DEPTH_WEIGHT=0., EXPORT_QUALITY_TARGETS=True,
        LOCAL_POINT_SET=dict(SCALE_M=2., SET_WEIGHT=.1, SEED_RADIUS_M=1.5,
            PATCH_RADIUS_M=.6, MAX_SUPPORT=32, MIN_SUPPORT=4, VOXEL_SIZE_M=.1, CHUNK_SIZE=2))
    cfg.update(overrides)
    return cfg


def batch_with_cloud():
    batch = batch_with_features()
    u, v = torch.meshgrid(torch.linspace(-.5, .5, 9), torch.linspace(-.4, .4, 7), indexing='ij')
    radar = torch.stack((torch.full_like(u, 8.3), u, v), -1).reshape(-1, 3)
    transform = batch['trans_lidar_to_cam'][0]
    camera = (torch.cat((radar, torch.ones_like(radar[:, :1])), 1) @ transform.T)[:, :3]
    batch['diffusion_lidar_points'] = torch.cat((torch.zeros(len(camera), 1), camera), 1)
    batch.pop('diffusion_depth_map')
    return batch


def build(**overrides):
    return OnlineRadarDiffusion(point_config(**overrides), [0, -25.6, -3, 51.2, 25.6, 2])


class PointSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(1030)

    def test_group_attention_is_permutation_equivariant_and_source_local(self):
        model = LocalImagePointSetDenoiser([8], 16, 4).eval()
        source = torch.tensor([4, 0, 4, 4, 0])  # noncontiguous IDs and partial groups
        noisy, condition, offset = torch.randn(5, 3), torch.randn(5, 65), torch.randn(5, 3)
        time = torch.full((5,), .3)
        context = model.prepare_image_context([torch.randn(8, 12, 16)],
            torch.tensor([[30., 24.]]).repeat(5, 1), (48, 64), (48, 64), torch.ones(5))
        def predict(n=noisy, permutation=None):
            order = torch.arange(5) if permutation is None else permutation
            groups = group_candidates(source[order], 4)
            torch.testing.assert_close(groups.unpack(groups.pack(condition[order])), condition[order])
            return model(n[order], time[order], condition[order], context.select(order), groups, offset[order])
        expected = predict()
        permutation = torch.tensor([4, 2, 0, 1, 3])
        torch.testing.assert_close(predict(permutation=permutation), expected[permutation], atol=1e-6, rtol=1e-5)
        changed = noisy.clone()
        changed[0] += 2
        result = predict(changed)
        torch.testing.assert_close(result[source == 0], expected[source == 0], rtol=0, atol=0)
        self.assertGreater(float((result[2:4] - expected[2:4]).abs().sum()), 0)

    def test_teacher_assigns_distinct_xyz_targets_and_ignores_order_and_duplicates(self):
        source = torch.tensor([[8., 0., 0.]]).repeat(4, 1)
        prior = source + torch.tensor([[0., -.2, -.2], [0., .2, -.2], [0., -.2, .2], [0., .2, .2]])
        cloud = prior + torch.tensor([.3, 0., 0.])
        groups = group_candidates(torch.zeros(4, dtype=torch.long), 4)
        teacher = local_lidar_point_sets(cloud, prior, source, groups, 3., 2.)
        self.assertTrue(teacher['valid'].item())
        torch.testing.assert_close(teacher['target'][0], cloud)
        self.assertEqual(int(teacher['support_valid'].sum()), 4)
        repeated = local_lidar_point_sets(cloud.repeat(3, 1), prior, source, groups, 3., 2.)
        torch.testing.assert_close(repeated['target'], teacher['target'])
        permutation = torch.tensor([2, 0, 3, 1])
        changed = local_lidar_point_sets(cloud, prior[permutation], source, groups, 3., 2.)
        torch.testing.assert_close(changed['target'][0], teacher['target'][0, permutation])
        generated = cloud.clone().requires_grad_()
        precision, coverage, error = point_set_geometry_loss(generated, groups, teacher)
        self.assertAlmostEqual(float(precision + coverage), 0, places=6)
        collapsed = cloud[:1].repeat(4, 1).requires_grad_()
        _, coverage, _ = point_set_geometry_loss(collapsed, groups, teacher)
        self.assertGreater(float(coverage), 0.)
        coverage.backward()
        self.assertTrue(torch.isfinite(collapsed.grad).all())
        self.assertGreater(float(collapsed.grad.abs().sum()), 0.)

    def test_noise_and_set_losses_train_group_attention_camera_and_conditions(self):
        for noise_weight, set_weight in ((1., .1), (0., 1.)):
            with self.subTest(noise_weight=noise_weight):
                cfg = point_config(NOISE_WEIGHT=noise_weight)
                cfg.LOCAL_POINT_SET.SET_WEIGHT = set_weight
                model = OnlineRadarDiffusion(cfg, [0, -25.6, -3, 51.2, 25.6, 2]).train()
                batch = batch_with_cloud()
                model(batch)
                self.assertGreater(model.metrics['diffusion_lidar_matched'], 0)
                self.assertTrue(torch.isfinite(model.loss))
                model.loss.backward()
                for module in (model.base.condition, model.base.depth_head, model.denoiser.group_attention,
                               model.denoiser.query_projection, model.denoiser.key_projection,
                               model.denoiser.value_projection):
                    params = list(module.parameters())
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params))
                    self.assertGreater(sum(float(p.grad.abs().sum()) for p in params), 0.)
                for feature in batch['features']:
                    self.assertTrue(torch.isfinite(feature.grad).all())
                    self.assertGreater(float(feature.grad.abs().sum()), 0.)

    def test_reader_consumes_xyz_quality_and_detection_gradients_reach_generator(self):
        model = build().train()
        batch = model(batch_with_cloud())
        reader_class = load_module('set_reader_test',
            'pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py').SourceAwarePillarFeatureNet
        reader = reader_class([16], .16, [0, -25.6, -3, 51.2, 25.6, 2],
            shared_point_encoder=True, generated_pooling='weighted_max', include_foreground=True,
            quality_config=dict(ENABLED=True, TARGET_TYPE='gaussian', TARGET_SIGMA_M=.5))
        features, indices = reader.encode_pillars([batch['points'][:, 1:]], batch['diffusion_groups'])
        self.assertGreater(reader.metrics['reader_quality_direct_count'], 0)
        self.assertTrue(torch.isfinite(reader.quality_loss))
        (features.square().mean() + reader.quality_loss).backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.denoiser.parameters() if p.grad is not None), 0.)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in reader.reliability.parameters()))

    def test_shared_steps_reach_actual_train_and_eval_sampler_and_legacy_still_loads(self):
        cfg = point_config(IMAGE_DROPOUT=0.)
        cfg.pop('STEPS_TRAIN')
        cfg.pop('STEPS_EVAL')
        cfg.STEPS = 4
        model = OnlineRadarDiffusion(cfg, [0, -25.6, -3, 51.2, 25.6, 2])
        namespace = model._point_set_frame.__func__.__globals__
        sampler = mock.Mock(wraps=namespace['sample_point_set'])
        with mock.patch.dict(namespace, sample_point_set=sampler):
            for training in (True, False):
                model.train(training)
                model(batch_with_cloud())
        self.assertEqual([call.args[6] for call in sampler.call_args_list], [4, 4])
        legacy = build()
        self.assertEqual((legacy.steps_train, legacy.steps_eval), (4, 8))
        cfg.STEPS_EVAL = 8
        with self.assertRaisesRegex(ValueError, 'not both'):
            OnlineRadarDiffusion(cfg, [0, -25.6, -3, 51.2, 25.6, 2])

    def test_empty_lidar_has_zero_loss_not_negative_labels_and_still_ddp_safe(self):
        model = build().train()
        batch = batch_with_cloud()
        batch['diffusion_lidar_points'] = torch.empty(0, 4)
        result = model(batch)
        self.assertEqual(model.metrics['diffusion_lidar_matched'], 0)
        self.assertEqual(float(model.loss), 0.)
        self.assertFalse(result['diffusion_groups'][0]['quality_direct_weight'].any())
        model.loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and not p.grad.any()
                            for p in model.parameters() if p.requires_grad))

    def test_eval_never_reads_lidar_and_reprojects_xyz_after_augmentation(self):
        model = build().eval()
        restored = build().eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        batch = batch_with_cloud()
        theta = torch.tensor(.2)
        augmentation = torch.tensor([[theta.cos(), theta.sin(), 0., 0.],
            [theta.sin(), -theta.cos(), 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
        augmentation[:3, :3] *= 1.02
        batch['lidar_aug_matrix'] = augmentation[None]
        batch['points'][:, 1:4] = batch['points'][:, 1:4] @ augmentation[:3, :3].T
        batch['flip_x'] = torch.tensor([True])
        batch.pop('diffusion_lidar_points')
        with torch.no_grad():
            first = model(copy.deepcopy(batch))
            batch['diffusion_lidar_points'] = object()
            batch['diffusion_depth_map'] = object()
            second = restored(batch)
        torch.testing.assert_close(first['points'], second['points'], rtol=0, atol=0)
        meta = first['diffusion_groups'][0]
        self.assertTrue(all(not key.startswith('quality_') for key in meta))
        generated = (torch.cat((meta['generated_xyz'], torch.ones(len(meta['generated_xyz']), 1)), 1)
                     @ torch.linalg.inv(augmentation).T)[:, :3]
        uv, _ = model.project(generated, batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0])
        uv[:, 0] = 63 - uv[:, 0]
        torch.testing.assert_close(uv, meta['image_uv'], atol=1e-4, rtol=1e-5)
        self.assertTrue((meta['xyz_residual'].norm(dim=1) <= 3.00001).all())
        self.assertTrue(torch.isfinite(first['points']).all())
        virtual = first['points'][3:]
        self.assertTrue((virtual[:, -2] == 0).all() and (virtual[:, -1] == 1).all())
        self.assertTrue((virtual[:, 4] == 0).all())

    def test_zero_mask_keeps_candidates_and_optimizer_covers_mha_parent_parameters(self):
        model = build().train()
        batch = batch_with_cloud()
        batch['diffusion_mask_score_map'].zero_()
        batch['diffusion_mask_class_map'].zero_()
        result = model(batch)
        self.assertGreater(model.metrics['diffusion_generated'], 0)
        self.assertFalse(result['diffusion_groups'][0]['mask_score'].any())
        optimizer = build_optimizer(model, optimizer_config())
        params = [p for group in optimizer.param_groups for p in group['params']]
        self.assertEqual(len(params), len({id(p) for p in params}))
        self.assertEqual({id(p) for p in params}, {id(p) for p in model.parameters() if p.requires_grad})
        before = model.denoiser.group_attention.in_proj_weight.detach().clone()
        model.loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.denoiser.group_attention.in_proj_weight))

    def test_xyz_moves_off_ray_and_semantics_follow_final_pixel(self):
        model = build().eval()
        batch = batch_with_cloud()
        x = torch.arange(64).expand(48, 64)
        batch['diffusion_mask_class_map'][0] = x % 8 + 1
        batch['diffusion_mask_score_map'][0] = x.float() / 63 * 255
        # load_module deliberately avoids registering CUDA-heavy package imports.
        namespace = OnlineRadarDiffusion._point_set_frame.__globals__
        def fixed_xyz(denoiser, alpha, condition, *args):
            return condition.new_tensor([0., -.8, .2]).expand(len(condition), -1)
        with mock.patch.dict(namespace, sample_point_set=fixed_xyz), torch.no_grad():
            result = model(batch)
        meta = result['diffusion_groups'][0]
        uv = meta['image_uv'].round().long()
        uv[:, 0].clamp_(0, 63)
        uv[:, 1].clamp_(0, 47)
        virtual = result['points'][3:]
        expected_class = batch['diffusion_mask_class_map'][0, uv[:, 1], uv[:, 0]]
        self.assertTrue(torch.equal(virtual[:, 8:16].argmax(1) + 1, expected_class))
        torch.testing.assert_close(meta['mask_score'],
            batch['diffusion_mask_score_map'][0, uv[:, 1], uv[:, 0]] / 255)
        prior = meta['generated_xyz'] - meta['xyz_residual']
        _, prior_depth = model.project(prior, batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0])
        # A ray-constrained move cannot have a tangential component this large.
        prior_ray = prior / prior_depth[:, None]
        cross = torch.cross(prior_ray, meta['xyz_residual'], dim=1)
        self.assertGreater(float(cross.norm(dim=1).min()), .5)

    def test_config_preserves_backend_and_rejects_ray_teacher_mixture(self):
        cfg = cfg_from_yaml_file(str(ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_local_point_set_diffusion.yaml'), EasyDict())
        contract = assert_backend_matches(cfg)
        self.assertTrue(contract['original_backend_except_reader_config_equal'])
        self.assertFalse(contract['diffusion_frontend_preserved'])
        with mock.patch.object(torch, 'load', side_effect=AssertionError('pilot must not be loaded')):
            model = OnlineRadarDiffusion(cfg.MODEL.FusionVFE.OnlineDiffusion, cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
        self.assertTrue(model.use_point_set)
        for override in (dict(RAY_CONSTRAINTS=True), dict(WEAK_TEACHER='reachable6'),
                         dict(SAMPLES_PER_ANCHOR=7), dict(IMAGE_CROSS_ATTENTION=dict(ENABLED=False))):
            with self.subTest(override=override), self.assertRaises(ValueError):
                build(**override)

    def test_raw_xyz_collation_preserves_measurements_and_batch_ids(self):
        path = ROOT / 'pcdet/datasets/dataset.py'
        tree = ast.parse(path.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'DatasetTemplate')
        method = copy.deepcopy(next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'collate_batch'))
        method.decorator_list = []
        namespace = dict(np=np, defaultdict=defaultdict)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
        cloud = batch_with_cloud()['diffusion_lidar_points'][:, 1:].numpy()
        result = namespace['collate_batch']([
            dict(points=np.zeros((1, 17), np.float32), diffusion_lidar_points=cloud),
            dict(points=np.zeros((2, 17), np.float32), diffusion_lidar_points=cloud[:3])])
        np.testing.assert_array_equal(result['diffusion_lidar_points'][:len(cloud), 1:], cloud)
        np.testing.assert_array_equal(result['diffusion_lidar_points'][-3:, 0], np.ones(3))


if __name__ == '__main__':
    unittest.main()
