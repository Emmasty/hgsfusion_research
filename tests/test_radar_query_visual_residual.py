"""CPU checks for the real point adapter, Reader, optimizer and freeze policy."""
import copy
import ast
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn
from easydict import EasyDict
from test_online_lidar_geometry import load_module, synthetic_batch
from test_optimizer_parameter_coverage import build_optimizer, config as optim_config
from test_amp_scaler_lifecycle import train_utils, TrackingScaler
from pcdet.config import cfg_from_yaml_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools/research'))
from train_utils.radar_query_finetune import configure_finetune, enforce_finetune_state
from check_diffusion_hgsfusion_backend import assert_backend_matches

Adapter = load_module('rqvr_test', 'pcdet/models/backbones_3d/vfe/pillarnet_modules/radar_query_visual_residual.py').RadarQueryVisualResidual
Reader = load_module('rqvr_reader_test', 'pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py').SourceAwarePillarFeatureNet


def config(**overrides):
    cfg = dict(IMAGE_CHANNELS=[8, 8], HIDDEN_DIM=16, NUM_HEADS=4, VISUAL_DROPOUT=0., CHUNK_SIZE=2)
    cfg.update(overrides)
    return cfg


def data():
    batch = synthetic_batch()
    batch['features'] = [torch.randn(1, 8, 12, 16, requires_grad=True),
                         torch.randn(1, 8, 6, 8, requires_grad=True)]
    return batch


def reader(adapter=None):
    return Reader([32], .16, [0, -25.6, -3, 51.2, 25.6, 2],
                  shared_point_encoder=True, generated_pooling='weighted_max',
                  include_foreground=True, visual_residual=adapter)


class RadarQueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(73)

    def test_zero_initialization_preserves_reader_geometry_features_and_rng(self):
        old = reader().eval()
        state = torch.random.get_rng_state()
        adapter = Adapter(32, config())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        current = reader(adapter).eval()
        result = current.load_state_dict(old.state_dict(), strict=False)
        self.assertTrue(all(k.startswith('radar_query_visual_residual.') for k in result.missing_keys))
        self.assertFalse(result.unexpected_keys)
        batch = data()
        points = [batch['points'][:, 1:]]
        original = batch['points'].clone()
        a = old.encode_pillars(points, [None])
        state = torch.random.get_rng_state()
        b = current.encode_pillars(points, [None], batch)
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        torch.testing.assert_close(batch['points'], original, rtol=0, atol=0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(current.metrics['rqvr_raw_points'], 3)
        self.assertEqual(current.metrics['rqvr_residual_ratio'], 0.)
        self.assertEqual(current.metrics['rqvr_valid_fraction'], 1.)

    def test_two_updates_train_queries_neighbors_camera_and_all_parameters_are_optimized(self):
        adapter = Adapter(32, config())
        optimizer = build_optimizer(adapter, optim_config())
        ids = [id(p) for group in optimizer.param_groups for p in group['params']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in adapter.parameters() if p.requires_grad})
        batch = data()
        points = batch['points'][:, 1:]
        encoded = torch.ones(len(points), 32)
        for _ in range(2):
            optimizer.zero_grad()
            output = adapter(encoded, points, batch, 0)
            (output - 1.2).square().mean().backward()
            optimizer.step()
        for module in [adapter.query, adapter.key, adapter.value, adapter.edge_encoder,
                       adapter.local_projection, adapter.image_projection]:
            total = sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)
            self.assertGreater(total, 0.)
        self.assertTrue(all(f.grad is not None and torch.isfinite(f.grad).all() and f.grad.abs().sum() > 0
                            for f in batch['features']))
        self.assertIsNotNone(adapter.level_embedding.grad)
        self.assertIsNotNone(adapter.gain_logit.grad)

    def test_local_neighbors_preserve_forward_and_coordinate_gradients_across_chunks(self):
        for count in (1, 414):
            with self.subTest(points=count):
                adapter = Adapter(32, config(CHUNK_SIZE=256))
                xyz = (torch.randn(count, 3) * .1).requires_grad_()
                attributes = torch.randn(count, 4, requires_grad=True)
                with torch.no_grad():
                    expected = adapter._local_context(xyz, attributes)
                local, support = adapter._local_context(xyz, attributes)
                for actual, reference in zip((local, support), expected):
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                (local.square().mean() + support.square().mean()).backward()
                for value in (xyz, attributes):
                    self.assertIsNotNone(value.grad)
                    self.assertTrue(torch.isfinite(value.grad).all())
                    if count > 1:
                        self.assertGreater(float(value.grad.abs().sum()), 0.)

    def test_reader_with_queries_backpropagates_through_trainable_diffusion_points(self):
        from test_local_point_set_diffusion import build, batch_with_cloud
        generator = build(IMAGE_DROPOUT=0.).train()
        batch = generator(batch_with_cloud())
        points = batch['points'][:, 1:]
        self.assertTrue(points.requires_grad)
        self.assertTrue(points[points[:, -2] > .5].requires_grad)
        adapter = Adapter(32, config())
        nn.init.normal_(adapter.output.weight, std=.2)
        module = reader(adapter).train()
        features, _ = module.encode_pillars([points], batch['diffusion_groups'], batch)
        features.square().mean().backward()
        gradients = [p.grad for p in generator.denoiser.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients), 0.)
        self.assertTrue(torch.isfinite(adapter.output.weight.grad).all())
        self.assertGreater(float(adapter.output.weight.grad.abs().sum()), 0.)

    def test_invalid_projections_isolated_points_and_empty_queries_are_finite_identity(self):
        adapter = Adapter(32, config()).eval()
        nn.init.normal_(adapter.output.weight, std=.3)
        batch = data()
        points = batch['points'][:1, 1:].clone()
        points[:, 0] = -8  # behind camera
        encoded = torch.ones(1, 32)
        out = adapter(encoded, points, batch, 0)
        torch.testing.assert_close(out, encoded, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(float(adapter.metrics['valid_points']), 0.)
        empty = adapter(encoded[:0], points[:0], {}, 0)
        self.assertEqual(empty.shape, (0, 32))

    def test_visual_dropout_is_local_rng_and_checkpoint_reproducible(self):
        adapter = Adapter(32, config(VISUAL_DROPOUT=.5)).train()
        nn.init.normal_(adapter.output.weight, std=.2)
        batch = data()
        encoded = torch.ones(3, 32)
        state = torch.random.get_rng_state()
        adapter(encoded, batch['points'][:, 1:], batch, 0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        restored = Adapter(32, config(VISUAL_DROPOUT=.5)).train()
        restored.load_state_dict(copy.deepcopy(adapter.state_dict()), strict=True)
        a = adapter(encoded, batch['points'][:, 1:], batch, 0)
        b = restored(encoded, batch['points'][:, 1:], batch, 0)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        adapter.dropout = 1.
        torch.testing.assert_close(adapter(encoded, batch['points'][:, 1:], batch, 0), encoded, rtol=0, atol=0)

    def test_projection_undoes_world_transform_and_matches_flipped_image(self):
        adapter = Adapter(32, config(WINDOW_SIZE=1)).eval()
        nn.init.normal_(adapter.output.weight, std=.2)
        batch = data()
        points = batch['points'][:, 1:]
        encoded = torch.ones(3, 32)
        expected = adapter(encoded, points, batch, 0)
        transformed = dict(batch)
        angle = torch.tensor(.2)
        aug = torch.tensor([[angle.cos(), -angle.sin(), 0., .1],
                            [angle.sin(), angle.cos(), 0., -.2], [0., 0., 1., .3], [0., 0., 0., 1.]])
        altered = points.clone()
        altered[:, :3] = (torch.cat((points[:, :3], torch.ones(3, 1)), 1) @ aug.T)[:, :3]
        transformed['lidar_aug_matrix'] = aug[None]
        torch.testing.assert_close(adapter(encoded, altered, transformed, 0), expected, atol=2e-6, rtol=2e-6)
        flipped = dict(batch, features=[f.flip(-1) for f in batch['features']], flip_x=torch.tensor([True]))
        torch.testing.assert_close(adapter(encoded, points, flipped, 0), expected, atol=2e-6, rtol=2e-6)

    def test_generated_points_are_not_queries_and_teacher_metadata_is_unchanged(self):
        from test_local_point_set_diffusion import build, batch_with_cloud
        batch = batch_with_cloud()
        generator = build().eval()
        generator(batch)
        points = batch['points'][:, 1:]
        before = [{key: value.detach().clone() if torch.is_tensor(value) else value
                   for key, value in group.items()} for group in batch['diffusion_groups']]
        module = reader(Adapter(32, config())).eval()
        nn.init.normal_(module.radar_query_visual_residual.output.weight, std=.2)
        features, indices = module.encode_pillars([points], batch['diffusion_groups'], batch)
        self.assertEqual(module.metrics['rqvr_raw_points'], float((points[:, -2] > .5).sum()))
        self.assertGreater(module.metrics['pillar_generated_points'], 0)
        self.assertTrue(torch.isfinite(features).all())
        for key, value in before[0].items():
            if torch.is_tensor(value):
                torch.testing.assert_close(batch['diffusion_groups'][0][key], value, rtol=0, atol=0)
        generated = points[(points[:, -2] <= .5) & (points[:, -1] > .5)]
        with self.assertRaisesRegex(ValueError, 'original measured'):
            module.radar_query_visual_residual(torch.ones(len(generated), 32), generated, batch, 0)

    def test_freeze_policy_keeps_loss_branches_training_and_frozen_bn_fixed(self):
        model = nn.Module()
        model.fusion_vfe = nn.Module()
        model.fusion_vfe.RadarVFE = nn.Module()
        model.fusion_vfe.RadarVFE.reader = reader(Adapter(32, config()))
        model.fusion_vfe.image = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2), nn.Dropout(.5))
        model.dense_head = nn.Linear(32, 1)
        configure_finetune(model, 'adapter')
        self.assertTrue(all(('radar_query_visual_residual' in name) == p.requires_grad
                            for name, p in model.named_parameters()))
        model.train()
        enforce_finetune_state(model)
        self.assertTrue(model.training and model.fusion_vfe.training)
        self.assertFalse(model.fusion_vfe.image[1].training)
        self.assertFalse(model.fusion_vfe.image[2].training)
        self.assertTrue(model.fusion_vfe.RadarVFE.reader.radar_query_visual_residual.training)
        configure_finetune(model, 'reader_head')
        self.assertTrue(model.dense_head.weight.requires_grad)
        self.assertTrue(model.fusion_vfe.RadarVFE.reader.shared_encoder[0].weight.requires_grad)
        self.assertFalse(model.fusion_vfe.image[0].weight.requires_grad)

    def test_finetune_training_loop_preserves_loaded_gate_blend(self):
        model = nn.Linear(1, 1)
        gate = SimpleNamespace(set_training_progress=mock.Mock(), blend=torch.tensor(1.))
        model.fusion_vfe = SimpleNamespace(radar_occupancy=SimpleNamespace(rsc_gate_enabled=True, rsc_gate=gate))
        model._keep_rsc_gate_state = True
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        with tempfile.TemporaryDirectory() as directory:
            train_utils.train_model(model, optimizer, [{'batch_size': 1}],
                lambda model, batch: (model(torch.ones(1, 1)).square().mean(), {}, {}), mock.Mock(),
                EasyDict(GRAD_NORM_CLIP=10), start_epoch=0, total_epochs=1, start_iter=0,
                rank=0, tb_log=None, ckpt_save_dir=Path(directory), logger=mock.Mock(),
                ckpt_save_time_interval=1e9, scaler=TrackingScaler(enabled=False), cfg=EasyDict())
        gate.set_training_progress.assert_not_called()
        self.assertEqual(float(gate.blend), 1.)

    def test_config_contract_allows_only_the_adapter_change(self):
        path = ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_radar_query_gate.yaml'
        cfg = cfg_from_yaml_file(str(path), EasyDict())
        result = assert_backend_matches(cfg)
        self.assertTrue(result['radar_query_base_config_equal'])
        cfg.OPTIMIZATION.LR *= 2
        with self.assertRaisesRegex(AssertionError, 'more than'):
            assert_backend_matches(cfg)

    def test_actual_detector_loss_keeps_empty_radar_rank_differentiable(self):
        tree = ast.parse((ROOT / 'pcdet/models/detectors/caddn.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CaDDN')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_training_loss')
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<actual detector loss>', 'exec'), namespace)
        adapter = Adapter(32, config())
        fake = SimpleNamespace(use_lidar_depth=False, use_depth=False, use_occupancy_loss=False,
            fusion=True, dense_head=SimpleNamespace(get_loss=lambda: (torch.tensor(1.), {})),
            fusion_vfe=SimpleNamespace(online_diffusion=None,
                RadarVFE=SimpleNamespace(reader=SimpleNamespace(radar_query_visual_residual=adapter))))
        loss, _, _ = namespace['get_training_loss'](fake)
        self.assertEqual(float(loss), 1.)
        loss.backward()
        self.assertTrue(all(p.grad is not None and not p.grad.any() for p in adapter.parameters()))

    def test_actual_pillarnet_builder_installs_optional_module(self):
        tree = ast.parse((ROOT / 'pcdet/models/backbones_3d/vfe/pillarnet.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PillarNet')
        namespace = dict(nn=nn, torch=torch, SourceAwarePillarFeatureNet=Reader,
                         RadarQueryVisualResidual=Adapter)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), '<actual PillarNet builder>', 'exec'), namespace)
        pillar_cls = namespace['PillarNet']
        cfg = cfg_from_yaml_file(str(ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_radar_query_gate.yaml'), EasyDict())
        model = pillar_cls.__new__(pillar_cls)
        nn.Module.__init__(model)
        model.virtual, model.real_points_only = True, False
        model.build_reader(cfg.MODEL.FusionVFE.RadarBackbone)
        self.assertIsInstance(model.reader.radar_query_visual_residual, Adapter)
        self.assertEqual(model.reader.radar_query_visual_residual.channels, 32)


if __name__ == '__main__':
    unittest.main()
