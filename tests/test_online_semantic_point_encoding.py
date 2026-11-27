"""CPU integration checks for OSPE projection, temporal routing and losses."""
import ast
import copy
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn
from easydict import EasyDict
from pcdet.config import cfg_from_list, cfg_from_yaml_file
from test_online_lidar_geometry import load_module, synthetic_batch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/research'))
from check_diffusion_hgsfusion_backend import assert_backend_matches

OSPE = load_module('ospe_test', 'pcdet/models/backbones_3d/vfe/pillarnet_modules/online_semantic_point_encoding.py').OnlineSemanticPointEncoding
Reader = load_module('ospe_reader_test', 'pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py').SourceAwarePillarFeatureNet


def config(**kwargs):
    result = dict(IMAGE_CHANNELS=[8, 8], HIDDEN_CHANNELS=32)
    result.update(kwargs)
    return result


def reader(ospe=None):
    return Reader([32], .16, [0, -25.6, -3, 51.2, 25.6, 2], shared_point_encoder=True,
                  generated_pooling='weighted_max', include_foreground=True, semantic_conditioning=ospe)


def data():
    batch = synthetic_batch()
    batch['features'] = [torch.randn(1, 8, 12, 16, requires_grad=True),
                         torch.randn(1, 8, 6, 8, requires_grad=True)]
    batch['gt_boxes'] = torch.tensor([[[8., 0., 0., 4., 2., 2., 0., 1.]]])
    return batch


def inputs(points):
    return reader()._frame_features(points, None)[2]


class OSPETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(211)

    def test_parameter_budget_rng_and_identical_a_b_initialization(self):
        state = torch.random.get_rng_state()
        direct = OSPE({})
        learned = OSPE(dict(EMBEDDING_MODE='learned'))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in direct.parameters()), 8676)
        self.assertEqual(sum(p.numel() for p in learned.parameters()), 8708)
        for a, b in zip(direct.classifier.parameters(), learned.classifier.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        batch = data()
        points = batch['points'][:, 1:]
        a, b = OSPE(config()).eval(), OSPE(config(EMBEDDING_MODE='learned')).eval()
        initial = inputs(points)
        torch.testing.assert_close(a(initial, points, batch, 0)[0], b(initial, points, batch, 0)[0], rtol=0, atol=0)

    def test_current_only_injection_preserves_history_flags_and_physical_slots(self):
        batch = data()
        points = batch['points'][:, 1:]
        initial = inputs(points)
        original = points.clone()
        module = OSPE(config()).eval()
        with torch.no_grad():
            module.classifier[-1].weight.zero_()
            module.classifier[-1].bias.copy_(torch.tensor([-10., 10., -10., -10.]))
        output, _, metrics = module(initial, points, batch, 0)
        self.assertEqual(int(metrics['current_points']), 2)
        torch.testing.assert_close(output[1], initial[1], rtol=0, atol=0)
        torch.testing.assert_close(output[:, :19], initial[:, :19], rtol=0, atol=0)
        torch.testing.assert_close(output[:, 28:], initial[:, 28:], rtol=0, atol=0)
        self.assertTrue((output[[0, 2], 27] == 1).all())
        self.assertTrue((output[[0, 2], 20] > .99).all())
        torch.testing.assert_close(points, original, rtol=0, atol=0)

    def test_all_sweeps_inject_history_but_only_label_current_points(self):
        for mode in ('direct', 'learned'):
            batch = data()
            points = batch['points'][:, 1:]
            initial = inputs(points)
            original = points.clone()
            module = OSPE(config(SWEEP_MODE='all', EMBEDDING_MODE=mode)).train()
            with mock.patch.object(module, '_labels', wraps=module._labels) as labels:
                output, loss, metrics = module(initial, points, batch, 0)
            torch.testing.assert_close(labels.call_args.args[0], points[[0, 2], :3])
            self.assertEqual(int(metrics['query_points']), 3)
            self.assertEqual(int(metrics['current_points']), 2)
            self.assertEqual(int(metrics['history_points']), 1)
            self.assertEqual(int(metrics['valid_points']), 3)
            self.assertEqual(int(metrics['history_valid_points']), 1)
            self.assertEqual(int(metrics['supervised_points']), 2)
            self.assertGreater(float(output[1, 19:27].abs().sum()), 0.)
            torch.testing.assert_close(output[:, :19], initial[:, :19], rtol=0, atol=0)
            torch.testing.assert_close(output[:, 28:], initial[:, 28:], rtol=0, atol=0)
            torch.testing.assert_close(points, original, rtol=0, atol=0)
            self.assertTrue(torch.isfinite(loss))

    def test_all_historical_points_have_no_gt_loss_but_keep_detection_gradients(self):
        batch = data()
        batch.pop('gt_boxes')
        points = batch['points'][:, 1:].clone()
        points[:, 6] = torch.tensor([-1., -3., -4.])
        module = OSPE(config(SWEEP_MODE='all', EMBEDDING_MODE='learned')).train()
        with mock.patch.object(module, '_labels', side_effect=AssertionError('History must not use GT')):
            output, loss, metrics = module(inputs(points), points, batch, 0)
        self.assertEqual(float(loss), 0.)
        self.assertEqual(int(metrics['supervised_points']), 0)
        self.assertEqual(int(metrics['history_valid_points']), 3)
        (loss + (output[:, 19:27] * torch.arange(8.)).sum()).backward()
        self.assertGreater(float(module.semantic_mapping.grad.abs().sum()), 0.)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))

    def test_all_sweep_reader_ratios_alignment_and_invalid_history(self):
        batch = data()
        points = batch['points'][:, 1:].clone()
        invalid = points[1:2].clone()
        invalid[:, 0] = 80
        points = torch.cat((invalid, points[[2, 1, 0]]))
        module = reader(OSPE(config(SWEEP_MODE='all'))).eval()
        before = points.clone()
        features, _ = module.encode_pillars([points], [None], batch)
        self.assertEqual(module.metrics['ospe_query_points'], 3)
        self.assertEqual(module.metrics['ospe_current_points'], 2)
        self.assertEqual(module.metrics['ospe_history_valid_points'], 1)
        self.assertEqual(module.metrics['pillar_real_points'], 3)
        self.assertEqual(module.metrics['ospe_valid_fraction'], 1.)
        self.assertEqual(module.metrics['ospe_history_valid_fraction'], 1.)
        self.assertTrue(torch.isfinite(features).all())
        torch.testing.assert_close(points, before, rtol=0, atol=0)

    def test_scope_validation_and_manifest_contract(self):
        with self.assertRaisesRegex(ValueError, 'Invalid OSPE'):
            OSPE(config(SWEEP_MODE='unknown'))
        cfg = cfg_from_yaml_file(str(ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_ospe.yaml'), EasyDict())
        cfg.MODEL.FusionVFE.RadarBackbone.READER.OSPE.SWEEP_MODE = 'all'
        result = assert_backend_matches(cfg)
        self.assertFalse(result['ospe_current_sweep_only'])
        self.assertTrue(result['ospe_supervise_current_sweep_only'])
        self.assertTrue(result['ospe_preserve_raw_count'])
        cfg.MODEL.FusionVFE.RadarBackbone.READER.OSPE.SWEEP_MODE = 'unknown'
        with self.assertRaisesRegex(AssertionError, 'SWEEP_MODE'):
            assert_backend_matches(cfg)

    def test_script_scope_override_matches_actual_training_and_preflight_configs(self):
        source = (ROOT / 'tools/research/run_s1_quality_full.sh').read_text()
        preflight = source.split("<<'PY'\n", 1)[1].split('\nPY', 1)[0]
        prefix = preflight.split('assert cfg.DATA_CONFIG.PILOT_TRAIN_FRAMES', 1)[0]
        for mode in ('direct', 'learned'):
            for sweeps in ('current', 'all'):
                env = dict(os.environ, TRAIN_DRY_RUN='1', TRAIN_OSPE_MODE=mode,
                           TRAIN_OSPE_SWEEPS=sweeps, TRAIN_RESUME_CKPT='')
                env.pop('TRAIN_GPUS', None)
                env.pop('TRAIN_CFG', None)
                run = subprocess.run(['bash', 'tools/research/run_ospe_full.sh'], cwd=ROOT,
                                     env=env, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                arguments = shlex.split(run.stdout.splitlines()[0])
                key = 'MODEL.FusionVFE.RadarBackbone.READER.OSPE.SWEEP_MODE'
                self.assertEqual(arguments[-3:], ['--set', key, sweeps])
                filename = arguments[arguments.index('--cfg_file') + 1]
                loaded = cfg_from_yaml_file(str(ROOT / filename), EasyDict())
                cfg_from_list(arguments[arguments.index('--set') + 1:], loaded)
                self.assertEqual(loaded.MODEL.FusionVFE.RadarBackbone.READER.OSPE.SWEEP_MODE, sweeps)
                namespace = {}
                with mock.patch.dict(os.environ, {'TRAIN_OSPE_SWEEPS': sweeps}), \
                        mock.patch.object(sys, 'argv', ['-', str(ROOT / filename), 'unused', '0,1']), \
                        mock.patch('pcdet.config.cfg', EasyDict()):
                    exec(compile(prefix, '<actual launch preflight>', 'exec'), namespace)
                self.assertEqual(namespace['cfg'].MODEL.FusionVFE.RadarBackbone.READER.OSPE.SWEEP_MODE, sweeps)
                self.assertEqual(namespace['config_overrides'], {key: sweeps})

    def test_script_scope_errors_and_resume_arguments_stay_before_set(self):
        env = dict(os.environ, TRAIN_DRY_RUN='1', TRAIN_OSPE_SWEEPS='unknown', TRAIN_RESUME_CKPT='')
        env.pop('TRAIN_GPUS', None)
        env.pop('TRAIN_CFG', None)
        run = subprocess.run(['bash', 'tools/research/run_ospe_full.sh'], cwd=ROOT,
                             env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)
        self.assertIn('TRAIN_OSPE_SWEEPS', run.stderr)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'checkpoint.pth'
            checkpoint.touch()
            env.update(TRAIN_OSPE_SWEEPS='all', TRAIN_RESUME_CKPT=str(checkpoint))
            run = subprocess.run(['bash', 'tools/research/run_ospe_full.sh'], cwd=ROOT,
                                 env=env, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            args = shlex.split(run.stdout.splitlines()[0])
            self.assertLess(args.index('--ckpt'), args.index('--set'))
            self.assertEqual(args[-1], 'all')

    def test_projection_padding_flip_and_inverse_world_augmentation(self):
        batch = data()
        batch['images'] = torch.zeros(1, 3, 48, 80)
        batch['features'] = [torch.linspace(0, 79, w).view(1, 1, 1, w).expand(1, 8, h, w).clone()
                             for h, w in ((12, 20), (6, 10))]
        module = OSPE(config()).eval()
        points = batch['points'][:, 1:]
        valid, expected = module._sample(points, batch, 0)
        transformed = dict(batch)
        angle = torch.tensor(.3)
        aug = torch.tensor([[angle.cos(), -angle.sin(), 0., .1],
                            [angle.sin(), angle.cos(), 0., -.2], [0., 0., 1., .3], [0., 0., 0., 1.]])
        changed = points.clone()
        changed[:, :3] = (torch.cat((points[:, :3], torch.ones(len(points), 1)), 1) @ aug.T)[:, :3]
        transformed['lidar_aug_matrix'] = aug[None]
        actual_valid, actual = module._sample(changed, transformed, 0)
        self.assertTrue(torch.equal(valid, actual_valid))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-6)
        flipped = dict(batch, features=[63 - f for f in batch['features']], flip_x=torch.tensor([True]))
        torch.testing.assert_close(module._sample(points, flipped, 0)[1], expected, atol=1e-5, rtol=1e-6)

    def test_oriented_labels_inner_surface_shell_overlap_and_background_range(self):
        module = OSPE(config())
        boxes = torch.tensor([[8., 0., 0., 4., 2., 2., torch.pi / 2, 1.]])
        xyz = torch.tensor([[8., 0., 0.], [8., 2., 0.], [8., 2.1, 0.],
                            [8., 3., 0.], [40., 0., 0.]])
        self.assertEqual(module._labels(xyz, boxes).tolist(), [1, 1, -1, 0, -1])
        overlap = torch.cat((boxes, boxes.clone()))
        overlap[1, 7] = 3
        self.assertEqual(module._labels(xyz[:1], overlap).item(), -1)
        overlap[1, 7] = 1
        self.assertEqual(module._labels(xyz[:1], overlap).item(), 1)
        self.assertEqual(module._labels(xyz[:1], torch.zeros(2, 8)).item(), 0)

    def test_semantic_loss_detaches_images_and_measured_geometry(self):
        batch = data()
        points = batch['points'][:, 1:].clone().requires_grad_()
        module = OSPE(config(EMBEDDING_MODE='learned')).train()
        _, loss, metrics = module(inputs(points), points, batch, 0)
        self.assertEqual(int(metrics['supervised_points']), 2)
        loss.backward()
        self.assertIsNone(points.grad)
        self.assertTrue(all(f.grad is None for f in batch['features']))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.classifier.parameters()), 0.)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))

    def test_logits_softmax_mapping_and_ce_stay_fp32_under_outer_autocast(self):
        for mode in ('direct', 'learned'):
            module = OSPE(config(EMBEDDING_MODE=mode)).train()
            with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
                logits, probability, embedding = module._predict(torch.randn(3, 10), torch.randn(3, 16))
            for tensor in (logits, probability, embedding):
                self.assertEqual(tensor.dtype, torch.float32)
            batch = data()
            points = batch['points'][:, 1:]
            original_ce = torch.nn.functional.cross_entropy
            seen = []

            def inspect_ce(value, target, **kwargs):
                seen.append((value.dtype, torch.is_autocast_cpu_enabled()))
                return original_ce(value, target, **kwargs)

            with mock.patch('torch.nn.functional.cross_entropy', side_effect=inspect_ce), \
                    torch.autocast(device_type='cpu', dtype=torch.bfloat16):
                _, loss, _ = module(inputs(points), points, batch, 0)
            self.assertEqual(seen, [(torch.float32, False)])
            self.assertEqual(loss.dtype, torch.float32)
            (loss * 8192).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))

    def test_detection_path_trains_classifier_and_mapping_and_optional_image_path(self):
        for detach in (True, False):
            batch = data()
            points = batch['points'][:, 1:]
            module = OSPE(config(EMBEDDING_MODE='learned', DETACH_IMAGE_FEATURES=detach)).eval()
            output = module(inputs(points), points, batch, 0)[0]
            (output[:, 19:27] * torch.arange(8.)).sum().backward()
            self.assertGreater(float(module.semantic_mapping.grad.abs().sum()), 0.)
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.classifier.parameters()), 0.)
            self.assertEqual(all(f.grad is None for f in batch['features']), detach)

    def test_empty_historical_invalid_and_all_ignore_have_ddp_parameter_connections(self):
        for kind in ('empty', 'historical', 'invalid', 'ignore'):
            batch = data()
            points = batch['points'][:, 1:].clone()
            if kind == 'empty':
                points = points[:0]
            elif kind == 'historical':
                points[:, 6] = -1
            elif kind == 'invalid':
                points[:, 0] = -8
            else:
                batch['gt_boxes'] = torch.tensor([[[8., 0., 0., 4., 2., 2., 0., 1.],
                                                   [8., 0., 0., 4., 2., 2., 0., 2.]]])
            module = OSPE(config(EMBEDDING_MODE='learned')).train()
            initial = inputs(points)
            # Reader removes out-of-range points; directly test invalid projection separately.
            if kind == 'invalid':
                initial = torch.zeros(len(points), 31)
            output, loss, _ = module(initial, points, batch, 0)
            self.assertEqual(float(loss), 0.)
            loss.backward()
            self.assertTrue(all(p.grad is not None and not p.grad.any() for p in module.parameters()))
            if kind != 'ignore':
                torch.testing.assert_close(output, initial, rtol=0, atol=0)

    def test_eval_never_uses_gt_and_background_differs_from_invalid_projection(self):
        batch = data()
        points = batch['points'][:, 1:]
        module = OSPE(config()).eval()
        with torch.no_grad():
            module.classifier[-1].weight.zero_()
            module.classifier[-1].bias.copy_(torch.tensor([10., -10., -10., -10.]))
        initial = inputs(points)
        a = module(initial, points, batch, 0)[0]
        batch.pop('gt_boxes')
        b = module(initial, points, batch, 0)[0]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertTrue((b[[0, 2], 19] > .99).all())
        self.assertTrue((b[:, 27] == 0).all())

    def test_reader_alignment_count_and_unchanged_generated_inputs_with_geometry_gradients(self):
        from test_local_point_set_diffusion import build, batch_with_cloud
        generator = build(IMAGE_DROPOUT=0.).train()
        batch = generator(batch_with_cloud())
        batch['gt_boxes'] = torch.tensor([[[8., 0., 0., 4., 2., 2., 0., 1.]]])
        points = batch['points'][:, 1:]
        old_points = batch['points'].detach().clone()
        metadata = [{k: v.detach().clone() if torch.is_tensor(v) else v for k, v in group.items()}
                    for group in batch['diffusion_groups']]
        module = reader(OSPE(config(IMAGE_CHANNELS=[f.shape[1] for f in batch['features']]))).train()
        frame = module._frame_features(points, batch['diffusion_groups'][0])
        expected_generated = module._shared_generated_input(frame[3]).detach()
        captured = []
        handle = module.shared_encoder.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
        features, indices = module.encode_pillars([points], batch['diffusion_groups'], batch)
        handle.remove()
        torch.testing.assert_close(captured[0][len(frame[2]):], expected_generated, rtol=0, atol=0)
        self.assertEqual(module.metrics['pillar_real_points'], int((points[:, -2] > .5).sum()))
        self.assertEqual(module.metrics['ospe_current_points'], int(((points[:, -2] > .5) & (points[:, 6] == 0)).sum()))
        self.assertEqual(features.shape[1], 32)
        torch.testing.assert_close(batch['points'].detach(), old_points, rtol=0, atol=0)
        for k, v in metadata[0].items():
            if torch.is_tensor(v):
                torch.testing.assert_close(batch['diffusion_groups'][0][k].detach(), v, rtol=0, atol=0)
        (features.square().mean() + module.get_semantic_loss()).backward()
        grad = sum(float(p.grad.abs().sum()) for p in generator.denoiser.parameters() if p.grad is not None)
        self.assertGreater(grad, 0.)
        self.assertTrue(torch.isfinite(features).all())

    def test_no_current_points_is_exact_baseline_reader_and_multiframe_filter_alignment(self):
        batch = data()
        points = batch['points'][:, 1:].clone()
        points[:, 6] = -1
        base = reader().eval()
        module = reader(OSPE(config())).eval()
        module.load_state_dict(base.state_dict(), strict=False)
        expected = base.encode_pillars([points], [None])
        actual = module.encode_pillars([points], [None], batch)
        for a, b in zip(expected, actual):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        # Different frames and an out-of-range point exercise per-frame row alignment.
        p0 = batch['points'][:, 1:].clone()
        p0 = torch.cat((p0, p0[:1].clone()))
        p0[-1, 0] = 80
        p0 = p0[torch.tensor([3, 2, 0, 1])]
        merged = dict(batch, batch_size=2)
        for key in ('images', 'image_shape', 'lidar_aug_matrix', 'trans_lidar_to_cam', 'trans_cam_to_img'):
            merged[key] = batch[key].repeat(2, *([1] * (batch[key].ndim - 1)))
        merged['features'] = [f.repeat(2, 1, 1, 1) for f in batch['features']]
        result, _ = module.encode_pillars([p0, points], [None, None], merged)
        self.assertEqual(module.metrics['ospe_current_points'], 2)
        self.assertEqual(module.metrics['pillar_real_points'], 6)
        self.assertTrue(torch.isfinite(result).all())

    def test_actual_detector_adds_semantic_loss_without_losing_existing_terms(self):
        tree = ast.parse((ROOT / 'pcdet/models/detectors/caddn.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CaDDN')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_training_loss')
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<actual loss>', 'exec'), namespace)
        module = reader(OSPE(config())).train()
        module.ospe_loss = module.ospe.zero_loss() + .7
        module.quality_enabled = True
        module.quality_loss = torch.tensor(.3)
        fake = SimpleNamespace(use_lidar_depth=False, use_depth=False, use_occupancy_loss=True,
            fusion=True, dense_head=SimpleNamespace(get_loss=lambda: (torch.tensor(1.), {})),
            fusion_vfe=SimpleNamespace(online_diffusion=object(), get_occ_loss=lambda: torch.tensor(.2),
                radar_occupancy=SimpleNamespace(metrics={}),
                get_diffusion_loss=lambda: (torch.tensor(.4), {}), RadarVFE=SimpleNamespace(reader=module)))
        loss, metrics, _ = namespace['get_training_loss'](fake)
        self.assertAlmostEqual(float(loss), 2.6, places=5)
        self.assertAlmostEqual(metrics['loss_ospe'], .7, places=5)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in module.ospe.parameters()))

    def test_actual_builder_config_contract_and_dry_run(self):
        from test_radar_query_visual_residual import Adapter
        tree = ast.parse((ROOT / 'pcdet/models/backbones_3d/vfe/pillarnet.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PillarNet')
        namespace = dict(nn=nn, torch=torch, SourceAwarePillarFeatureNet=Reader,
                         RadarQueryVisualResidual=Adapter, OnlineSemanticPointEncoding=OSPE)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), '<actual builder>', 'exec'), namespace)
        for mode, filename in (('direct', 'hgsfusion_vod_ospe.yaml'), ('learned', 'hgsfusion_vod_ospe_learned.yaml')):
            cfg = cfg_from_yaml_file(str(ROOT / 'tools/cfgs/hgsfusion' / filename), EasyDict())
            contract = assert_backend_matches(cfg)
            self.assertTrue(contract['ospe_base_except_declared_changes_equal'])
            self.assertTrue(contract['ospe_separate_point_encoders'])
            base = cfg_from_yaml_file(str(ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml'), EasyDict())
            self.assertFalse(contract['ospe_base_config_equal'])
            self.assertEqual(cfg.MODEL.FusionVFE.OnlineDiffusion.STEPS, 4)
            pillar = namespace['PillarNet'].__new__(namespace['PillarNet'])
            nn.Module.__init__(pillar)
            pillar.virtual, pillar.real_points_only = True, False
            pillar.build_reader(cfg.MODEL.FusionVFE.RadarBackbone)
            self.assertEqual(pillar.reader.ospe.mode, mode)
            self.assertEqual(pillar.reader.real_encoder[0].in_features, 31)
            self.assertEqual(pillar.reader.generated_encoder[0].in_features, 31)
            self.assertTrue(pillar.reader.ospe.foreground_only)
            self.assertEqual(pillar.reader.ospe.class_weights, (.1, 1., 2., 2.))
            self.assertIsNone(pillar.reader.radar_query_visual_residual)
            run_env = dict(os.environ, TRAIN_DRY_RUN='1', TRAIN_OSPE_MODE=mode, TRAIN_RESUME_CKPT='')
            run_env.pop('TRAIN_GPUS', None)  # Use the user's current default card count.
            run = subprocess.run(['bash', 'tools/research/run_ospe_full.sh'], cwd=ROOT,
                                 env=run_env, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn(filename, run.stdout)
            cfg.OPTIMIZATION.LR = .0007
            adjusted = assert_backend_matches(cfg)
            self.assertEqual(adjusted['ospe_declared_optimization_changes'],
                             {'OPTIMIZATION.LR': {'recorded': base.OPTIMIZATION.LR, 'current': .0007}})
            self.assertEqual(cfg.OPTIMIZATION.LR, .0007)
            cfg.OPTIMIZATION.WEIGHT_DECAY *= 2
            with self.assertRaisesRegex(AssertionError, 'more than'):
                assert_backend_matches(cfg)

    def test_lr_contract_rejects_invalid_values_and_keeps_other_settings_strict(self):
        base = cfg_from_yaml_file(str(ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_ospe.yaml'), EasyDict())
        for value in (0., -1., float('nan'), float('inf'), True, '0.0007'):
            cfg = copy.deepcopy(base)
            cfg.OPTIMIZATION.LR = value
            with self.assertRaisesRegex(AssertionError, 'finite and positive'):
                assert_backend_matches(cfg)
        cfg = copy.deepcopy(base)
        cfg.MODEL.FusionVFE.OnlineDiffusion.MAX_ANCHORS += 1
        with self.assertRaisesRegex(AssertionError, 'more than'):
            assert_backend_matches(cfg)


if __name__ == '__main__':
    unittest.main()
