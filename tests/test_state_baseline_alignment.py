"""Compare the restored frontend against the actual best-run source snapshot."""
import copy
import hashlib
import json
import os
import shlex
from pathlib import Path
import subprocess
import unittest

import torch
from torch import nn
from easydict import EasyDict

from diffusion_online.point_set_diffusion import predict_point_set_noise
from diffusion_online.state_image_sampling import StateImageSampler
from pcdet.config import cfg_from_yaml_file
from test_lite_compute_equivalence import source_module
from test_local_point_set_diffusion import batch_with_cloud, point_config
from test_online_lidar_geometry import load_module
from check_diffusion_hgsfusion_backend import assert_backend_matches

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'output/cfgs/hgsfusion/hgsfusion_vod_state_point_set_diffusion/state_xyz_full_20261101-153019'
ONLINE = 'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py'
READER = 'pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py'
STATE_CFG = 'tools/cfgs/hgsfusion/hgsfusion_vod_state_point_set_diffusion.yaml'
DSM_CFG = 'tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml'


def recorded_source(path):
    data = (RUN / 'source_snapshot' / path).read_bytes()
    manifest = json.loads((RUN / 'run_manifest.json').read_text())
    assert hashlib.sha256(data).hexdigest() == manifest['source_sha256'][path]
    return data.decode()


def state_config(dropout=0.):
    cfg = point_config(IMAGE_DROPOUT=dropout)
    cfg.IMAGE_CROSS_ATTENTION = copy.deepcopy(cfg.IMAGE_CROSS_ATTENTION)
    cfg.IMAGE_CROSS_ATTENTION.STATE_SAMPLING = EasyDict(ENABLED=True, MAX_NORMALIZED_TIME=.35)
    return cfg


class StateBaselineAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_restored_sources_and_non_dsm_configuration_match_recorded_run(self):
        for path in [STATE_CFG, 'diffusion_online/state_image_sampling.py',
                     'tools/research/run_state_point_set_full.sh']:
            self.assertEqual((ROOT / path).read_text(), recorded_source(path))
        reference = cfg_from_yaml_file(str(RUN / 'hgsfusion_vod_state_point_set_diffusion.yaml'), EasyDict())
        actual = cfg_from_yaml_file(str(ROOT / DSM_CFG), EasyDict())
        actual.MODEL.FusionVFE.RadarOccupancy.pop('RSC_GATE')
        reference.DATA_CONFIG.USE_VIRTUAL_POINTS = False
        reference.DATA_CONFIG.ONLINE_FOREGROUND_FROM_RHGM = False
        online = reference.MODEL.FusionVFE.OnlineDiffusion
        online.pop('STEPS_TRAIN')
        online.pop('STEPS_EVAL')
        online.STEPS = 4
        self.assertEqual(actual, reference)

    def test_joint_frontend_reader_outputs_losses_gradients_and_rng_match_snapshot(self):
        reference_set = source_module('state_recorded_set', recorded_source('diffusion_online/point_set_diffusion.py'))
        reference_teacher = source_module('state_recorded_teacher', recorded_source('diffusion_online/point_set_teacher.py'))
        reference_online = source_module('state_recorded_online', recorded_source(ONLINE))
        for name in ['LocalImagePointSetDenoiser', 'group_candidates', 'sample_point_set',
                     'constrain_generated_points', 'predict_point_set_noise']:
            setattr(reference_online, name, getattr(reference_set, name))
        for name in ['local_lidar_point_sets', 'point_set_geometry_loss']:
            setattr(reference_online, name, getattr(reference_teacher, name))
        old_reader = source_module('state_recorded_reader', recorded_source(READER)).SourceAwarePillarFeatureNet
        current_online = load_module('state_current_online', ONLINE).OnlineRadarDiffusion
        current_reader = load_module('state_current_reader', READER).SourceAwarePillarFeatureNet
        for training, teacher, dropout, flipped in [
                (True, True, 0., False), (True, True, 1., False),
                (True, False, 0., True), (False, False, 0., False)]:
            results = []
            for generator_cls, reader_cls in [
                    (reference_online.OnlineRadarDiffusion, old_reader), (current_online, current_reader)]:
                torch.manual_seed(404)
                generator = generator_cls(state_config(dropout), [0, -25.6, -3, 51.2, 25.6, 2]).train(training)
                reader = reader_cls([16], .16, [0, -25.6, -3, 51.2, 25.6, 2],
                    shared_point_encoder=True, generated_pooling='weighted_max', include_foreground=True,
                    quality_config=dict(ENABLED=True, TARGET_TYPE='gaussian', TARGET_SIGMA_M=.5)).train(training)
                initial = copy.deepcopy(generator.state_dict())
                batch = batch_with_cloud()
                if flipped:
                    batch['flip_x'] = torch.tensor([True])
                if not teacher:
                    batch['diffusion_lidar_points'] = torch.empty(0, 4)
                torch.manual_seed(505)
                generator(batch)
                features, indices = reader.encode_pillars([batch['points'][:, 1:]], batch['diffusion_groups'])
                loss = features.square().mean() + generator.loss
                if training:
                    loss = loss + reader.get_quality_loss()
                    loss.backward()
                grads = {prefix + '.' + key: None if p.grad is None else p.grad.detach().clone()
                         for prefix, model in [('generator', generator), ('reader', reader)]
                         for key, p in model.named_parameters()}
                if training:
                    self.assertTrue(all(feature.grad is not None and torch.isfinite(feature.grad).all()
                                        for feature in batch['features']))
                expected_calls = (2 if training else 3) if dropout == 0. else 0
                self.assertEqual(generator.metrics['diffusion_image_state_sampling_calls'], expected_calls)
                results.append(dict(initial=initial, points=batch['points'].detach(), features=features.detach(),
                    indices=indices, loss=loss.detach(), grads=grads, generator_metrics=generator.metrics,
                    reader_metrics=reader.metrics, rng=torch.random.get_rng_state()))
            a, b = results
            self.assertEqual(a['initial'].keys(), b['initial'].keys())
            for key in a['initial']:
                torch.testing.assert_close(a['initial'][key], b['initial'][key], rtol=0, atol=0)
            for key in ['points', 'features', 'indices', 'loss', 'rng']:
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            self.assertEqual(a['generator_metrics'], b['generator_metrics'])
            self.assertEqual(a['reader_metrics'], b['reader_metrics'])
            for key in a['grads']:
                self.assertEqual(a['grads'][key] is None, b['grads'][key] is None, key)
                if a['grads'][key] is not None:
                    torch.testing.assert_close(a['grads'][key], b['grads'][key], rtol=0, atol=0)

    def test_predictor_corrector_keeps_state_time_and_mixed_t_gradients(self):
        class Denoiser(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(.2))
                self.calls = []

            def forward(self, state, time, condition, context, groups, offset):
                self.calls.append((state.detach().clone(), time.clone(), torch.is_grad_enabled()))
                return self.scale * state + context

        class Sampler:
            def eligible(self, time):
                return time <= .35

            def refresh(self, clean, active, branch):
                self.clean, self.branch = clean, branch
                return torch.ones_like(clean)

        for times in [[.2, .2, .8, .8], [.2] * 4, [.8] * 4]:
            model, sampler = Denoiser(), Sampler()
            state = torch.randn(4, 3, requires_grad=True)
            time = torch.tensor(times)
            output = predict_point_set_noise(model, state, time, torch.full((4, 1), .9),
                None, torch.zeros_like(state), None, None, 1.5, sampler, branch='noise')
            active = time <= .35
            torch.testing.assert_close(output, .2 * state + active[:, None].float())
            output.sum().backward()
            torch.testing.assert_close(model.scale.grad, state.detach().sum())
            self.assertEqual(len(model.calls), 2 if active.any() else 1)
            if active.any():
                self.assertFalse(sampler.clean.requires_grad)
                self.assertEqual(sampler.branch, 'noise')
                torch.testing.assert_close(model.calls[0][0], model.calls[1][0], rtol=0, atol=0)
                torch.testing.assert_close(model.calls[0][1], model.calls[1][1], rtol=0, atol=0)
                self.assertEqual(model.calls[0][2], not bool(active.all()))
                self.assertTrue(model.calls[1][2])

    def test_invalid_geometry_falls_back_without_nan_or_coordinate_gradients(self):
        from diffusion_online.point_set_diffusion import LocalImagePointSetDenoiser
        generator_cls = load_module('state_geometry_online', ONLINE).OnlineRadarDiffusion
        batch = batch_with_cloud()
        model = LocalImagePointSetDenoiser([8, 8], 16, 4)
        features = [feature[0] for feature in batch['features']]
        prior = torch.tensor([[8., 0., 0.], [8., .2, 0.]])
        r2c, p2 = batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0]
        uv, _ = generator_cls.project(prior, r2c, p2)
        context = model.prepare_image_context(features, uv, (48, 64), (48, 64), torch.ones(2))
        sampler = StateImageSampler(model, features, context, prior, prior,
            r2c, p2, torch.eye(4), torch.tensor([0, -25.6, -3, 51.2, 25.6, 2]),
            (48, 64), (48, 64), generator_cls.project, lambda uv: torch.ones(len(uv)), 2., 2.)
        clean = torch.tensor([[0., .1, 0.], [float('nan'), 0., 0.]], requires_grad=True)
        refreshed = sampler.refresh(clean, sampler.eligible(torch.full((2,), .2)), 'sampling')
        torch.testing.assert_close(refreshed.key[1], context.key[1], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(refreshed.key).all())
        (refreshed.key.square().sum() + refreshed.value.square().sum()).backward()
        self.assertIsNone(clean.grad)
        self.assertTrue(all(torch.isfinite(feature.grad).all() for feature in batch['features']))
        self.assertEqual(sampler.metrics()['diffusion_image_state_sampling_fallback'], 1.)

    def test_contract_accepts_only_dsm_changes_and_preserves_input_config(self):
        cfg = cfg_from_yaml_file(str(ROOT / DSM_CFG), EasyDict())
        original = copy.deepcopy(cfg)
        contract = assert_backend_matches(cfg)
        self.assertEqual(cfg, original)
        self.assertFalse(contract['state_experiment_except_dsm_config_equal'])
        self.assertTrue(contract['state_experiment_except_declared_changes_equal'])
        self.assertEqual(contract['declared_state_changes']['diffusion_sampling_steps']['current'],
                         dict(train=4, eval=4))
        self.assertTrue(contract['state_image_sampling']['ENABLED'])
        self.assertFalse(contract['original_backend_except_reader_and_image_depth_config_equal'])
        runtime_cfg = copy.deepcopy(cfg)
        runtime_cfg.update(ROOT_DIR=ROOT, LOCAL_RANK=0, TAG='state_dsm', EXP_GROUP_PATH='cfgs/hgsfusion')
        self.assertTrue(assert_backend_matches(runtime_cfg)['state_experiment_except_declared_changes_equal'])
        for field in ['lr', 'state_sampling', 'data_range']:
            changed = copy.deepcopy(cfg)
            if field == 'lr':
                changed.OPTIMIZATION.LR *= 2
            elif field == 'state_sampling':
                changed.MODEL.FusionVFE.OnlineDiffusion.IMAGE_CROSS_ATTENTION.pop('STATE_SAMPLING')
            else:
                changed.DATA_CONFIG.POINT_CLOUD_RANGE[3] = 50.
            with self.assertRaisesRegex(AssertionError, 'preserve every non-DSM'):
                assert_backend_matches(changed)

    def test_training_launcher_preserves_original_training_arguments(self):
        env = dict(os.environ, TRAIN_DRY_RUN='1', TRAIN_TAG='state_dsm_alignment_dry_run')
        command = subprocess.check_output(['bash', str(ROOT / 'tools/research/run_state_consistency_dsm_full.sh')],
            cwd=ROOT, env=env, text=True)
        arguments = shlex.split(command.splitlines()[0])
        visible = next(arg.split('=', 1)[1] for arg in arguments if arg.startswith('CUDA_VISIBLE_DEVICES='))
        gpu_count = len(visible.split(','))
        self.assertIn('--nproc_per_node=' + str(gpu_count), arguments)
        self.assertEqual(arguments[arguments.index('--batch_size') + 1], str(gpu_count))
        for expected in ['--epochs 25', '--sync_bn --fix_random_seed',
                         '--use_amp', '--eval_start_epoch 15 --eval_interval 1',
                         '--cfg_file ' + DSM_CFG]:
            self.assertIn(expected, command)
        self.assertFalse((ROOT / 'output/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm/state_dsm_alignment_dry_run').exists())
        script = (ROOT / 'tools/research/run_s1_quality_full.sh').read_text()
        for path in ['diffusion_online/state_image_sampling.py',
                     'pcdet/models/backbones_3d/vfe/radar_supported_consensus_gate.py',
                     'pcdet/utils/metric_utils.py']:
            self.assertIn(path, script)


if __name__ == '__main__':
    unittest.main()
