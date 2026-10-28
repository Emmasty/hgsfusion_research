"""Scratch diffusion initialization has no pilot file dependency or frozen teacher."""
import copy
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
from easydict import EasyDict

from test_online_lidar_geometry import OnlineRadarDiffusion, generator_config
from test_diffusion_image_attention import ATTENTION, batch_with_features

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/research'))
from check_diffusion_hgsfusion_backend import SHARED_CONFIG, assert_backend_matches
from pcdet.config import cfg_from_yaml_file


def random_config(**overrides):
    config = generator_config(INITIALIZATION='random', TRAIN_CONDITION_ENCODER=True,
        IMAGE_CROSS_ATTENTION=ATTENTION, CANDIDATE_CONFIG=dict(
            SEED=42, SIGMA_RANGE_M=.4, SIGMA_AZ_DEG=1., SIGMA_EL_DEG=.5, PATCH_SIZE=9))
    config.pop('CHECKPOINT')
    config.update(overrides)
    return config


def build(config=None):
    return OnlineRadarDiffusion(random_config() if config is None else config,
                                [0, -25.6, -3, 51.2, 25.6, 2])


class RandomInitializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(666)

    def test_random_mode_never_opens_a_checkpoint(self):
        with mock.patch.object(torch, 'load', side_effect=AssertionError('pilot must not be read')):
            model = build()
        self.assertEqual(model.initialization_mode, 'random')
        self.assertEqual(model.candidate_cfg, dict(seed=42, sigma_range=.4,
            sigma_az_deg=1., sigma_el_deg=.5, patch_size=9))
        for module in (model.base.condition, model.base.depth_head, model.denoiser):
            self.assertTrue(all(p.requires_grad for p in module.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.base.image_encoder.parameters()))

    def test_initialization_is_seed_reproducible_but_not_fixed_weights(self):
        first = build()
        torch.manual_seed(666)
        second = build()
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)
        torch.manual_seed(667)
        different = build()
        for name in ('base.condition.0.weight', 'base.depth_head.weight', 'denoiser.net.0.weight',
                     'denoiser.key_projection.weight'):
            self.assertFalse(torch.equal(first.state_dict()[name], different.state_dict()[name]))

    def test_invalid_scratch_settings_fail_without_loading_any_weights(self):
        cases = [dict(CHECKPOINT='/does/not/exist.pt'), dict(TRAIN_CONDITION_ENCODER=False),
                 dict(X0_TARGET='proxy'), dict(CANDIDATE_CONFIG={}), dict(INITIALIZATION='unknown')]
        for overrides in cases:
            with self.subTest(overrides=overrides), mock.patch.object(torch, 'load',
                    side_effect=AssertionError('must reject before reading weights')):
                with self.assertRaises(ValueError):
                    build(random_config(**overrides))
        for key, value in [('SIGMA_RANGE_M', -.1), ('SIGMA_AZ_DEG', float('nan')), ('PATCH_SIZE', 8)]:
            config = random_config()
            config.CANDIDATE_CONFIG[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                build(config)

    def test_scratch_noise_loss_trains_conditions_attention_and_image_features(self):
        model = build(random_config(NOISE_WEIGHT=1., DEPTH_WEIGHT=0.)).train()
        batch = batch_with_features()
        model(batch)
        self.assertGreater(model.metrics['diffusion_lidar_matched'], 0)
        self.assertTrue(torch.isfinite(model.loss))
        model.loss.backward()
        for module in (model.base.condition, model.base.depth_head, model.denoiser.net,
                       model.denoiser.query_projection, model.denoiser.key_projection,
                       model.denoiser.value_projection):
            parameters = list(module.parameters())
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in parameters), 0.)
        for feature in batch['features']:
            self.assertTrue(torch.isfinite(feature.grad).all())
            self.assertGreater(float(feature.grad.abs().sum()), 0.)

    def test_saved_full_state_roundtrip_and_lidar_free_inference(self):
        model, restored = build().eval(), build().eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        batch = batch_with_features()
        del batch['diffusion_depth_map']
        changed = copy.deepcopy(batch)
        changed['diffusion_depth_map'] = torch.full((1, 48, 64), float('nan'))
        changed['diffusion_surface_points'] = torch.full((1, 5), float('nan'))
        with torch.no_grad():
            a = model(copy.deepcopy(batch))
            b = restored(changed)
        torch.testing.assert_close(a['points'], b['points'], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(a['points']).all())

    def test_active_config_has_no_diffusion_checkpoint_and_preserves_backend(self):
        cfg = cfg_from_yaml_file(str(SHARED_CONFIG), EasyDict())
        config = cfg.MODEL.FusionVFE.OnlineDiffusion
        self.assertEqual(config.INITIALIZATION, 'random')
        self.assertNotIn('CHECKPOINT', config)
        with mock.patch.object(torch, 'load', side_effect=AssertionError('pilot must not be read')):
            model = build(config)
        self.assertEqual(model.initialization_mode, 'random')
        contract = assert_backend_matches(cfg)
        self.assertFalse(contract['diffusion_pilot_weights_loaded'])
        self.assertTrue(contract['original_backend_except_reader_and_image_depth_config_equal'])
        self.assertTrue(contract['candidate_sampling_preserved'])


if __name__ == '__main__':
    unittest.main()
