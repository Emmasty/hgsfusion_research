"""Local visual conditioning, supervision gradients and production call order."""
import ast
import copy
from pathlib import Path
import unittest

import torch
from torch import nn

from diffusion_online.image_cross_attention import LocalImageDepthDenoiser
from test_online_lidar_geometry import OnlineRadarDiffusion, generator_config, synthetic_batch


ROOT = Path(__file__).resolve().parents[1]
ATTENTION = dict(ENABLED=True, IMAGE_CHANNELS=[8, 8], HIDDEN_DIM=16,
                 NUM_HEADS=4, WINDOW_SIZE=3, GAIN_INIT=.1)


def model_config(**kwargs):
    return generator_config(TRAIN_CONDITION_ENCODER=True,
                            IMAGE_CROSS_ATTENTION=ATTENTION, **kwargs)


def batch_with_features(depth=8.5):
    batch = synthetic_batch(depth)
    batch['features'] = [torch.randn(1, 8, 12, 16, requires_grad=True),
                         torch.randn(1, 8, 6, 8, requires_grad=True)]
    return batch


class ImageAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(21)

    def test_spatial_sampling_handles_flipped_uv_and_padding(self):
        model = LocalImageDepthDenoiser([1], hidden_dim=8, num_heads=2)
        feature = torch.arange(7).float().expand(5, 7)[None]
        captured = []
        handle = model.image_projection[0].register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach()))
        # Original u=2, flipped u=(valid_width-1)-2=6; padded width=13.
        context = model.prepare_image_context([feature], torch.tensor([[2., 2.], [6., 2.], [8., 2.]]),
            (9, 13), (7, 9), torch.ones(3))
        handle.remove()
        torch.testing.assert_close(captured[0][:, 4, 0], torch.tensor([1., 3., 4.]))
        self.assertTrue(context.valid[:2].all())
        self.assertFalse(context.valid[2, [2, 5, 8]].any())

    def test_dropped_and_outside_image_exactly_use_radar_fallback(self):
        model = LocalImageDepthDenoiser([8], hidden_dim=16, num_heads=4)
        condition, noise, time = torch.randn(2, 65), torch.randn(2), torch.tensor([.2, .8])
        for drop, uv in [(True, torch.tensor([[20., 20.], [24., 24.]])),
                         (False, torch.full((2, 2), 1000.))]:
            context = model.prepare_image_context([torch.randn(8, 12, 16)], uv,
                (48, 64), (48, 64), torch.ones(2), drop_image=drop)
            prediction = model(noise, time, condition, context)
            fallback = model.net(torch.cat((condition, noise[:, None], time[:, None]), 1)).squeeze(1)
            self.assertTrue(torch.isfinite(prediction).all())
            torch.testing.assert_close(prediction, fallback, rtol=0, atol=0)

    def test_noise_loss_and_sampled_depth_loss_both_train_qkv_and_image_features(self):
        for noise_weight, depth_weight in [(1., 0.), (0., 1.)]:
            with self.subTest(noise_weight=noise_weight):
                model = OnlineRadarDiffusion(model_config(NOISE_WEIGHT=noise_weight,
                    DEPTH_WEIGHT=depth_weight), [0, -25.6, -3, 51.2, 25.6, 2]).train()
                batch = batch_with_features()
                model(batch)
                self.assertGreater(model.metrics['diffusion_lidar_matched'], 0)
                model.loss.backward()
                for module in [model.denoiser.query_projection, model.denoiser.key_projection,
                               model.denoiser.value_projection, model.denoiser.image_projection,
                               model.base.condition, model.base.depth_head]:
                    parameters = list(module.parameters())
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in parameters))
                    self.assertGreater(sum(p.grad.abs().sum().item() for p in parameters), 0.)
                for feature in batch['features']:
                    self.assertTrue(torch.isfinite(feature.grad).all())
                    self.assertGreater(float(feature.grad.abs().sum()), 0.)
                self.assertTrue(all(not p.requires_grad for p in model.base.image_encoder.parameters()))

    def test_query_condition_excludes_appearance_mask_and_quality(self):
        model = OnlineRadarDiffusion(model_config(), [0, -25.6, -3, 51.2, 25.6, 2])
        features = torch.randn(3, 23)
        changed = features.clone()
        changed[:, 21:] = torch.randn(3, 2) * 100
        for a, b in zip(model._radar_condition(features), model._radar_condition(changed)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_no_lidar_is_zero_loss_and_eval_ignores_privileged_fields(self):
        model = OnlineRadarDiffusion(model_config(), [0, -25.6, -3, 51.2, 25.6, 2]).train()
        model(batch_with_features(depth=0.))
        self.assertEqual(float(model.loss), 0.)
        model.loss.backward()
        self.assertTrue(all(p.grad is not None and torch.count_nonzero(p.grad) == 0
                            for p in model.parameters() if p.requires_grad))
        model.eval()
        batch = batch_with_features()
        changed = copy.deepcopy(batch)
        del batch['diffusion_depth_map']
        changed['diffusion_depth_map'].fill_(99999.)
        changed['diffusion_surface_points'] = torch.tensor([[float('nan')]])
        with torch.no_grad():
            first, second = model(batch), model(changed)
        torch.testing.assert_close(first['points'], second['points'], rtol=0, atol=0)

    def test_weak_noise_supervision_receives_visual_context(self):
        model = OnlineRadarDiffusion(model_config(WEAK_TEACHER='reachable6',
            WEAK_WARMUP_STEPS=0, NOISE_WEIGHT=1., DEPTH_WEIGHT=0.,
            LIDAR_PIXEL_RADIUS=0), [0, -25.6, -3, 51.2, 25.6, 2]).train()
        batch = batch_with_features(depth=0.)
        batch['diffusion_depth_map'][0, 20:29:4, 28:37:4] = 8.5
        model(batch)
        self.assertGreater(model.metrics['diffusion_weak_matched'], 0)
        model.loss.backward()
        self.assertGreater(float(model.denoiser.key_projection.weight.grad.abs().sum()), 0.)

    def test_new_weights_roundtrip_and_legacy_net_initialization(self):
        model = OnlineRadarDiffusion(model_config(), [0, -25.6, -3, 51.2, 25.6, 2]).eval()
        other = OnlineRadarDiffusion(model_config(), [0, -25.6, -3, 51.2, 25.6, 2]).eval()
        other.load_state_dict(model.state_dict(), strict=True)
        legacy = OnlineRadarDiffusion(generator_config(), [0, -25.6, -3, 51.2, 25.6, 2])
        for key, value in legacy.denoiser.net.state_dict().items():
            torch.testing.assert_close(value, model.denoiser.net.state_dict()[key], rtol=0, atol=0)
        batch = batch_with_features()
        with torch.no_grad():
            first, second = model(copy.deepcopy(batch)), other(copy.deepcopy(batch))
        torch.testing.assert_close(first['points'], second['points'], rtol=0, atol=0)

    def test_real_fusion_forward_encodes_camera_once_before_generator(self):
        # Execute the production forward without importing optional CUDA detector extensions.
        tree = ast.parse((ROOT/'pcdet/models/backbones_3d/vfe/fusion_vfe.py').read_text())
        node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'FusionVFE')
        forward = next(node for node in node.body if isinstance(node, ast.FunctionDef) and node.name == 'forward')
        scope = {}
        exec(compile(ast.Module(body=[forward], type_ignores=[]), '<FusionVFE.forward>', 'exec'), scope)
        calls = []
        def call(name):
            def run(batch):
                calls.append(name)
                return batch
            return run
        from types import SimpleNamespace
        diffusion = nn.Module()
        diffusion.use_image_attention = True
        diffusion.forward = call('diffusion')
        image = SimpleNamespace(ffn=call('image_ffn'), f2v=call('image_f2v'))
        instance = SimpleNamespace(online_diffusion=diffusion, ImageVFE=image,
            RadarVFE=call('radar'), image_bev_projector=call('projector'),
            use_image_sampler=False, use_radar_occupancy=False, use_fore_sampler=False)
        scope['forward'](instance, {})
        self.assertEqual(calls, ['image_ffn', 'diffusion', 'image_f2v', 'radar', 'projector'])


if __name__ == '__main__':
    unittest.main()
