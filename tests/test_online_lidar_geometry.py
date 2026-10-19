"""CPU geometry/loss/fusion checks; no dataset, CUDA kernels or detector training.

Run from the repository root:
    python -m unittest discover -s tests -p 'test_online_lidar_geometry.py' -v
"""

import copy
import importlib.util
from pathlib import Path
import unittest
from unittest import mock

import torch
from easydict import EasyDict

from diffusion_online.geometry import (
    camera_rays, ray_shift_bounds, lidar_depth_targets, normalized_match_weights,
    project_doppler_context, select_image_supported_rays,
)


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative_path):
    # Loading the small modules directly keeps these tests independent of the
    # pcdet.models package's CUDA/spconv detector imports.
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OnlineRadarDiffusion = load_module('online_lidar_test',
    'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py').OnlineRadarDiffusion
Fusion = load_module('source_fusion_test',
    'pcdet/models/fusion/fusion_after_bev_anchor_groups.py').FusionAfterBEVAnchorGroups


def generator_config(**overrides):
    cfg = EasyDict(CHECKPOINT=str(ROOT / 'diffusion_debug01/checkpoints/depth_1d_proxy_4ep.pt'),
        SAMPLES_PER_ANCHOR=4, MAX_ANCHORS=8, STEPS_TRAIN=4, STEPS_EVAL=8,
        MAX_RESIDUAL_M=3.0, IMAGE_DROPOUT=0.0, X0_TARGET='lidar_depth_residual',
        RAY_CONSTRAINTS=True, RADAR_RANGE_TOLERANCE_M=2.0, RAY_PROPOSAL_FACTOR=2,
        VIRTUAL_ATTRIBUTE_MODE='source_context', LIDAR_MAX_DEPTH_SPREAD_M=2.0)
    cfg.update(overrides)
    return cfg


def synthetic_batch(depth=8.5):
    points = torch.zeros(3, 18)
    points[:, 1:4] = torch.tensor([[8., 0., 0.], [8., 0.3, 0.], [8., -0.3, 0.]])
    points[:, 4:8] = torch.tensor([[12., 2., 3., 0.], [14., 3., 4., -1.], [16., 4., 5., 0.]])
    points[:, -2:] = 1
    r2c = torch.tensor([[0., -1., 0., 0.], [0., 0., -1., 0.],
                        [1., 0., 0., 0.], [0., 0., 0., 1.]])
    projection = torch.tensor([[24., 0., 32., -0.6], [0., 24., 24., 0.], [0., 0., 1., 0.]])
    return dict(points=points, batch_size=1, frame_id=['00001'],
        lidar_aug_matrix=torch.eye(4)[None], trans_lidar_to_cam=r2c[None],
        trans_cam_to_img=projection[None], images=torch.full((1, 3, 48, 64), 0.5),
        image_shape=torch.tensor([[48, 64]]),
        diffusion_mask_score_map=torch.full((1, 48, 64), 180.),
        diffusion_mask_class_map=torch.ones(1, 48, 64, dtype=torch.long),
        diffusion_depth_map=torch.full((1, 48, 64), depth))


def fusion_model(max_generated=4):
    cfg = EasyDict(POINT_CLOUD_RANGE=[0, -25.6, -3, 51.2, 25.6, 2],
        MAX_GENERATED_PER_ANCHOR=max_generated, USE_SOURCE_CONTEXT=True,
        NORMALIZE_SOURCE_MASS=True, BILINEAR_SCATTER=True, RETAIN_RADAR_PATH=True,
        LOG_DIAGNOSTICS=True)
    return Fusion(cfg, num_bev_features=256, image_in_channels=128,
                  image_out_channels=128, radar_in_channels=128, radar_out_channels=128)


class GeometryTests(unittest.TestCase):
    def test_translated_projection_ray_and_range_bounds(self):
        batch = synthetic_batch()
        r2c, p2 = batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0]
        uv = torch.tensor([[30., 24.], [34., 25.]])
        origin, direction = camera_rays(uv, r2c, p2)
        prior_depth = torch.tensor([8., 12.])
        prior = origin + prior_depth[:, None] * direction
        projected, recovered_depth = OnlineRadarDiffusion.project(prior, r2c, p2)
        torch.testing.assert_close(projected, uv)
        torch.testing.assert_close(recovered_depth, prior_depth)
        lower, upper, valid = ray_shift_bounds(origin, direction, prior_depth,
                                               prior.norm(dim=1), 3., 1.)
        self.assertTrue(valid.all())
        for fraction in [0., 0.2, 1.]:
            shift = lower + fraction * (upper - lower)
            xyz = prior + direction * shift[:, None]
            projected, _ = OnlineRadarDiffusion.project(xyz, r2c, p2)
            torch.testing.assert_close(projected, uv, atol=1e-5, rtol=1e-5)
            self.assertTrue((xyz.norm(dim=1) - prior.norm(dim=1)).abs().max() <= 1.00001)
            self.assertTrue(((xyz - prior).norm(dim=1) <= 3.00001).all())

    def test_sparse_lidar_missing_boundary_and_duplicate_weights(self):
        depth = torch.zeros(7, 7)
        depth[3, 3] = 10
        uv = torch.tensor([[3., 3.], [3.2, 3.], [0., 0.]])
        target, found, valid, weight, index = lidar_depth_targets(depth, uv, 1, 2.)
        self.assertEqual(found.tolist(), [True, True, False])
        self.assertEqual(target.tolist(), [10., 10., 0.])
        normalized = normalized_match_weights(weight, index, valid)
        self.assertLessEqual(float(normalized.sum()), 1.)
        depth[3, 4] = 20
        _, _, valid, weight, _ = lidar_depth_targets(depth, uv[:1], 1, 2.)
        self.assertFalse(valid.item())
        self.assertEqual(weight.item(), 0.)

    def test_doppler_projection_and_historical_unavailability(self):
        source = torch.tensor([[10., 0., 0.]]).repeat(3, 1)
        angle = torch.tensor(5. * torch.pi / 180)
        generated = torch.tensor([[20., 0., 0.], [10., 0., 0.], [10., 0., 0.]])
        generated[1] = torch.stack((10 * angle.cos(), 10 * angle.sin(), angle * 0))
        attributes = torch.tensor([[10., 2., 3., 0.], [10., 2., 3., 0.], [10., 2., 3., -1.]])
        projected, confidence = project_doppler_context(source, generated, attributes)
        torch.testing.assert_close(projected[0], attributes[0, 1:3])
        torch.testing.assert_close(projected[1], attributes[1, 1:3] * angle.cos())
        self.assertTrue((projected[2] == 0).all())
        self.assertEqual(confidence[2].item(), 0.)
        self.assertTrue((confidence <= 0.25).all())

    def test_soft_image_selection_retains_radar_and_maskless_slots(self):
        prior = torch.zeros(8, 3)
        source = torch.zeros(8, dtype=torch.long)
        uv = torch.full((8, 2), 2.)
        selected = select_image_supported_rays(prior, source, 4, 2, uv,
            torch.full((3, 5, 5), 0.5), torch.zeros(8), source, source[:1], 0.25)
        self.assertEqual(selected.tolist(), [0, 1, 2, 3])
        scores = torch.zeros(8)
        scores[4] = 1
        selected = select_image_supported_rays(prior, source, 4, 2, uv,
            torch.full((3, 5, 5), 0.5), scores, torch.ones_like(source),
            torch.ones(1, dtype=torch.long), 0.25)
        self.assertIn(0, selected.tolist())
        self.assertIn(4, selected.tolist())


class OnlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_lidar_losses_train_image_condition_and_reference_head(self):
        for noise_weight, depth_weight in [(1., 0.), (0., 1.)]:
            with self.subTest(noise_weight=noise_weight, depth_weight=depth_weight):
                torch.manual_seed(2026)
                model = OnlineRadarDiffusion(generator_config(
                    TRAIN_CONDITION_ENCODER=True, NOISE_WEIGHT=noise_weight,
                    DEPTH_WEIGHT=depth_weight), [0, -25.6, -3, 51.2, 25.6, 2]).train()
                self.assertTrue(model.base.training)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
                before = {name: p.detach().clone() for name, p in model.base.named_parameters()}
                model(synthetic_batch())
                self.assertGreater(model.metrics['diffusion_lidar_matched'], 0)
                model.loss.backward()
                # Test the two losses separately: neither may lose the image,
                # condition-MLP or scalar-reference gradient path.
                for module in (model.base.image_encoder, model.base.condition,
                               model.base.depth_head, model.denoiser):
                    parameters = list(module.parameters())
                    self.assertTrue(all(p.requires_grad and p.grad is not None and
                                        torch.isfinite(p.grad).all() for p in parameters))
                    self.assertGreater(sum(p.grad.abs().sum().item() for p in parameters), 0.)
                optimizer.step()
                for prefix in ('image_encoder.', 'condition.', 'depth_head.'):
                    self.assertTrue(any(not torch.equal(before[name], p.detach())
                        for name, p in model.base.named_parameters() if name.startswith(prefix)))
                # Missing LiDAR must remain zero loss, including for the newly
                # trainable encoder; it must not create proxy or zero labels.
                optimizer.zero_grad(set_to_none=True)
                model(synthetic_batch(depth=0.))
                self.assertEqual(model.loss.item(), 0.)
                model.loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    and torch.count_nonzero(p.grad) == 0
                                    for p in model.base.parameters()))

    def test_trainable_condition_keeps_checkpoint_and_inference_compatible(self):
        frozen = OnlineRadarDiffusion(generator_config(), [0, -25.6, -3, 51.2, 25.6, 2]).train()
        self.assertFalse(frozen.base.training)
        self.assertTrue(all(not p.requires_grad for p in frozen.base.parameters()))
        trainable = OnlineRadarDiffusion(generator_config(TRAIN_CONDITION_ENCODER=True),
                                        [0, -25.6, -3, 51.2, 25.6, 2])
        trainable.load_state_dict(frozen.state_dict(), strict=True)
        frozen.eval()
        trainable.eval()
        self.assertFalse(trainable.base.training)
        batch = synthetic_batch()
        del batch['diffusion_depth_map']
        with torch.no_grad():
            old = frozen(copy.deepcopy(batch))
            new = trainable(batch)
        self.assertFalse(new['points'].requires_grad)
        torch.testing.assert_close(new['points'], old['points'], rtol=0, atol=0)

    def test_proxy_teacher_cannot_be_unfrozen(self):
        with self.assertRaisesRegex(ValueError, 'requires X0_TARGET=lidar_depth_residual'):
            OnlineRadarDiffusion(generator_config(TRAIN_CONDITION_ENCODER=True, X0_TARGET='proxy'),
                                 [0, -25.6, -3, 51.2, 25.6, 2])

    def test_x0_is_lidar_residual_and_unmatched_frames_have_zero_aux_loss(self):
        model = OnlineRadarDiffusion(generator_config(RAY_PROPOSAL_FACTOR=1,
                                                     TRAIN_CONDITION_ENCODER=True),
                                     [0, -25.6, -3, 51.2, 25.6, 2]).train()
        captured = []
        def predict(noisy, time, condition):
            captured.append(noisy.detach().clone())
            return noisy * 0
        with mock.patch.object(model, '_sample', side_effect=lambda c, *args: c[:, 0] * 0), \
             mock.patch.object(model.denoiser, 'forward', side_effect=predict), \
             mock.patch('torch.randn_like', side_effect=lambda x: torch.zeros_like(x)), \
             mock.patch('torch.randint', side_effect=lambda high, shape, **kw: torch.zeros(shape, dtype=torch.long, **kw)):
            result = model(synthetic_batch())
        meta = result['diffusion_groups'][0]
        expected = (8.5 - meta['prior_camera_depth']) / 2
        torch.testing.assert_close(captured[-1] / model.schedule.alpha_bar[0].sqrt(), expected)
        self.assertGreater(model.metrics['diffusion_lidar_matched'], 0)
        result = model(synthetic_batch(depth=0.))
        self.assertEqual(model.metrics['diffusion_lidar_matched'], 0)
        self.assertEqual(model.loss.item(), 0.)
        model.loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.denoiser.parameters()))

    def test_eval_ignores_lidar_and_is_frame_deterministic(self):
        model = OnlineRadarDiffusion(generator_config(), [0, -25.6, -3, 51.2, 25.6, 2]).eval()
        batch = synthetic_batch()
        del batch['diffusion_depth_map']
        with torch.no_grad():
            a = model(copy.deepcopy(batch))
            batch['diffusion_depth_map'] = object()  # Raises if treated as a depth tensor.
            b = model(batch)
        self.assertTrue(torch.equal(a['points'], b['points']))
        virtual = a['points'][a['points'][:, -1] > a['points'][:, -2]]
        self.assertTrue((virtual[:, 4] == 0).all())
        self.assertTrue((virtual[:, -2] == 0).all())
        self.assertTrue((virtual[:, -1] == 1).all())
        meta = a['diffusion_groups'][0]
        xyz = meta['generated_xyz']
        uv, _ = model.project(xyz, batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0])
        torch.testing.assert_close(uv, meta['image_uv'], atol=1e-4, rtol=1e-5)

    def test_joint_generator_fusion_backward_and_coordinate_augmentation(self):
        model = OnlineRadarDiffusion(generator_config(TRAIN_CONDITION_ENCODER=True),
                                     [0, -25.6, -3, 51.2, 25.6, 2]).train()
        batch = synthetic_batch()
        # Reflect, rotate and scale points while camera geometry stays original.
        theta = torch.tensor(0.2)
        aug = torch.tensor([[theta.cos(), -theta.sin(), 0., 0.],
                            [theta.sin(), theta.cos(), 0., 0.],
                            [0., 0., 1., 0.], [0., 0., 0., 1.]])
        aug[:3, :3] *= 1.02
        aug[:3, 1] *= -1
        batch['lidar_aug_matrix'] = aug[None]
        batch['points'][:, 1:4] = batch['points'][:, 1:4] @ aug[:3, :3].T
        batch['flip_x'] = torch.tensor([True])
        batch = model(batch)
        meta = batch['diffusion_groups'][0]
        unaugmented = meta['generated_xyz'] @ torch.linalg.inv(aug)[:3, :3].T
        uv, _ = model.project(unaugmented, batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0])
        uv[:, 0] = 63 - uv[:, 0]
        torch.testing.assert_close(uv, meta['image_uv'], atol=1e-4, rtol=1e-5)
        batch['spatial_features'] = torch.randn(1, 128, 8, 8, requires_grad=True)
        batch['pillar_features_scattered'] = torch.randn(1, 128, 8, 8, requires_grad=True)
        batch['features'] = [torch.randn(1, 64, 12, 16, requires_grad=True)]
        fusion = fusion_model().train()
        output = fusion(batch)['spatial_features_2d']
        self.assertEqual(tuple(output.shape), (1, 256, 8, 8))
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in fusion.metrics.values()))
        self.assertIn('fusion_real_attention_mean', fusion.metrics)
        (output.square().mean() + model.loss).backward()
        for module in (model.base, model.denoiser, fusion):
            for name, parameter in module.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_bilinear_scatter_has_coordinate_gradients(self):
        fusion = fusion_model()
        xyz = torch.tensor([[8.2, 0.7, 0.]], requires_grad=True)
        feature = torch.ones(1, 256)
        with mock.patch.object(fusion, '_group_updates', return_value=[(xyz, feature, torch.ones(1))]):
            output = fusion._scatter_updates([{}], torch.zeros(1, 128, 8, 8),
                                             torch.zeros(1, 64, 12, 16), 48, 64)
        spatial_cost = torch.arange(64).reshape(1, 1, 8, 8)
        (output * spatial_cost).sum().backward()
        self.assertGreater(xyz.grad[:, :2].abs().sum().item(), 0.)

    def test_duplicating_hypotheses_does_not_change_source_influence(self):
        gen = OnlineRadarDiffusion(generator_config(), [0, -25.6, -3, 51.2, 25.6, 2]).eval()
        with torch.no_grad():
            meta = gen(synthetic_batch())['diffusion_groups'][0]
        source = int(meta['source_index'][0])
        single = {}
        anchor_fields = ('anchor_xyz', 'anchor_attributes')
        for key, value in meta.items():
            single[key] = value[source:source + 1] if key in anchor_fields else value[:1]
        single['source_index'] = torch.zeros(1, dtype=torch.long)
        duplicate = {k: v if k in anchor_fields else v.repeat_interleave(2, 0)
                     for k, v in single.items()}
        fusion = fusion_model()
        radar, image = torch.randn(1, 128, 8, 8), torch.randn(1, 64, 12, 16)
        a = fusion._group_updates(single, radar, image, 48, 64)
        b = fusion._group_updates(duplicate, radar, image, 48, 64)
        torch.testing.assert_close(a[0][1], b[0][1])
        torch.testing.assert_close((a[1][1] * a[1][2][:, None]).sum(0),
                                   (b[1][1] * b[1][2][:, None]).sum(0))
        torch.testing.assert_close(
            fusion._scatter_updates([single], radar, image, 48, 64),
            fusion._scatter_updates([duplicate], radar, image, 48, 64))

    def test_legacy_checkpoint_layout_and_config_stay_compatible(self):
        model = OnlineRadarDiffusion(generator_config(X0_TARGET='proxy', RAY_CONSTRAINTS=False,
            RAY_PROPOSAL_FACTOR=1, VIRTUAL_ATTRIBUTE_MODE='inherit'),
            [0, -25.6, -3, 51.2, 25.6, 2]).eval()
        with torch.no_grad():
            out = model(synthetic_batch())
        meta = out['diffusion_groups'][0]
        virtual = out['points'][3:]
        torch.testing.assert_close(virtual[:, 4:8], meta['anchor_attributes'][meta['source_index']])
        legacy_cfg = EasyDict(POINT_CLOUD_RANGE=[0, -25.6, -3, 51.2, 25.6, 2])
        fusion = Fusion(legacy_cfg, 256, 128, 128, 128, 128)
        self.assertEqual(fusion.generated_encoder[0].in_features, 199)
        self.assertIsNotNone(fusion.update.bias)


if __name__ == '__main__':
    unittest.main()
