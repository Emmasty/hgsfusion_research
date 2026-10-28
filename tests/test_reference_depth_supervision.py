"""Reference head receives teacher depth gradients without a denoiser path."""
import copy
import unittest

import torch
from torch.nn import functional as F

from test_diffusion_random_initialization import build, random_config
from test_diffusion_image_attention import batch_with_features
from test_lidar_surface_supervision import surface


REFERENCE = dict(ENABLED=True, WEIGHT=.1, BETA=.5)


def reference_model(**overrides):
    return build(random_config(REFERENCE_DEPTH_SUPERVISION=REFERENCE, **overrides)).train()


class ReferenceDepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(666)

    def test_three_teacher_reductions_and_gradient_direction(self):
        for source in ('direct', 'weak', 'surface'):
            with self.subTest(source=source):
                model = reference_model()
                model._frame_metrics = {}
                prior = torch.full((3,), 10., requires_grad=True)
                target = torch.tensor([10.4, 8.9, 100.], requires_grad=True)
                reference = torch.tensor([.2, .4, .1], requires_grad=True)
                weights = torch.tensor([.4, .8, 0.], requires_grad=True)
                valid = torch.tensor([True, True, False])
                coefficient = 1. if source == 'direct' else .25
                loss = model._reference_depth_loss(prior, reference, target, valid, weights,
                    source, coefficient=coefficient, mass_normalized=source == 'direct')
                denominator = weights[:2].detach().sum() if source == 'direct' else 2
                expected = .1 * coefficient * (F.smooth_l1_loss(prior[:2].detach() + reference[:2],
                    target[:2].detach(), beta=.5, reduction='none') * weights[:2].detach()).sum() / denominator
                torch.testing.assert_close(loss, expected)
                loss.backward()
                error = prior[:2].detach() + reference[:2].detach() - target[:2].detach()
                expected_grad = .1 * coefficient / denominator * weights[:2].detach() * (error / .5).clamp(-1, 1)
                torch.testing.assert_close(reference.grad[:2], expected_grad)
                self.assertEqual(float(reference.grad[2]), 0.)
                self.assertIsNone(prior.grad)
                self.assertIsNone(target.grad)
                self.assertIsNone(weights.grad)

    def test_unclipped_reference_has_correcting_gradient_for_large_error(self):
        model = reference_model()
        model._frame_metrics = {}
        reference = torch.tensor([4.], requires_grad=True)
        loss = model._reference_depth_loss(torch.tensor([10.]), reference, torch.tensor([10.5]),
            torch.tensor([True]), torch.ones(1), 'direct', mass_normalized=True)
        loss.backward()
        self.assertGreater(float(reference.grad[0]), 0.)

    def test_no_teacher_or_zero_weight_has_finite_zero_gradient(self):
        model = reference_model()
        for valid, weights in [(torch.zeros(2, dtype=torch.bool), torch.zeros(2)),
                               (torch.ones(2, dtype=torch.bool), torch.zeros(2))]:
            model._frame_metrics = {}
            reference = torch.randn(2, requires_grad=True)
            loss = model._reference_depth_loss(torch.ones(2), reference, torch.ones(2),
                valid, weights, 'direct', mass_normalized=True)
            self.assertEqual(float(loss), 0.)
            loss.backward()
            torch.testing.assert_close(reference.grad, torch.zeros(2))

    def test_reference_loss_is_added_without_changing_x0_noise_or_generated_geometry(self):
        model = reference_model(PILOT_RNG_ISOLATION=True)
        disabled_config = random_config(PILOT_RNG_ISOLATION=True)
        baseline = build(disabled_config).train()
        baseline.load_state_dict(model.state_dict(), strict=True)
        batch = batch_with_features()
        a = baseline(copy.deepcopy(batch))
        b = model(copy.deepcopy(batch))
        torch.testing.assert_close(a['points'], b['points'], rtol=0, atol=0)
        for key in ('diffusion_noise_loss_raw', 'diffusion_depth_loss_raw'):
            self.assertEqual(baseline.metrics[key], model.metrics[key])
        self.assertGreater(model.metrics['diffusion_reference_loss'], 0.)
        self.assertAlmostEqual(float(model.loss - baseline.loss), model.metrics['diffusion_reference_loss'], places=6)

    def test_reference_only_backward_reaches_head_and_condition_not_denoiser(self):
        model = reference_model()
        losses = []
        original = model._reference_depth_loss
        def capture(*args, **kwargs):
            loss = original(*args, **kwargs)
            losses.append(loss)
            return loss
        model._reference_depth_loss = capture
        batch = batch_with_features()
        model(batch)
        sum(losses).backward()
        for module in (model.base.condition, model.base.depth_head):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()), 0.)
        self.assertTrue(all(p.grad is None for p in model.denoiser.parameters()))
        self.assertTrue(all(feature.grad is None for feature in batch['features']))

    def test_surface_teacher_supervises_reference_and_reuses_warmup(self):
        model = reference_model(WEAK_TEACHER='reachable6', PILOT_RNG_ISOLATION=True,
            SURFACE_SUPERVISION=dict(ENABLED=True, WEIGHT=.025, WARMUP_STEPS=500))
        batch = batch_with_features()
        records, depth, _, projection = surface(z=8.5)
        batch['trans_cam_to_img'] = projection[None]
        batch['diffusion_depth_map'] = depth[None]
        batch['diffusion_surface_points'] = torch.cat((torch.zeros(len(records), 1), records), 1)
        model.supervision_step = 0
        model(copy.deepcopy(batch))
        self.assertEqual(model.metrics['diffusion_reference_surface_loss_weighted'], 0.)
        model.supervision_step = 500
        model(copy.deepcopy(batch))
        self.assertGreater(model.metrics['diffusion_reference_surface_count'], 0)
        self.assertAlmostEqual(model.metrics['diffusion_reference_surface_loss_weighted'],
            .025 * model.metrics['diffusion_reference_surface_loss_raw'], places=7)

    def test_s1_teacher_supervises_reference_and_keeps_absolute_confidence(self):
        model = reference_model(WEAK_TEACHER='reachable6', WEAK_WARMUP_STEPS=100,
                                LIDAR_PIXEL_RADIUS=0, PILOT_RNG_ISOLATION=True)
        batch = batch_with_features(depth=0.)
        batch['diffusion_depth_map'][0, 20:29:4, 28:37:4] = 8.5
        model.supervision_step = 0
        model(copy.deepcopy(batch))
        self.assertEqual(model.metrics['diffusion_reference_weak_loss_weighted'], 0.)
        model.supervision_step = 100
        model(copy.deepcopy(batch))
        self.assertGreater(model.metrics['diffusion_reference_weak_count'], 0)
        self.assertAlmostEqual(model.metrics['diffusion_reference_weak_loss_weighted'],
            .025 * model.metrics['diffusion_reference_weak_loss_raw'], places=7)

    def test_inference_is_lidar_free_and_reference_setting_only_changes_training(self):
        model = reference_model().eval()
        baseline = build().eval()
        baseline.load_state_dict(model.state_dict(), strict=True)
        batch = batch_with_features()
        batch.pop('diffusion_depth_map')
        with torch.no_grad():
            a = model(copy.deepcopy(batch))
            b = baseline(copy.deepcopy(batch))
        torch.testing.assert_close(a['points'], b['points'], rtol=0, atol=0)

    def test_invalid_reference_config_rejected(self):
        for group in (dict(ENABLED=True, WEIGHT=0), dict(ENABLED=True, BETA=0),
                      dict(ENABLED=True, WEIGHT=float('nan'))):
            with self.subTest(group=group), self.assertRaises(ValueError):
                build(random_config(REFERENCE_DEPTH_SUPERVISION=group))
        from test_online_lidar_geometry import OnlineRadarDiffusion, generator_config
        with self.assertRaisesRegex(ValueError, 'trainable conditions'):
            OnlineRadarDiffusion(generator_config(REFERENCE_DEPTH_SUPERVISION=REFERENCE),
                                 [0, -25.6, -3, 51.2, 25.6, 2])


if __name__ == '__main__':
    unittest.main()
