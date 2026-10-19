"""Quality supervision isolation, target alignment and configurable depth loss."""
import copy
import math
import unittest

import torch

from test_online_lidar_geometry import OnlineRadarDiffusion, generator_config, synthetic_batch
from test_source_aware_pillars import Reader, frame


def quality_reader():
    return Reader([32], .16, [0, -25.6, -3, 51.2, 25.6, 2], quality_config={
        'ENABLED': True, 'DEPTH_TOLERANCE_M': .5, 'LOSS_WEIGHT': .1})


def with_targets(meta, direct=(.1, 1.2), weight=(1., 1.), weak=(0., 0.), coefficient=.25):
    meta = copy.deepcopy(meta)
    meta.update(quality_direct_error=torch.tensor(direct), quality_direct_weight=torch.tensor(weight),
                quality_weak_error=torch.tensor([.1, 1.2]), quality_weak_weight=torch.tensor(weak),
                quality_weak_valid=torch.tensor([w > 0 for w in weak]),
                quality_weak_coefficient=coefficient)
    return meta


class QualityTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_quality_bce_and_gradient_direction_ignore_unknown_points(self):
        model = quality_reader().train()
        points, meta = frame()
        meta = with_targets(meta, weight=(1., 0.))
        model.encode_pillars([points], [meta])
        self.assertAlmostEqual(float(model.get_quality_loss()), .1 * math.log(2), places=6)
        self.assertEqual(model.metrics['reader_quality_direct_count'], 1)
        model.get_quality_loss().backward()
        self.assertLess(float(model.reliability[-1].bias.grad), 0.)
        for block in (model.real_encoder, model.generated_encoder, model.pillar_gate):
            self.assertTrue(all(p.grad is None for p in block.parameters()))

    def test_detection_does_not_train_quality_head_and_quality_does_not_move_geometry(self):
        model = quality_reader().train()
        points, meta = frame()
        points.requires_grad_()
        meta = with_targets(meta)
        features, _ = model.encode_pillars([points], [meta])
        features.square().mean().backward(retain_graph=True)
        self.assertTrue(all(p.grad is None for p in model.reliability.parameters()))
        self.assertGreater(float(points.grad[2:, :3].abs().sum()), 0.)
        model.zero_grad(set_to_none=True)
        points.grad = None
        model.get_quality_loss().backward()
        self.assertIsNone(points.grad)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.reliability.parameters()))

    def test_teacher_metadata_cannot_change_forward_features_or_inference(self):
        model = quality_reader().train()
        points, meta = frame()
        first, ids = model.encode_pillars([points], [with_targets(meta)])
        second, ids2 = model.encode_pillars([points], [with_targets(meta, direct=(3., 0.))])
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(ids, ids2)
        model.eval()
        inference, _ = model.encode_pillars([points], [meta])
        torch.testing.assert_close(first, inference, rtol=0, atol=0)
        self.assertIsNone(model.quality_loss)

    def test_weak_confidence_keeps_absolute_mass_and_warmup(self):
        model = quality_reader().train()
        points, meta = frame()
        meta = with_targets(meta, weight=(0., 0.), weak=(.1, .1), coefficient=.25)
        model.encode_pillars([points], [meta])
        self.assertAlmostEqual(float(model.quality_loss), .1 * .25 * .1 * math.log(2), places=7)
        meta['quality_weak_coefficient'] = 0.
        model.encode_pillars([points], [meta])
        self.assertEqual(float(model.quality_loss), 0.)

    def test_empty_and_unsupervised_frames_have_finite_zero_head_gradients(self):
        model = quality_reader().train()
        points, meta = frame()
        for pts, group in [(points[:0], None), (points[:2], None),
                           (points, with_targets(meta, weight=(0., 0.)))]:
            model.zero_grad(set_to_none=True)
            model.encode_pillars([pts], [group])
            self.assertEqual(float(model.quality_loss), 0.)
            model.quality_loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.reliability.parameters()))

    def test_quality_head_can_distinguish_opposite_labels(self):
        torch.manual_seed(8)
        model = quality_reader().train()
        points, meta = frame()
        meta = with_targets(meta)
        optimizer = torch.optim.Adam(model.reliability.parameters(), lr=.03)
        for _ in range(80):
            optimizer.zero_grad()
            model.encode_pillars([points], [meta])
            model.quality_loss.backward()
            optimizer.step()
        model.encode_pillars([points], [meta])
        self.assertLess(float(model.quality_loss), .015)
        self.assertEqual(model.metrics['reader_quality_accuracy'], 1.)

    def test_generator_exports_aligned_detached_targets_for_s1_only_in_training(self):
        generator = OnlineRadarDiffusion(generator_config(TRAIN_CONDITION_ENCODER=True,
            WEAK_TEACHER='reachable6', EXPORT_QUALITY_TARGETS=True, DEPTH_LOSS_BETA=.5),
            [0, -25.6, -3, 51.2, 25.6, 2]).train()
        generator.supervision_step = 100
        batch = synthetic_batch()
        batch['diffusion_depth_map'].zero_()
        batch['diffusion_depth_map'][:, 1::6, 1::4] = 8.5
        result = generator(copy.deepcopy(batch))
        group = result['diffusion_groups'][0]
        n = len(group['generated_xyz'])
        for key in ('quality_direct_error', 'quality_direct_weight', 'quality_weak_error',
                    'quality_weak_weight', 'quality_weak_valid'):
            self.assertEqual(tuple(group[key].shape), (n,))
            self.assertFalse(group[key].requires_grad)
        self.assertEqual(group['quality_weak_coefficient'], .25)
        model = quality_reader().train()
        model.encode_pillars([result['points'][:, 1:]], [group])
        (generator.loss + model.quality_loss).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in generator.parameters() if p.requires_grad))
        generator.eval()
        batch.pop('diffusion_depth_map')
        with torch.no_grad():
            result = generator(batch)
        self.assertFalse(any(k.startswith('quality_') for k in result['diffusion_groups'][0]))
        model.eval()
        model.encode_pillars([result['points'][:, 1:]], result['diffusion_groups'])

    def test_beta_changes_depth_loss_without_changing_generated_geometry_or_noise(self):
        config = generator_config(TRAIN_CONDITION_ENCODER=True, WEAK_TEACHER='reachable6',
                                  PILOT_RNG_ISOLATION=True)
        original = OnlineRadarDiffusion(config, [0, -25.6, -3, 51.2, 25.6, 2]).train()
        smaller = OnlineRadarDiffusion(generator_config(**dict(config, DEPTH_LOSS_BETA=.5)),
                                      [0, -25.6, -3, 51.2, 25.6, 2]).train()
        smaller.load_state_dict(original.state_dict(), strict=True)
        original.supervision_step = smaller.supervision_step = 100
        a = original(synthetic_batch())
        b = smaller(synthetic_batch())
        torch.testing.assert_close(a['points'], b['points'], rtol=0, atol=0)
        self.assertEqual(original.metrics['diffusion_noise_loss_raw'], smaller.metrics['diffusion_noise_loss_raw'])
        self.assertGreater(smaller.metrics['diffusion_depth_loss_raw'], original.metrics['diffusion_depth_loss_raw'])


if __name__ == '__main__':
    unittest.main()
