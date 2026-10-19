"""CPU checks of provenance, sparse occupancy, source mass and geometry gradients."""

import copy
import importlib.util
from pathlib import Path
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('source_aware_reader_test', ROOT /
    'pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
Reader = module.SourceAwarePillarFeatureNet


def reader():
    torch.manual_seed(42)
    return Reader([32], 0.16, [0, -25.6, -3, 51.2, 25.6, 2])


def frame():
    # Real-only, mixed and generated-only pillars, respectively.
    points = torch.zeros(4, 17)
    points[:, :3] = torch.tensor([[8.01, 0.01, 0.], [9.01, 0.01, 0.],
                                 [9.02, 0.02, 0.], [10.01, 0.01, 0.]])
    points[:2, 3:7] = torch.tensor([[12., 2., 3., 0.], [16., 3., 4., -1.]])
    points[:2, -2:] = 1
    points[2:, -1] = 1
    xyz = points[2:, :3].clone()
    meta = dict(generated_xyz=xyz, anchor_attributes=points[1:2, 3:7].clone(),
                source_index=torch.zeros(2, dtype=torch.long),
                offset_xyz=xyz - points[1, :3], depth_shift=torch.tensor([0.1, 0.3]),
                prior_camera_depth=torch.tensor([9., 10.]), geometry_score=torch.tensor([0.8, 0.7]),
                mask_score=torch.zeros(2), image_quality=torch.zeros(2),
                doppler_estimate=torch.zeros(2, 2), doppler_confidence=torch.zeros(2))
    return points, meta


def repeat_generated(points, meta, copies):
    repeated = torch.cat((points[:2], points[2:].repeat(copies, 1)))
    repeated_meta = {key: value.clone() if key == 'anchor_attributes' else
                      value.repeat((copies,) + (1,) * (value.ndim - 1))
                      for key, value in meta.items()}
    return repeated, repeated_meta


class SourceAwarePillarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_maskless_points_create_new_pillars_and_keep_real_only_cells(self):
        model = reader().train()
        points, meta = frame()
        fused, indices = model.encode_pillars([points], [meta])
        self.assertEqual(len(indices), 3)
        self.assertEqual(model.metrics['pillar_generated_only_cells'], 1)
        self.assertEqual(model.metrics['pillar_mixed_cells'], 1)
        self.assertEqual(model.metrics['pillar_generated_points'], 2)
        self.assertGreater(fused[-1].abs().sum().item(), 0)
        self.assertGreater(model.metrics['pillar_generated_weight_mean'], 0)
        real, real_indices = model.encode_pillars([points[:2]], [None])
        torch.testing.assert_close(indices[:2], real_indices)
        torch.testing.assert_close(fused[0], real[0], rtol=0, atol=0)

    def test_duplicating_a_sources_candidates_does_not_increase_its_mass(self):
        model = reader().train()
        points, meta = frame()
        original, original_indices = model.encode_pillars([points], [meta])
        repeated, repeated_meta = repeat_generated(points, meta, 4)
        actual, indices = model.encode_pillars([repeated], [repeated_meta])
        torch.testing.assert_close(indices, original_indices)
        torch.testing.assert_close(actual, original, rtol=1e-6, atol=1e-6)

    def test_low_reliability_reduces_amplitude_instead_of_normalizing_it_away(self):
        model = reader()
        points, meta = frame()
        normal, _ = model.encode_pillars([points], [meta])
        with torch.no_grad():
            model.reliability.bias.fill_(-10)
        weak, _ = model.encode_pillars([points], [meta])
        self.assertLess(float(weak[-1].norm()), float(normal[-1].norm()) * 0.001)

    def test_batch_boundaries_empty_branches_and_missing_metadata(self):
        model = reader()
        points, meta = frame()
        fused, indices = model.encode_pillars([points, points], [meta, meta])
        self.assertEqual(indices[:, 0].tolist(), [0, 0, 0, 1, 1, 1])
        torch.testing.assert_close(fused[:3], fused[3:])
        generated, _ = model.encode_pillars([points[2:]], [meta])
        self.assertTrue(torch.isfinite(generated).all())
        empty, empty_indices = model.encode_pillars([points[:0]], [None])
        self.assertEqual(tuple(empty.shape), (0, 32))
        self.assertEqual(tuple(empty_indices.shape), (0, 3))
        with self.assertRaisesRegex(ValueError, 'aligned'):
            model.encode_pillars([points], [None])
        with self.assertRaisesRegex(ValueError, 'order'):
            model.encode_pillars([torch.cat((points[:2], points[2:].flip(0)))], [meta])

    def test_unknown_generated_rcs_is_ignored_but_source_context_is_used(self):
        model = reader()
        points, meta = frame()
        original, _ = model.encode_pillars([points], [meta])
        points[2:, 3] = 9999
        actual, _ = model.encode_pillars([points], [meta])
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
        changed = copy.deepcopy(meta)
        changed['anchor_attributes'][:, 0] += 10
        updated, _ = model.encode_pillars([points], [changed])
        self.assertGreater(float((updated - original).abs().sum()), 0)

    def test_detection_features_backpropagate_to_generator_without_lidar(self):
        # Reuse the existing synthetic camera/radar calibration, not a replica
        # of the generator. This loss contains no diffusion auxiliary term.
        from test_online_lidar_geometry import OnlineRadarDiffusion, generator_config, synthetic_batch

        torch.manual_seed(2026)
        generator = OnlineRadarDiffusion(generator_config(TRAIN_CONDITION_ENCODER=True),
                                         [0, -25.6, -3, 51.2, 25.6, 2]).train()
        batch = generator(synthetic_batch(depth=0.))
        self.assertEqual(generator.loss.item(), 0.)
        model = reader().train()
        features, _ = model.encode_pillars([batch['points'][:, 1:]], batch['diffusion_groups'])
        features.square().mean().backward()
        for block in (model.real_encoder, model.generated_encoder, model.reliability,
                      model.generated_projection, model.pillar_gate, generator.denoiser,
                      generator.base):
            gradients = [p.grad for p in block.parameters() if p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
            self.assertGreater(sum(gradient.abs().sum().item() for gradient in gradients), 0.)

    def test_geometrically_invalid_points_are_removed_without_foreground_filter(self):
        points, meta = frame()
        points[0, :3] = float('nan')
        points[1, 0] = 52
        model = reader()
        features, indices = model.encode_pillars([points], [meta])
        self.assertTrue(torch.isfinite(features).all())
        self.assertEqual(len(indices), 2)
        self.assertEqual(model.metrics['pillar_real_points'], 0)
        self.assertEqual(model.metrics['pillar_generated_points'], 2)

    def test_upper_range_roundoff_does_not_alias_into_another_batch(self):
        model = reader()
        point = torch.zeros(1, 17)
        point[0, :3] = torch.nextafter(torch.tensor([51.2, 25.6, 2.]),
                                      torch.full((3,), float('-inf')))
        point[:, -2:] = 1
        features, indices = model.encode_pillars([point], [None])
        self.assertEqual(indices.tolist(), [[0, 319, 319]])
        self.assertTrue(torch.isfinite(features).all())


if __name__ == '__main__':
    unittest.main()
