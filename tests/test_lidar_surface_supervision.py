"""Measured-XYZ plane geometry, boundary rejection and training-only integration."""
import copy
import ast
from collections import defaultdict
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import torch

from diffusion_online.surface_teacher import rasterize_depth_and_surface, local_surface_teacher, _plane
from diffusion_online.lidar_teacher import cap_support_mass
from test_online_lidar_geometry import OnlineRadarDiffusion, generator_config, synthetic_batch
from test_s1_quality_training import quality_reader


def projection():
    return torch.tensor([[100., 0., 32., -2.5], [0., 100., 24., 0.], [0., 0., 1., 0.]])


def surface(z=10., normal=(0., 0., 1.), query=(32.4, 24.3)):
    p = projection()
    uv = torch.tensor([[u, v] for u in [24., 28., 32., 36., 40.] for v in [16., 32.]])
    inv = torch.linalg.inv(p[:, :3])
    origin = -inv @ p[:, 3]
    rays = torch.cat((uv, torch.ones(len(uv), 1)), 1) @ inv.T
    n = torch.tensor(normal)
    depth = (z - (n * origin).sum()) / (rays * n).sum(1)
    xyz = origin + rays * depth[:, None]
    depth_map, records = rasterize_depth_and_surface(uv.numpy(), xyz.numpy(), (48, 64))
    return torch.from_numpy(records), torch.from_numpy(depth_map), torch.tensor([query]), p


def teacher(records, uv, p, prior=10., **kwargs):
    return local_surface_teacher(records, (48, 64), uv, torch.full((len(uv),), prior),
        torch.full((len(uv),), -3.), torch.full((len(uv),), 3.), p, **kwargs)


class SurfaceTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_exact_measured_plane_between_scanlines_including_projection_translation(self):
        records, _, uv, p = surface(normal=(.1, .2, 1.))
        result = teacher(records, uv, p)
        self.assertTrue(result['valid'].item())
        inv = torch.linalg.inv(p[:, :3])
        origin = -inv @ p[:, 3]
        ray = torch.cat((uv, torch.ones(1, 1)), 1) @ inv.T
        expected = (10 - (origin * torch.tensor([.1, .2, 1.])).sum()) / (ray * torch.tensor([.1, .2, 1.])).sum(1)
        torch.testing.assert_close(result['target'], expected, atol=2e-5, rtol=0)
        self.assertLess(result['rmse'].item(), 1e-5)
        self.assertEqual(int(result['support_count']), 10)
        self.assertAlmostEqual(result['support_weights'].sum().item(), 1., places=6)
        self.assertFalse(result['target'].requires_grad)

    def test_plane_rejects_degenerate_and_malformed_rows_before_solver(self):
        records, _, _, _ = surface()
        xyz = records[:, 1:].double().repeat(8, 1, 1)
        weight = torch.ones(xyz.shape[:2], dtype=torch.float64)
        weight[1] = 0
        xyz[2] = xyz[2, :1].clone()
        weight[3, 2:] = 0
        xyz[4, 0] = float('nan')
        xyz[5, 0] = float('inf')
        weight[5, 0] = 0
        xyz[6] += xyz.new_tensor([1e9, -1e9, 1e9])
        weight[7, 0] = float('nan')
        center, normal, residual, rmse, values = _plane(xyz, weight, min_support=6)
        self.assertEqual(torch.isfinite(rmse).tolist(), [True, False, False, False, False, True, True, False])
        self.assertTrue(torch.isfinite(center).all())
        self.assertTrue(torch.isfinite(normal).all())
        self.assertTrue(torch.isfinite(values).all())
        self.assertLess(float(rmse[6]), 1e-6)

    def test_surface_teacher_does_not_call_cuda_or_torch_eigh(self):
        records, _, uv, p = surface(normal=(.1, .2, 1.))
        with mock.patch.object(torch.linalg, 'eigh', side_effect=RuntimeError('GPU solver failure')):
            result = teacher(records, uv, p)
        self.assertTrue(result['valid'].item())

    def test_single_empty_patch_from_training_failure_never_enters_any_solver(self):
        # Actual crash shape: last chunk [1,32,3], all weights zero, covariance zero.
        xyz = torch.full((1, 32, 3), 12.)
        with mock.patch.object(np.linalg, 'eigh', side_effect=AssertionError('empty patch must be skipped')):
            center, normal, residual, rmse, values = _plane(xyz, torch.zeros(1, 32), min_support=6)
        self.assertTrue(torch.isinf(rmse).all())
        self.assertTrue(torch.isinf(residual).all())
        self.assertEqual(float(values.sum()), 0.)
        self.assertTrue(torch.isfinite(center).all() and torch.isfinite(normal).all())

    def test_failed_cpu_batch_is_isolated_per_patch_and_drops_only_bad_patch(self):
        records, _, _, _ = surface()
        xyz = records[:, 1:].repeat(2, 1, 1)
        xyz[1, :, 0] *= 3
        original = np.linalg.eigh
        def fail_one(matrix):
            if matrix.ndim == 3 or matrix[0, 0] > matrix[1, 1]:
                raise np.linalg.LinAlgError('synthetic convergence failure')
            return original(matrix)
        with mock.patch.object(np.linalg, 'eigh', side_effect=fail_one):
            _, _, _, rmse, _ = _plane(xyz, torch.ones(xyz.shape[:2]), min_support=6)
        self.assertTrue(torch.isfinite(rmse[0]))
        self.assertTrue(torch.isinf(rmse[1]))

    def test_rasterization_preserves_exact_xyz_and_nearest_depth_not_pixel_backprojection(self):
        uv = np.array([[3.1, 2.2], [3.2, 2.1], [-10., 0.]])
        xyz = np.array([[.123, .456, 10.], [.789, .456, 5.], [0., 0., 3.]])
        depth, records = rasterize_depth_and_surface(uv, xyz, (8, 8))
        self.assertEqual(depth[2, 3], 5.)
        np.testing.assert_array_equal(records, np.array([[19., .789, .456, 5.]], np.float32))
        empty, points = rasterize_depth_and_surface(np.empty((0, 2)), np.empty((0, 3)), (8, 8))
        self.assertEqual(points.shape, (0, 4))
        self.assertEqual(float(empty.sum()), 0.)

    def test_empty_single_point_collinear_outside_hull_and_unreachable_are_unknown(self):
        records, _, uv, p = surface()
        cases = [records[:0], records[:1], records[records[:, 0] < 24 * 64], records[records[:, 1] < -.2]]
        for values in cases:
            result = teacher(values, uv, p)
            self.assertFalse(result['valid'].item())
            self.assertTrue(torch.isfinite(result['target']).all())
            self.assertEqual(result['quality'].sum(), 0.)
        self.assertFalse(teacher(records, uv, p, prior=20.)['valid'].item())

    def test_separate_depth_surfaces_do_not_generate_an_intermediate_plane(self):
        records, _, uv, p = surface()
        records = records.clone()
        # Preserve each measured point's pixel ray while putting the right half
        # on another parallel surface; the query lies across that boundary.
        right = records[:, 1] > .1
        origin = torch.tensor([.025, 0., 0.])
        records[right, 1:] = origin + (records[right, 1:] - origin) * 1.14
        result = teacher(records, uv, p)
        self.assertFalse(result['valid'].item())

    def test_reachable_plane_cannot_override_nearest_unreachable_depth_layer(self):
        records, _, uv, p = surface()
        # Background visible through a foreground hole: surrounding foreground
        # support is planar, but the nearest actual observation contradicts it.
        inv = torch.linalg.inv(p[:, :3])
        origin = -inv @ p[:, 3]
        ray = torch.tensor([[32., 24., 1.]]) @ inv.T
        background = origin + ray[0] * 20
        records = torch.cat((records, torch.cat((torch.tensor([24 * 64 + 32.]), background))[None]))
        self.assertFalse(teacher(records, uv, p)['valid'].item())

    def test_grazing_and_depth_uncertainty_checks_and_chunking(self):
        records, _, uv, p = surface(normal=(.1, .2, 1.))
        normal = teacher(records, uv, p)
        self.assertTrue(normal['valid'].item())
        self.assertFalse(teacher(records, uv, p, min_incidence=.9999)['valid'].item())
        repeated = uv.repeat(5, 1)
        a = teacher(records, repeated, p, chunk_size=1)
        b = teacher(records, repeated, p, chunk_size=128)
        for key in ['valid', 'target', 'quality', 'support_weights']:
            torch.testing.assert_close(a[key], b[key], atol=2e-5, rtol=1e-5)

    def test_surface_mass_respects_existing_direct_and_s1_measurements(self):
        records, _, uv, p = surface()
        result = teacher(records, uv.repeat(7, 1), p)
        direct_ids = records[:2, 0].long()
        reserved = torch.tensor([1., .4])
        weight, stats = cap_support_mass(result['quality'], result['support_ids'],
            result['support_weights'], result['valid'], direct_ids, reserved)
        used = torch.zeros(48 * 64)
        used.scatter_add_(0, direct_ids, reserved)
        used.scatter_add_(0, result['support_ids'].flatten(),
                          (weight[:, None] * result['support_weights']).flatten())
        self.assertLessEqual(float(used.max()), 1.000001)
        self.assertLessEqual(stats['max_pixel_mass'], 1.000001)


class SurfaceIntegrationTests(unittest.TestCase):
    def test_measured_xyz_collation_keeps_frames_separate_from_detector_points(self):
        path = Path(__file__).resolve().parents[1] / 'pcdet/datasets/dataset.py'
        tree = ast.parse(path.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'DatasetTemplate')
        method = copy.deepcopy(next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'collate_batch'))
        method.decorator_list = []
        namespace = dict(np=np, defaultdict=defaultdict)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
        records, _, _, _ = surface()
        values = records.numpy()
        batch = namespace['collate_batch']([
            dict(points=np.zeros((1, 17), np.float32), diffusion_surface_points=values),
            dict(points=np.zeros((2, 17), np.float32), diffusion_surface_points=values[:3])])
        self.assertEqual(batch['points'].shape, (3, 18))
        self.assertEqual(batch['diffusion_surface_points'].shape, (len(values) + 3, 5))
        np.testing.assert_array_equal(batch['diffusion_surface_points'][:len(values), 1:], values)
        np.testing.assert_array_equal(batch['diffusion_surface_points'][-3:, 0], np.ones(3))

    def test_new_loss_reaches_geometry_keeps_direct_s1_terms_and_inference_unchanged(self):
        torch.manual_seed(20261019)
        base_cfg = generator_config(TRAIN_CONDITION_ENCODER=True, WEAK_TEACHER='reachable6',
            EXPORT_QUALITY_TARGETS=True, DEPTH_LOSS_BETA=.5, PILOT_RNG_ISOLATION=True)
        model = OnlineRadarDiffusion(generator_config(**dict(base_cfg, SURFACE_SUPERVISION={
            'ENABLED':True, 'WEIGHT':.025, 'WARMUP_STEPS':100})),
            [0, -25.6, -3, 51.2, 25.6, 2]).train()
        baseline = OnlineRadarDiffusion(base_cfg, [0, -25.6, -3, 51.2, 25.6, 2]).train()
        baseline.load_state_dict(model.state_dict(), strict=True)
        model.supervision_step = baseline.supervision_step = 100
        captured = []
        surface_loss = model._surface_losses
        def capture_surface_loss(*args, **kwargs):
            loss = surface_loss(*args, **kwargs)
            captured.append(loss)
            return loss
        model._surface_losses = capture_surface_loss
        batch = synthetic_batch()
        records, depth, _, p = surface(z=8.5)
        batch['trans_cam_to_img'] = p[None]
        batch['diffusion_depth_map'] = depth[None]
        batch['diffusion_surface_points'] = torch.cat((torch.zeros(len(records), 1), records), 1)
        a = baseline(copy.deepcopy(batch))
        b = model(copy.deepcopy(batch))
        torch.testing.assert_close(a['points'], b['points'], rtol=0, atol=0)
        for name in ['diffusion_noise_loss_raw', 'diffusion_depth_loss_raw',
                     'diffusion_weak_noise_loss_raw', 'diffusion_weak_depth_loss_raw', 'diffusion_weak_aux_loss']:
            self.assertEqual(baseline.metrics[name], model.metrics[name], name)
        self.assertGreater(model.metrics['diffusion_surface_positive_queries'], 0)
        self.assertGreater(model.metrics['diffusion_surface_aux_loss'], 0.)
        captured[0].backward(retain_graph=True)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.denoiser.parameters()), 0.)
        reader = quality_reader().train()
        reader.encode_pillars([b['points'][:, 1:]], b['diffusion_groups'])
        self.assertIn('reader_quality_surface_count', reader.metrics)
        model.eval(); baseline.eval()
        batch.pop('diffusion_depth_map'); batch.pop('diffusion_surface_points')
        with torch.no_grad():
            a = baseline(copy.deepcopy(batch))
            b = model(copy.deepcopy(batch))
            torch.testing.assert_close(a['points'], b['points'], rtol=0, atol=0)
        self.assertFalse(any(key.startswith('quality_surface') for key in b['diffusion_groups'][0]))

    def test_surface_quality_ignores_uncertain_threshold_labels_and_geometry_gradient(self):
        from test_source_aware_pillars import frame
        from test_s1_quality_training import with_targets
        reader = quality_reader().train()
        points, meta = frame()
        points.requires_grad_()
        meta = with_targets(meta, weight=(0., 0.))
        meta.update(quality_surface_error=torch.tensor([.1, .8]),
                    quality_surface_weight=torch.tensor([.4, .8]),
                    quality_surface_uncertainty=torch.tensor([.05, .2]),
                    quality_surface_valid=torch.tensor([True, True]),
                    quality_surface_coefficient=.25)
        reader.encode_pillars([points], [meta])
        self.assertEqual(reader.metrics['reader_quality_surface_count'], 1)
        self.assertAlmostEqual(float(reader.quality_loss), .1 * .25 * .4 * np.log(2), places=7)
        reader.quality_loss.backward()
        self.assertIsNone(points.grad)
        self.assertLess(float(reader.reliability[-1].bias.grad), 0.)


if __name__ == '__main__':
    unittest.main()
