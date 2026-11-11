"""Functional equivalence to the committed diffusion_camera_sampling baseline.

Reference source is read from its immutable Git commit. CUDA-heavy modules are
tested through their actual method bodies, without importing detector kernels.
"""
import ast
import copy
from functools import lru_cache
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diffusion_online import point_set_diffusion, point_set_teacher
from pcdet.utils.metric_utils import scalar_metrics_to_python
from test_local_point_set_diffusion import batch_with_cloud, point_config
from test_online_lidar_geometry import load_module

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = '8de759e8fdd7fa14c2ee6e3845c61b3c77638df0'
BACKBONE = 'pcdet/models/backbones_3d/vfe/pillarnet_modules/pcnres18.py'
DSM = 'pcdet/models/backbones_3d/vfe/radar_occupancy_2d_v2.py'
READER = 'pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py'
ONLINE = 'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py'


@lru_cache(None)
def reference_source(path):
    return subprocess.check_output(['git', 'show', f'{REFERENCE}:{path}'], cwd=ROOT, text=True)


def source_module(name, source):
    module = ModuleType(name)
    exec(compile(source, name, 'exec'), module.__dict__)
    return module


def method(source, class_name, method_name, namespace=None):
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    namespace = {} if namespace is None else namespace
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), class_name, 'exec'), namespace)
    return namespace[method_name]


class LiteComputeEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.old_set = source_module('baseline_point_set', reference_source('diffusion_online/point_set_diffusion.py'))
        cls.old_teacher = source_module('baseline_set_teacher', reference_source('diffusion_online/point_set_teacher.py'))

    def test_backtracking_outputs_gradients_and_early_exit(self):
        r2c = torch.tensor([[0., -1., 0., 0.], [0., 0., -1., 0.],
                            [1., 0., 0., 0.], [0., 0., 0., 1.]])
        p2 = torch.tensor([[100., 0., 100., 0.], [0., 100., 50., 0.], [0., 0., 1., 0.]])
        # Includes first-pass acceptance, several backtracks, zero fallback,
        # permanently invalid points and the empty frame.
        cases = [([[10., 0., 0.]], [[.2, .1, .1]]),
                 ([[10., 0., 0.], [10., 0., 1.99], [55., 0., 0.]],
                  [[3., 0., 0.], [0., 0., 2.], [.1, 0., 0.]]),
                 ([[10., 0., 2.]], [[0., 0., .01]]), ([], [])]
        for points, moves in cases:
            results = []
            for fn in [self.old_set.constrain_generated_points, point_set_diffusion.constrain_generated_points]:
                prior = torch.tensor(points).reshape(-1, 3).requires_grad_()
                displacement = torch.tensor(moves).reshape(-1, 3).requires_grad_()
                out, valid, fraction = fn(prior, displacement, prior.detach(), r2c, p2,
                    torch.eye(4), torch.tensor([0., -25.6, -3., 51.2, 25.6, 2.]),
                    (100, 200), 3., 2.)
                out.square().sum().backward()
                results.append((out.detach(), valid, fraction, prior.grad, displacement.grad))
            for expected, actual in zip(*results):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_teacher_matches_reference_with_reused_support_and_partial_groups(self):
        torch.manual_seed(123)
        source_id = torch.tensor([0, 0, 0, 0, 1, 1, 4])
        source = torch.tensor([[8., 0., 0.]]).repeat(len(source_id), 1)
        prior = source + torch.randn_like(source) * .12
        cloud = torch.tensor([[8.2, 0., 0.]]) + torch.randn(50, 3) * .15
        cloud = torch.cat([cloud, cloud[:10]])
        groups = point_set_diffusion.group_candidates(source_id, 4)
        for cloud_ in [cloud, cloud[:2], cloud[:0]]:
            expected = self.old_teacher.local_lidar_point_sets(cloud_, prior, source, groups, 3., 2., chunk_size=1)
            actual = point_set_teacher.local_lidar_point_sets(cloud_, prior, source, groups, 3., 2., chunk_size=1)
            self.assertEqual(actual.keys(), expected.keys())
            for key in actual:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_backbone_skips_only_unconsumed_stage_and_preserves_gradients(self):
        old = method(reference_source(BACKBONE), 'SpMiddlePillarEncoder18', 'forward')
        new = method((ROOT / BACKBONE).read_text(), 'SpMiddlePillarEncoder18', 'forward')

        class Stage(nn.Module):
            def __init__(self, factor):
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(factor))
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                return x * self.scale

        for indices in [[0, 1, 2], [1, 2, 3], [2, 0, 2]]:
            baseline = nn.Module()
            baseline.out_indices = indices
            for i in range(1, 5):
                setattr(baseline, f'conv{i}', Stage(1. + i / 10))
            optimized = copy.deepcopy(baseline)
            x = torch.randn(5, 4, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            expected, actual = old(baseline, x), new(optimized, y)
            for a, b in zip(expected, actual):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            sum(v.square().sum() for v in expected).backward()
            sum(v.square().sum() for v in actual).backward()
            torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
            self.assertEqual(optimized.conv4.calls, int(3 in indices))
            self.assertEqual(baseline.state_dict().keys(), optimized.state_dict().keys())
            for a, b in zip(baseline.parameters(), optimized.parameters()):
                self.assertEqual(a.grad is None, b.grad is None)
                if a.grad is not None:
                    torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)

    def test_dsm_2d_target_loss_and_gradient_match_3d_union(self):
        namespace = dict(torch=torch, np=np, nn=nn, F=F)
        tree = ast.parse(reference_source(DSM))
        names = {'check_numpy_to_torch', 'rotate_points_along_z', 'Focal_Loss'}
        nodes = [n for n in tree.body if getattr(n, 'name', None) in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), DSM, 'exec'), namespace)
        old = method(reference_source(DSM), 'RadarOccupancy2DV2', 'get_loss', namespace.copy())
        new = method((ROOT / DSM).read_text(), 'RadarOccupancy2DV2', 'get_loss', namespace.copy())
        # Non-square grid, overlapping boxes at different heights, rotated
        # footprints, clipped edge boxes, and padded invalid entries.
        gt = torch.tensor([[[3., 0., -1., 4., 2., 1., 0., 1.],
                            [3., 0., 3., 4., 2., 1., 0., 2.],
                            [7.8, 2.9, 0., 3., 2., 1., .7, 3.],
                            [0., 0., 0., 0., 0., 0., 0., 0.]],
                           [[-.5, -3.2, 0., 3., 2., 1., -.4, 1.],
                            [4., 0., 1., 2., 4., 1., 1.57, 2.],
                            [6., 1., 0., 2., 2., 1., .2, 3.],
                            [0., 0., 0., 0., 0., 0., 0., 0.]]])
        results = []
        torch.manual_seed(35)
        prediction = torch.rand(2, 1, 6, 8) * .8 + .1
        for fn in [old, new]:
            pred = prediction.clone().requires_grad_()
            captured = {}

            def loss_fn(labels, preds):
                captured['target'] = labels
                return namespace['Focal_Loss']()(preds, labels)

            obj = SimpleNamespace(pcr=np.array([0., -3., -2., 8., 3., 4.], dtype=np.float32),
                voxel_size=torch.ones(3), grid_size=np.array([8, 6, 6]), occ_loss=loss_fn,
                forward_ret_dict=dict(gt_boxes=gt, radar_occ=pred))
            loss = fn(obj)
            loss.backward()
            results.append((captured['target'], loss.detach(), pred.grad))
        for expected, actual in zip(*results):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_scalar_diagnostics_keep_values_types_and_detach(self):
        values = dict(loss=torch.tensor(.1, requires_grad=True), double=torch.tensor(.1, dtype=torch.float64),
                      count=torch.tensor(2 ** 60 + 1), flag=torch.tensor(True), empty_count=0)
        result = scalar_metrics_to_python(values)
        for key, value in values.items():
            expected = value.item() if isinstance(value, torch.Tensor) else value
            self.assertEqual(result[key], expected)
            self.assertIs(type(result[key]), type(expected))

    def test_joint_generator_reader_loss_gradients_rng_and_checkpoint_compatibility(self):
        old_online = source_module('baseline_online', reference_source(ONLINE))
        for name in ['LocalImagePointSetDenoiser', 'group_candidates', 'sample_point_set', 'constrain_generated_points']:
            setattr(old_online, name, getattr(self.old_set, name))
        for name in ['local_lidar_point_sets', 'point_set_geometry_loss']:
            setattr(old_online, name, getattr(self.old_teacher, name))
        old_reader = source_module('baseline_reader', reference_source(READER)).SourceAwarePillarFeatureNet
        new_online = load_module('lite_online', ONLINE).OnlineRadarDiffusion
        new_reader = load_module('lite_reader', READER).SourceAwarePillarFeatureNet
        for training, observed in [(True, True), (True, False), (False, False)]:
            results = []
            for generator_cls, reader_cls in [(old_online.OnlineRadarDiffusion, old_reader), (new_online, new_reader)]:
                torch.manual_seed(404)
                generator = generator_cls(point_config(), [0, -25.6, -3, 51.2, 25.6, 2]).train(training)
                reader = reader_cls([16], .16, [0, -25.6, -3, 51.2, 25.6, 2],
                    shared_point_encoder=True, generated_pooling='weighted_max', include_foreground=True,
                    quality_config=dict(ENABLED=True, TARGET_TYPE='gaussian', TARGET_SIGMA_M=.5)).train(training)
                initial_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
                batch = batch_with_cloud()
                if not observed:
                    batch['diffusion_lidar_points'] = torch.empty(0, 4)
                torch.manual_seed(505)
                batch = generator(batch)
                features, indices = reader.encode_pillars([batch['points'][:, 1:]], batch['diffusion_groups'])
                loss = features.square().mean() + generator.loss
                if training:
                    loss = loss + reader.get_quality_loss()
                    loss.backward()
                grads = {k: None if v.grad is None else v.grad.detach().clone()
                         for prefix, model in [('generator', generator), ('reader', reader)]
                         for k, v in ((prefix + '.' + name, p) for name, p in model.named_parameters())}
                results.append(dict(state=initial_state, points=batch['points'].detach(), features=features.detach(),
                    indices=indices, loss=loss.detach(), grads=grads, generator_metrics=generator.metrics,
                    reader_metrics=reader.metrics, rng=torch.random.get_rng_state()))
            a, b = results
            self.assertEqual(a['state'].keys(), b['state'].keys())
            for key in a['state']:
                torch.testing.assert_close(a['state'][key], b['state'][key], rtol=0, atol=0)
            for key in ['points', 'features', 'indices', 'loss', 'rng']:
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            self.assertEqual(a['generator_metrics'], b['generator_metrics'])
            self.assertEqual(a['reader_metrics'], b['reader_metrics'])
            for key in a['grads']:
                self.assertEqual(a['grads'][key] is None, b['grads'][key] is None, key)
                if a['grads'][key] is not None:
                    torch.testing.assert_close(a['grads'][key], b['grads'][key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
