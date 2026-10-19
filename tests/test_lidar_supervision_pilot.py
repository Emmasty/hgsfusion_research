"""Teacher geometry, conservation, RNG isolation and pilot sample scheduling."""
import copy
import importlib.util
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from diffusion_online.lidar_teacher import local_depth_teacher, cap_support_mass
from test_online_lidar_geometry import OnlineRadarDiffusion, generator_config, synthetic_batch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('pilot_runner_test', ROOT / 'tools/research/supervision_pilot.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class TeacherTests(unittest.TestCase):
    def query(self, depth, uv=(10., 10.), method='gaussian', prior=10.):
        return local_depth_teacher(depth, torch.tensor([uv]), torch.tensor([prior]),
                                   torch.tensor([-3.]), torch.tensor([3.]), method)

    def test_constant_surface_missing_single_support_and_two_surfaces(self):
        depth = torch.zeros(25, 25)
        self.assertFalse(self.query(depth)['valid'].item())
        depth[10, 10] = 10
        self.assertFalse(self.query(depth)['valid'].item())
        depth[8, 8] = depth[12, 12] = 10
        teacher = self.query(depth)
        self.assertTrue(teacher['valid'].item())
        torch.testing.assert_close(teacher['target'], torch.tensor([10.]))
        self.assertEqual(int((teacher['support_weights'] > 0).sum()), 3)
        depth[12, 12] = 20
        self.assertFalse(self.query(depth)['valid'].item())
        depth.fill_(10)
        self.assertFalse(self.query(depth, prior=20)['valid'].item())

    def test_reachable_first_can_recover_behind_unreachable_nearest(self):
        depth = torch.zeros(25, 25)
        depth[10, 10] = 30
        depth[10, 14] = 10
        result = self.query(depth, method='reachable6')
        self.assertTrue(result['valid'].item())
        self.assertEqual(result['target'].item(), 10)
        self.assertEqual(result['support_ids'].item(), 10 * 25 + 14)

    def test_border_clamping_does_not_invent_multiple_supports(self):
        depth = torch.zeros(8, 8)
        depth[0, 0] = 10
        self.assertFalse(self.query(depth, uv=(0., 0.))['valid'].item())
        depth[0, 1] = depth[1, 0] = 10
        result = self.query(depth, uv=(0., 0.))
        self.assertTrue(result['valid'].item())
        ids = result['support_ids'][result['support_weights'] > 0]
        self.assertEqual(len(ids.unique()), 3)

    def test_inverse_depth_affine_plane_is_exact_for_symmetric_support(self):
        depth = torch.zeros(25, 25)
        for u,v in [(8, 8), (12, 8), (8, 12), (12, 12)]:
            depth[v, u] = 1 / (.1 + .0005 * (u - 10) + .0008 * (v - 10))
        result = self.query(depth)
        self.assertTrue(result['valid'].item())
        torch.testing.assert_close(result['target'], torch.tensor([10.]), atol=1e-5, rtol=0)

    def test_support_mass_conserves_shared_measurements_and_direct_priority(self):
        quality = torch.tensor([.8, .6, .9, .4])
        ids = torch.tensor([[1, 2], [1, 3], [2, 3], [4, 5]])
        mixture = torch.tensor([[.5, .5], [.25, .75], [.7, .3], [.5, .5]])
        valid = torch.tensor([True, True, True, False])
        direct_ids, direct = torch.tensor([1, 2]), torch.tensor([1., .2])
        weight, stats = cap_support_mass(quality, ids, mixture, valid, direct_ids, direct)
        self.assertEqual(weight[0].item(), 0)
        self.assertEqual(weight[1].item(), 0)
        self.assertEqual(weight[3].item(), 0)
        loads = torch.zeros(6).scatter_add_(0, direct_ids, direct)
        loads.scatter_add_(0, ids.reshape(-1), (mixture * weight[:, None]).reshape(-1))
        self.assertLessEqual(loads.max().item(), 1.000001)
        self.assertGreater(weight[2].item(), 0)
        self.assertEqual(stats['positive_queries'], 1)
        self.assertLess(stats['effective_mass'], stats['raw_mass'])

    def test_low_quality_keeps_small_absolute_mass(self):
        ids = torch.tensor([[1], [2]])
        weight, _ = cap_support_mass(torch.tensor([.01, .02]), ids, torch.ones(2, 1),
                                     torch.ones(2, dtype=torch.bool))
        self.assertAlmostEqual(float(weight.sum() / 2), .015, places=6)


class PilotIntegrationTests(unittest.TestCase):
    def test_joint_evaluation_keeps_mode_filename_when_aggregating_classes(self):
        class FakeDataset:
            sample_id_list = ['00001']
            kitti_infos = [{'annos':{'name':np.array(['Car'])}}]
            def __len__(self):
                return 1
            def generate_prediction_dicts(self, batch, predictions, names):
                return [{'frame_id':'00001'}]
        class FakeModel:
            def eval(self):
                pass
            def __call__(self, batch):
                return [{}], {'gt':1}
        config = SimpleNamespace(CLASS_NAMES=['Car', 'Pedestrian', 'Cyclist'])
        args = SimpleNamespace(stage='joint', no_image_ablation=True, skip_ap=True)
        fake_models = SimpleNamespace(load_data_to_gpu=lambda batch:None)
        counts = {name:dict(predictions=2, ground_truth=1, matched=1,
                           unmatched_predictions=1, unmatched_ground_truth=0)
                  for name in config.CLASS_NAMES}
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {'pcdet.models':fake_models}), \
                mock.patch.object(pilot, 'geometry_rows', return_value=np.empty((0, 17))), \
                mock.patch.object(pilot, 'detection_counts', return_value=counts):
            path = Path(directory)
            pilot.evaluate(FakeModel(), SimpleNamespace(),
                [dict(frame_id=['00001'], gt_boxes=torch.zeros(1, 1, 8))], FakeDataset(),
                config, args, path, 0, 1, mock.Mock())
            self.assertTrue((path / 'normal_summary.json').is_file())
            self.assertTrue((path / 'normal_geometry.npz').is_file())
            self.assertFalse((path / 'Cyclist_summary.json').exists())

    def test_weak_teacher_preserves_candidates_and_original_noise_draws(self):
        config = generator_config(TRAIN_CONDITION_ENCODER=True, PILOT_RNG_ISOLATION=True,
                                  IMAGE_DROPOUT=.3)
        baseline = OnlineRadarDiffusion(config, [0, -25.6, -3, 51.2, 25.6, 2]).train()
        variant = OnlineRadarDiffusion(generator_config(**dict(config, WEAK_TEACHER='gaussian')),
                                      [0, -25.6, -3, 51.2, 25.6, 2]).train()
        variant.load_state_dict(baseline.state_dict(), strict=True)
        self.assertEqual(set(baseline.state_dict()), set(variant.state_dict()))
        baseline.collect_pilot_diagnostics = variant.collect_pilot_diagnostics = True
        baseline.supervision_step = variant.supervision_step = 100
        batch = synthetic_batch()
        batch['diffusion_depth_map'].zero_()
        batch['diffusion_depth_map'][:, 1::6, 1::4] = 8.5
        a = baseline(copy.deepcopy(batch))
        torch.rand(777)  # Global consumption must not affect candidate/original streams.
        b = variant(copy.deepcopy(batch))
        torch.testing.assert_close(a['points'], b['points'], rtol=0, atol=0)
        for name in ['diffusion_noise_loss_raw', 'diffusion_depth_loss_raw', 'diffusion_lidar_matched']:
            self.assertEqual(baseline.metrics[name], variant.metrics[name], name)
        self.assertGreater(variant.metrics['diffusion_weak_matched'], 0)
        self.assertGreater(variant.metrics['diffusion_weak_effective_mass'], 0)
        variant.loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in variant.parameters() if p.requires_grad))
        variant.eval()
        batch.pop('diffusion_depth_map')
        with torch.no_grad():
            no_lidar = variant(copy.deepcopy(batch))['points']
            batch['diffusion_depth_map'] = object()
            poisoned = variant(batch)['points']
        torch.testing.assert_close(no_lidar, poisoned, rtol=0, atol=0)

    def test_missing_supervision_produces_backward_for_all_trainable_tensors(self):
        model = OnlineRadarDiffusion(generator_config(TRAIN_CONDITION_ENCODER=True,
            WEAK_TEACHER='gaussian'), [0, -25.6, -3, 51.2, 25.6, 2]).train()
        batch = synthetic_batch()
        batch['points'] = batch['points'][:0]
        model(batch)
        self.assertEqual(float(model.loss), 0.)
        model.loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters() if p.requires_grad))

    def test_seeded_samples_and_epoch_sampler(self):
        class RandomData:
            def __len__(self):
                return 7
            def __getitem__(self, index):
                return dict(value=(index, random.random(), np.random.random(), torch.rand(()).item()))
        data = pilot.SeededDataset(RandomData(), 123)
        before = torch.get_rng_state().clone()
        a = data[(3, 0)]
        torch.testing.assert_close(before, torch.get_rng_state())
        random.random(); np.random.random(); torch.rand(100)
        self.assertEqual(a, data[(3, 0)])
        self.assertNotEqual(a, data[(3, 1)])
        left = list(pilot.EpochSampler(7, 123, 0, 2, True))
        right = list(pilot.EpochSampler(7, 123, 1, 2, True))
        self.assertEqual(set(i for i,e in left + right), set(range(7)))
        val_left = list(pilot.EpochSampler(7, 123, 0, 2, False))
        val_right = list(pilot.EpochSampler(7, 123, 1, 2, False))
        self.assertEqual(len(val_left) + len(val_right), 7)
        self.assertFalse(set(val_left) & set(val_right))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
