"""CPU checks for RSC Gate, historical checkpoints and occupancy integration."""
import ast
import copy
import io
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from easydict import EasyDict

from test_online_lidar_geometry import load_module
from test_amp_scaler_lifecycle import TrackingScaler, train_utils
from pcdet.config import cfg_from_yaml_file
from pcdet.utils.metric_utils import scalar_metrics_to_python

ROOT = Path(__file__).resolve().parents[1]
DSM_PATH = 'pcdet/models/backbones_3d/vfe/radar_occupancy_2d_v2.py'
RadarSupportedConsensusGate = load_module('consistency_dsm_test',
    'pcdet/models/backbones_3d/vfe/radar_supported_consensus_gate.py').RadarSupportedConsensusGate
BasicBlock2D = load_module('consistency_basic_block_test',
    'pcdet/models/model_utils/basic_block_2d.py').BasicBlock2D


def occupancy_class(source):
    # Run actual Python classes, avoiding imports of unrelated CUDA extensions.
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    namespace = dict(torch=torch, nn=nn, np=np, F=F, BasicBlock2D=BasicBlock2D,
                     RadarSupportedConsensusGate=RadarSupportedConsensusGate,
                     scalar_metrics_to_python=scalar_metrics_to_python)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), DSM_PATH, 'exec'), namespace)
    return namespace['RadarOccupancy2DV2']


Occupancy = occupancy_class((ROOT / DSM_PATH).read_text())
BOUNDS = np.array([0., -3., -2., 8., 3., 2.], dtype=np.float32)


def config(enabled=True):
    return EasyDict(RADAR_INPUT_CHANNELS=128, IMAGE_INPUT_CHANNELS=128, USE_ASPP=True,
        MAP_TO_BEV=EasyDict(NUM_BEV_FEATURES=128,
            ARGS=EasyDict(kernel_size=1, stride=1, bias=False)),
        RSC_GATE=EasyDict(ENABLED=enabled, LOG_INTERVAL=1))


def make_points(rows):
    # Each row is batch, X, Y, Z, raw flag, virtual flag.
    points = torch.zeros(len(rows), 18)
    if rows:
        values = torch.tensor(rows, dtype=torch.float32)
        points[:, :4] = values[:, :4]
        points[:, -2:] = values[:, -2:]
    return points


def batch():
    return dict(voxel_features=torch.randn(2, 128, 4, 6, 8, requires_grad=True),
        pillar_features_scattered=torch.randn(2, 128, 6, 8, requires_grad=True),
        points=make_points([[0, 3, 0, 0, 1, 1], [1, 5, 1, 0, 1, 1]]),
        gt_boxes=torch.tensor([[[3., 0., 0., 4., 2., 1., .4, 1.]],
                               [[5., 1., 0., 2., 2., 1., 0., 2.]]]))


class RadarSupportedConsensusGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_signed_consensus_truth_table_bounds_and_gradients(self):
        radar = torch.tensor([.9, .1, .9, .9, .5], requires_grad=True)
        image = torch.tensor([.9, .1, .1, .4, .5], requires_grad=True)
        score = RadarSupportedConsensusGate.signed_consensus(radar, image)
        torch.testing.assert_close(score, torch.tensor([.64, -.64, 0., 0., 0.]))
        score.sum().backward()
        torch.testing.assert_close(radar.grad, torch.tensor([1.6, 1.6, 0., 0., 0.]))
        torch.testing.assert_close(image.grad, radar.grad)
        value = RadarSupportedConsensusGate.signed_consensus(torch.rand(10000), torch.rand(10000))
        self.assertLessEqual(float(value.abs().max()), 1.)

    def test_support_excludes_generated_copies_invalid_and_other_frames(self):
        module = RadarSupportedConsensusGate(128, BOUNDS, {'SUPPORT_KERNEL': 1})
        reference = torch.zeros(2, 1, 6, 8)
        points = make_points([[0, 3.2, .2, 0, 1, 1], [0, 3.2, .2, 0, 1, 1],
            [0, 6.2, .2, 0, 0, 1], [0, 5.2, .2, 0, 0, 0],
            [0, 8., 0, 0, 1, 1], [0, -.01, 0, 0, 1, 1],
            [0, 1., 0, 2, 1, 1], [0, float('nan'), 0, 0, 1, 1],
            [-1, 1, 0, 0, 1, 1], [.5, 1, 0, 0, 1, 1],
            [1, 7.99, 2.99, 1.99, 1, 1]])
        expected = torch.full_like(reference, .25)
        expected[0, 0, 3, 3] = 1
        expected[1, 0, 5, 7] = 1
        torch.testing.assert_close(module.observation_support(points, reference), expected)
        empty = module.observation_support(points[:0], reference)
        torch.testing.assert_close(empty, torch.full_like(reference, .25))
        # Point coordinates already include data augmentation, just like BEV.
        points[0, 2] = -1.2
        support = module.observation_support(points[:1], reference)
        self.assertEqual(float(support[0, 0, 1, 3]), 1.)

    def test_local_support_is_binary_and_spatially_bounded(self):
        module = RadarSupportedConsensusGate(128, [0, 0, -1, 13, 11, 1], {})
        points = make_points([[0, 6.5, 5.5, 0, 1, 1]])
        support = module.observation_support(points.repeat(10, 1), torch.zeros(1, 1, 11, 13))
        self.assertEqual(int((support == 1).sum()), 25)
        self.assertEqual(float(support.min()), .25)

    def test_head_rng_initialization_progress_and_checkpoint_roundtrip(self):
        torch.manual_seed(93)
        rng = torch.get_rng_state().clone()
        module = RadarSupportedConsensusGate(128, BOUNDS, {})
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(sum(p.numel() for p in module.image_head.parameters()), 4545)
        image = torch.randn(1, 128, 6, 8)
        radar = torch.rand(1, 1, 6, 8)
        points = make_points([[0, 3, 0, 0, 1, 1]])
        old_gate, probability = module(image, radar, points)
        torch.testing.assert_close(old_gate, radar, rtol=0, atol=0)
        torch.testing.assert_close(probability, torch.full_like(probability, .5))
        for epoch, expected in [(0, 0), (2, 0), (3.5, .5), (5, 1), (25, 1)]:
            module.set_training_progress(epoch)
            self.assertEqual(float(module.blend), expected)
        with torch.no_grad():
            module.image_head[-1].weight.normal_(std=.1)
        module.set_training_progress(3.5)
        module.eval()
        expected = module(image, radar, points)
        saved = io.BytesIO()
        torch.save(module.state_dict(), saved)
        saved.seek(0)
        restored = RadarSupportedConsensusGate(128, BOUNDS, {}).eval()
        restored.load_state_dict(torch.load(saved))
        self.assertEqual(float(restored.blend), .5)
        for a, b in zip(expected, restored(image, radar, points)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        restored.set_training_progress(5)
        gate, _ = restored(image, radar, points)
        self.assertGreaterEqual(float(gate.min()), .75 - 1e-6)
        self.assertLessEqual(float(gate.max()), 1.25 + 1e-6)

    def test_disabled_and_warmup_paths_keep_old_initialization_and_features(self):
        old_source = subprocess.check_output(['git', 'show',
            '8de759e8fdd7fa14c2ee6e3845c61b3c77638df0:' + DSM_PATH], cwd=ROOT, text=True)
        OldOccupancy = occupancy_class(old_source)
        models, next_random = [], []
        for cls, enabled in [(OldOccupancy, False), (Occupancy, False), (Occupancy, True)]:
            torch.manual_seed(51)
            models.append(cls(config(enabled), BOUNDS, [1., 1., 1.]).eval())
            next_random.append(torch.rand(4))
        old_keys = models[0].state_dict().keys()
        self.assertEqual(old_keys, models[1].state_dict().keys())
        for model, values in zip(models[1:], next_random[1:]):
            torch.testing.assert_close(values, next_random[0], rtol=0, atol=0)
            for key in old_keys:
                torch.testing.assert_close(model.state_dict()[key], models[0].state_dict()[key], rtol=0, atol=0)
        data = batch()
        outputs = [model(copy.deepcopy(data))['spatial_features'] for model in models]
        for actual in outputs[1:]:
            torch.testing.assert_close(actual, outputs[0], rtol=0, atol=0)
        incompat = models[2].load_state_dict(models[0].state_dict(), strict=False)
        self.assertFalse(incompat.unexpected_keys)
        self.assertTrue(all('consistency_dsm.' in key for key in incompat.missing_keys))

    def test_joint_loss_reuses_target_and_trains_both_heads_and_inputs(self):
        module = Occupancy(config(), BOUNDS, [1., 1., 1.]).train()
        module.consistency_dsm.set_training_progress(5)
        # Move beyond neutral initialization to exercise image-input gradients.
        nn.init.normal_(module.consistency_dsm.image_head[-1].weight, std=.1)
        data = batch()
        seen = []
        original_loss = module.occ_loss

        class Capture(nn.Module):
            def forward(self, preds, labels):
                value = original_loss(preds, labels)
                seen.append((labels, value))
                return value

        module.occ_loss = Capture()
        output = module(data)['spatial_features']
        loss = module.get_loss()
        self.assertEqual(len(seen), 2)
        self.assertIs(seen[0][0], seen[1][0])
        torch.testing.assert_close(loss, seen[0][1] + .25 * seen[1][1], rtol=0, atol=0)
        (output.square().mean() + loss).backward()
        for branch in [module.pred_occupancy, module.consistency_dsm.image_head]:
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in branch.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in branch.parameters()), 0)
        for key in ['voxel_features', 'pillar_features_scattered']:
            self.assertGreater(float(data[key].grad.abs().sum()), 0)
        self.assertIn('dsm_gate_foreground_mean', module.metrics)
        self.assertTrue(all(isinstance(value, float) for value in module.metrics.values()))
        module.eval()
        inference = batch()
        inference.pop('gt_boxes')
        module(inference)  # No GT or teacher needed for inference.
        self.assertFalse(module.metrics)

    def test_empty_and_degenerate_gt_have_finite_background_loss(self):
        module = Occupancy(config(), BOUNDS, [1., 1., 1.]).train()
        for shape in [(2, 0, 8), (2, 1, 8)]:
            data = batch()
            data['gt_boxes'] = torch.zeros(shape)
            module(data)
            loss = module.get_loss()
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            module.zero_grad(set_to_none=True)

    def test_training_loop_updates_schedule_and_saved_eval_gate(self):
        model = nn.Linear(1, 1)
        dsm = RadarSupportedConsensusGate(128, BOUNDS, {})
        # Register it so actual checkpoint_state includes the blend buffer.
        model.add_module('dsm', dsm)
        model.fusion_vfe = SimpleNamespace(radar_occupancy=SimpleNamespace(
            rsc_gate_enabled=True, rsc_gate=dsm))
        seen = []

        def model_func(model, batch):
            seen.append(float(dsm.blend))
            return model(torch.ones(1, 1)).square().mean(), {}, {}

        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        with tempfile.TemporaryDirectory() as directory:
            train_utils.train_model(model, optimizer,
                [{'batch_size': 1}, {'batch_size': 1}], model_func, mock.Mock(),
                EasyDict(GRAD_NORM_CLIP=10), start_epoch=0, total_epochs=5,
                start_iter=0, rank=0, tb_log=None, ckpt_save_dir=Path(directory),
                cfg=EasyDict(), logger=mock.Mock(), ckpt_save_time_interval=1e9,
                scaler=TrackingScaler(enabled=False))
            expected = [0, 0, 0, 0, 1/6, 1/3, .5, 2/3, 5/6, 1]
            torch.testing.assert_close(torch.tensor(seen), torch.tensor(expected))
            state = torch.load(Path(directory) / 'checkpoint_epoch_5.pth')['model_state']
            self.assertEqual(float(state['dsm.blend']), 1.)
            # Resume with the same epoch/iteration uses elapsed epochs rather
            # than restarting warmup, even with a newly constructed module.
            dsm.set_training_progress(0)
            seen.clear()
            train_utils.train_model(model, optimizer,
                [{'batch_size': 1}, {'batch_size': 1}], model_func, mock.Mock(),
                EasyDict(GRAD_NORM_CLIP=10), start_epoch=5, total_epochs=6,
                start_iter=10, rank=0, tb_log=None, ckpt_save_dir=Path(directory),
                cfg=EasyDict(), logger=mock.Mock(), ckpt_save_time_interval=1e9,
                scaler=TrackingScaler(enabled=False))
            self.assertEqual(seen, [1., 1.])

    def test_legacy_config_and_checkpoint_keep_identical_gate_and_keys(self):
        canonical_cfg = config()
        legacy_cfg = copy.deepcopy(canonical_cfg)
        legacy_cfg.CONSISTENCY_DSM = legacy_cfg.pop('RSC_GATE')
        torch.manual_seed(91)
        old = Occupancy(legacy_cfg, BOUNDS, [1., 1., 1.]).eval()
        old.consistency_dsm.set_training_progress(3.5)
        with torch.no_grad():
            old.consistency_dsm.image_head[-1].weight.normal_(std=.1)
        current = Occupancy(canonical_cfg, BOUNDS, [1., 1., 1.]).eval()
        current.load_state_dict(old.state_dict(), strict=True)
        self.assertIs(current.rsc_gate, current.consistency_dsm)
        self.assertEqual(type(current.rsc_gate).__name__, 'RadarSupportedConsensusGate')
        self.assertTrue(any(k.startswith('consistency_dsm.') for k in current.state_dict()))
        self.assertFalse(any(k.startswith('rsc_gate.') for k in current.state_dict()))
        data = batch()
        torch.testing.assert_close(old(copy.deepcopy(data))['spatial_features'],
                                   current(copy.deepcopy(data))['spatial_features'], rtol=0, atol=0)
        mixed = copy.deepcopy(canonical_cfg)
        mixed.CONSISTENCY_DSM = copy.deepcopy(mixed.RSC_GATE)
        with self.assertRaisesRegex(ValueError, 'not both'):
            Occupancy(mixed, BOUNDS, [1., 1., 1.])

    def test_renamed_gate_matches_historical_implementation_outputs_and_gradients(self):
        source = subprocess.check_output(['git', 'show',
            '85ae588:pcdet/models/backbones_3d/vfe/consistency_dsm.py'], cwd=ROOT, text=True)
        namespace = {}
        exec(compile(source, '<historical consistency gate>', 'exec'), namespace)
        old = namespace['ConsistencyDSM'](128, BOUNDS, {})
        with torch.no_grad():
            old.image_head[-1].weight.normal_(std=.1)
        old.set_training_progress(3.5)
        current = RadarSupportedConsensusGate(128, BOUNDS, {})
        current.load_state_dict(old.state_dict(), strict=True)
        image, radar = torch.randn(1, 128, 6, 8), torch.rand(1, 1, 6, 8)
        points = make_points([[0, 3, 0, 0, 1, 1]])
        results = []
        for model in (old, current):
            x, r = image.clone().requires_grad_(), radar.clone().requires_grad_()
            gate, probability = model(x, r, points)
            (gate.square().mean() + probability.square().mean()).backward()
            results.append((gate, probability, x.grad, r.grad,
                            {name: p.grad for name, p in model.named_parameters()}))
        for a, b in zip(results[0][:4], results[1][:4]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for name, gradient in results[0][4].items():
            torch.testing.assert_close(gradient, results[1][4][name], rtol=0, atol=0)

    def test_current_recipe_declares_gate_input_routing_and_shared_steps(self):
        old = cfg_from_yaml_file(str(ROOT / 'output/cfgs/hgsfusion/hgsfusion_vod_state_point_set_diffusion/state_xyz_full_20261101-153019/hgsfusion_vod_state_point_set_diffusion.yaml'), EasyDict())
        new = cfg_from_yaml_file(str(ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml'), EasyDict())
        scheme = new.MODEL.FusionVFE.RadarOccupancy.pop('RSC_GATE')
        old.DATA_CONFIG.USE_VIRTUAL_POINTS = False
        old.DATA_CONFIG.ONLINE_FOREGROUND_FROM_RHGM = False
        online = old.MODEL.FusionVFE.OnlineDiffusion
        online.pop('STEPS_TRAIN')
        online.pop('STEPS_EVAL')
        online.STEPS = 4
        self.assertEqual(new, old)
        self.assertTrue(scheme.ENABLED)
        self.assertEqual(scheme.ALPHA, .25)


if __name__ == '__main__':
    unittest.main()
