"""The production optimizer must include parent-owned and shared parameters."""
import copy
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from train_utils.optimization import build_optimizer, build_scheduler
from train_utils.optimization.fastai_optim import bn_types
from diffusion_online.image_cross_attention import LocalImageDepthDenoiser


def config(name='adam_onecycle'):
    return EasyDict(OPTIMIZER=name, LR=.001, WEIGHT_DECAY=.01,
        MOMS=[.95, .85], DIV_FACTOR=10, PCT_START=.4,
        DECAY_STEP_LIST=[35, 45], LR_DECAY=.1, LR_CLIP=1e-7, LR_WARMUP=False)


class OptimizerCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_parent_parameters_are_unique_and_adam_updates_attention_gain_and_embedding(self):
        for name in ('adam_onecycle', 'adam_cosineanneal'):
            with self.subTest(name=name):
                model = LocalImageDepthDenoiser([8], hidden_dim=16, num_heads=4)
                optimizer = build_optimizer(model, config(name))
                params = [p for group in optimizer.param_groups for p in group['params']]
                self.assertEqual(len(params), len({id(p) for p in params}))
                self.assertEqual({id(p) for p in params}, {id(p) for p in model.parameters()})
                before = {key:p.detach().clone() for key,p in model.named_parameters()}
                context = model.prepare_image_context([torch.randn(8, 12, 16)],
                    torch.tensor([[30., 20.], [35., 25.]]), (48, 64), (48, 64), torch.ones(2))
                prediction = model(torch.tensor([.1, -.2]), torch.tensor([.2, .8]),
                                   torch.randn(2, 65), context)
                prediction.square().mean().backward()
                optimizer.step()
                for key in ('level_embedding', 'image_gain'):
                    self.assertFalse(torch.equal(before[key], getattr(model, key)))
                    self.assertIn(getattr(model, key), optimizer.state)

    def test_nested_shared_and_frozen_parent_parameters_do_not_break_bn_groups(self):
        parent = nn.Module()
        parent.scale = nn.Parameter(torch.tensor(1.))
        parent.frozen = nn.Parameter(torch.tensor(2.), requires_grad=False)
        parent.linear = nn.Linear(3, 3)
        parent.alias = parent.linear
        parent.bn = nn.BatchNorm1d(3)
        model = nn.Sequential(parent)
        optimizer = build_optimizer(model, config())
        ids = [[id(p) for p in group['params']] for group in optimizer.param_groups]
        self.assertEqual(len(ids), 2)
        self.assertIn(id(parent.scale), ids[0])
        self.assertNotIn(id(parent.frozen), ids[0] + ids[1])
        self.assertEqual(set(ids[1]), {id(p) for p in parent.bn.parameters()})
        self.assertEqual(len(ids[0] + ids[1]), len(set(ids[0] + ids[1])))
        self.assertEqual(set(ids[0] + ids[1]), {id(p) for p in model.parameters() if p.requires_grad})

    def test_leaf_only_models_keep_legacy_parameter_order_and_optimizer_resume(self):
        model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 2))
        def leaves(module):
            return sum((leaves(child) for child in module.children()), []) if list(module.children()) else [module]
        expected = [[], []]
        for leaf in leaves(model):
            expected[isinstance(leaf, bn_types)].extend(id(p) for p in leaf.parameters() if p.requires_grad)
        optimizer = build_optimizer(model, config())
        self.assertEqual([[id(p) for p in group['params']] for group in optimizer.param_groups], expected)
        scheduler, _ = build_scheduler(optimizer, 10, 25, -1, config())
        scheduler.step(0)
        self.assertAlmostEqual(optimizer.lr, .0001)
        model(torch.randn(3, 3)).square().mean().backward()
        optimizer.step()
        state = copy.deepcopy(optimizer.state_dict())
        restored = build_optimizer(model, config())
        restored.load_state_dict(state)
        for param in model.parameters():
            torch.testing.assert_close(optimizer.state[param]['exp_avg'], restored.state[param]['exp_avg'])


if __name__ == '__main__':
    unittest.main()
