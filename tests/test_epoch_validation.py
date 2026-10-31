"""CPU training/validation lifecycle checks, including the real epoch loop."""
import ast
import copy
import json
import numbers
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from train_utils import train_utils
from train_utils.epoch_eval import EpochEvaluator


def scalar_writer():
    tree = ast.parse((ROOT / 'tools/test.py').read_text())
    method = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'add_scalar_dict')
    namespace = dict(torch=torch, np=np, numbers=numbers)
    exec(compile(ast.Module(body=[method], type_ignores=[]), 'tools/test.py', 'exec'), namespace)
    return namespace['add_scalar_dict']


class EpochValidationTests(unittest.TestCase):
    def run_loop(self, directory, start=0, total=25, first=15, interval=1, rank=0):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        events = []
        scheduler = mock.Mock()
        def train_epoch(model, optimizer, *args, **kwargs):
            model.train()
            events.append(('train', kwargs['cur_epoch'] + 1))
            return kwargs['accumulated_iter'] + 1
        def evaluate(model, epoch, iteration):
            if rank == 0:
                # Validation is allowed even when the ordinary save interval
                # would have skipped this epoch. The complete file exists first.
                state = torch.load(Path(directory) / f'checkpoint_epoch_{epoch}.pth')
                self.assertEqual(state['epoch'], epoch)
                self.assertEqual(state['it'], iteration)
            events.append(('eval', epoch))
        with mock.patch.object(train_utils, 'train_one_epoch', side_effect=train_epoch):
            train_utils.train_model(model, optimizer, [None], mock.Mock(), scheduler,
                optim_cfg=EasyDict(), start_epoch=start, total_epochs=total, start_iter=start,
                rank=rank, tb_log=None, ckpt_save_dir=Path(directory),
                cfg=EasyDict(), logger=mock.Mock(), ckpt_save_interval=10,
                epoch_evaluator=evaluate, eval_start_epoch=first, eval_interval=interval)
        return events

    def test_epochs_15_through_25_validate_immediately_after_saving(self):
        with tempfile.TemporaryDirectory() as directory:
            events = self.run_loop(directory)
        expected = []
        for epoch in range(1, 26):
            expected.append(('train', epoch))
            if epoch >= 15:
                expected.append(('eval', epoch))
        self.assertEqual(events, expected)

    def test_resume_interval_short_run_and_legacy_opt_out(self):
        cases = [(14, 17, 15, 1, [15, 16, 17]), (23, 25, 15, 1, [24, 25]),
                 (0, 20, 15, 2, [15, 17, 19]), (0, 3, 15, 1, []), (0, 3, 0, 1, [])]
        for start, total, first, interval, expected in cases:
            with self.subTest(start=start, first=first, interval=interval), tempfile.TemporaryDirectory() as directory:
                events = self.run_loop(directory, start, total, first, interval)
            self.assertEqual([epoch for kind, epoch in events if kind == 'eval'], expected)

    def test_nonzero_rank_evaluates_same_epochs_without_saving(self):
        with tempfile.TemporaryDirectory() as directory:
            events = self.run_loop(directory, start=14, total=16, rank=1)
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(events, [('train', 15), ('eval', 15), ('train', 16), ('eval', 16)])

    def evaluator(self, directory, evaluate, rank=0, distributed=False, writer=None):
        cfg = EasyDict(LOCAL_RANK=rank, CLASS_NAMES=['Car'], DATA_CONFIG=dict(DATA_SPLIT=dict(test='val')))
        factory = mock.Mock(return_value=(None, [None], None))
        instance = EpochEvaluator(cfg, SimpleNamespace(batch_size=1, workers=0), directory,
            mock.Mock(), distributed, writer, factory, evaluate, scalar_writer())
        return instance, factory

    def test_lazy_loader_rng_modes_metrics_and_tensorboard_are_preserved(self):
        model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Dropout())
        model.train()
        model[1].eval()  # frozen/eval submodule must not be switched to train
        def evaluate(cfg, args, current, loader, epoch, logger, **kwargs):
            self.assertIs(current, model)
            self.assertFalse(current.training)
            self.assertFalse(torch.is_grad_enabled())
            random.random()
            np.random.rand()
            torch.rand(3)
            return {'area': {'Car': np.float32(51.)}, 'recall': torch.tensor(.7)}
        with tempfile.TemporaryDirectory() as directory:
            writer = mock.Mock()
            evaluator, factory = self.evaluator(directory, evaluate, writer=writer)
            random.seed(111)
            np.random.seed(222)
            torch.manual_seed(333)
            states = random.getstate(), copy.deepcopy(np.random.get_state()), torch.get_rng_state().clone()
            evaluator(model, 15, 100)
            evaluator(model, 16, 110)
            self.assertEqual(factory.call_count, 1)
            self.assertFalse(factory.call_args.kwargs['training'])
            self.assertEqual(random.getstate(), states[0])
            np.testing.assert_array_equal(np.random.get_state()[1], states[1][1])
            torch.testing.assert_close(torch.get_rng_state(), states[2], rtol=0, atol=0)
            self.assertTrue(model.training)
            self.assertFalse(model[1].training)
            output = Path(directory) / 'eval/eval_with_train'
            self.assertEqual((output / 'eval_list_val.txt').read_text(), '15\n16\n')
            self.assertEqual(json.loads((output / 'epoch_15/val/metrics.json').read_text())['area']['Car'], 51.)
            writer.add_scalar.assert_any_call('val/area/Car', 51., 15)
            self.assertEqual(writer.flush.call_count, 2)

    def test_model_and_rng_restore_even_when_validation_raises(self):
        model = torch.nn.Linear(1, 1).train()
        state = torch.get_rng_state().clone()
        def evaluate(*args, **kwargs):
            torch.rand(2)
            raise RuntimeError('evaluation failed')
        with tempfile.TemporaryDirectory() as directory:
            evaluator, _ = self.evaluator(directory, evaluate)
            with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
                evaluator(model, 15, 100)
            self.assertFalse((Path(directory) / 'eval/eval_with_train/eval_list_val.txt').exists())
        self.assertTrue(model.training)
        torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)

    def test_cpu_validation_never_initializes_a_visible_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator, _ = self.evaluator(directory, lambda *args, **kwargs: {})
            with mock.patch.object(torch.cuda, 'current_device', side_effect=AssertionError('CPU check touched GPU')), \
                 mock.patch.object(torch.cuda, 'empty_cache', side_effect=AssertionError('CPU check touched GPU')):
                evaluator(torch.nn.Linear(1, 1), 15, 100)

    def test_distributed_barriers_surround_eval_and_only_rank_zero_writes(self):
        for rank in (0, 1):
            events = []
            def evaluate(*args, **kwargs):
                events.append('eval')
                self.assertTrue(kwargs['dist_test'])
                return {'AP': 1.} if rank == 0 else {}
            with self.subTest(rank=rank), tempfile.TemporaryDirectory() as directory:
                evaluator, _ = self.evaluator(directory, evaluate, rank, distributed=True)
                with mock.patch.object(torch.distributed, 'barrier', side_effect=lambda: events.append('barrier')):
                    evaluator(torch.nn.Linear(1, 1), 15, 100)
                self.assertEqual(events, ['barrier', 'eval', 'barrier'])
                result = Path(directory) / 'eval/eval_with_train/epoch_15/val/metrics.json'
                self.assertEqual(result.exists(), rank == 0)

    def test_cli_defaults_and_research_entry_enable_inline_validation(self):
        path = ROOT / 'tools/train.py'
        tree = ast.parse(path.read_text())
        parse = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_config')
        import argparse
        namespace = dict(argparse=argparse, os=__import__('os'), Path=Path,
            cfg=EasyDict(OPTIMIZATION=dict(USE_AMP=False)),
            cfg_from_yaml_file=lambda *args: None)
        exec(compile(ast.Module(body=[parse], type_ignores=[]), str(path), 'exec'), namespace)
        with mock.patch.object(sys, 'argv', ['train.py']):
            args, _ = namespace['parse_config']()
        self.assertEqual((args.eval_start_epoch, args.eval_interval), (15, 1))
        script = (ROOT / 'tools/research/run_s1_quality_full.sh').read_text()
        self.assertIn('--eval_start_epoch 15 --eval_interval 1', script)
        # Inline mode returns before the legacy repeat-evaluation block.
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        early = next(n for n in main.body if isinstance(n, ast.If) and
                     ast.unparse(n.test) == 'epoch_evaluator is not None')
        self.assertTrue(any(isinstance(n, ast.Return) for n in early.body))


if __name__ == '__main__':
    unittest.main()
