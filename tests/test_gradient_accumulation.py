"""Numerical, AMP lifecycle, scheduler and checkpoint tests for accumulation."""
from contextlib import contextmanager, nullcontext
import copy
from datetime import timedelta
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn
from easydict import EasyDict
from test_amp_scaler_lifecycle import CheckpointModel, TrackingScaler, train_utils
from test_optimizer_parameter_coverage import build_optimizer, config as optimizer_config
from train_utils.optimization import build_scheduler

ROOT = Path(__file__).resolve().parents[1]


def batches(count=5):
    return [dict(batch_size=1, input=torch.tensor([[float(i + 1)]]), target=torch.tensor([[.2 * i]]))
            for i in range(count)]


def loss_fn(model, batch):
    return (model(batch['input']) - batch['target']).square().mean(), {}, {}


class CountingScaler(TrackingScaler):
    def __init__(self):
        super().__init__()
        self.scales = []
        self.unscales = 0

    def scale(self, loss):
        self.scales.append(self.value)
        return loss

    def unscale_(self, optimizer):
        self.unscales += 1


class NoSyncModel(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.module = inner
        self.active = False
        self.forward_states, self.backward_states = [], []
        inner.weight.register_hook(lambda grad: self.backward_states.append(self.active))

    @contextmanager
    def no_sync(self):
        self.active = True
        try:
            yield
        finally:
            self.active = False

    def forward(self, value):
        self.forward_states.append(self.active)
        return self.module(value)


def one_epoch(model, loader, optimizer, scaler, steps=2, start=0, scheduler=None, model_func=loss_fn):
    with mock.patch.object(torch.cuda, 'is_available', return_value=False), \
            mock.patch.object(torch.cuda.amp, 'autocast', side_effect=lambda **kw: nullcontext()):
        return train_utils.train_one_epoch(model, optimizer, loader, model_func,
            scheduler or mock.Mock(), accumulated_iter=start,
            optim_cfg=EasyDict(GRAD_NORM_CLIP=1e9), rank=1, tbar=mock.Mock(),
            total_it_each_epoch=len(loader), dataloader_iter=iter(loader), cur_epoch=0,
            use_amp=True, accumulation_steps=steps, scaler=scaler)


def ddp_worker(rank, directory):
    torch.set_num_threads(1)
    import torch.distributed as dist
    dist.init_process_group('gloo', init_method='file://' + str(Path(directory) / 'init'),
                            rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        torch.manual_seed(73)
        inner = nn.Linear(1, 1)
        model = nn.parallel.DistributedDataParallel(inner, find_unused_parameters=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        loader = batches(4)[2 * rank:2 * rank + 2]
        with mock.patch.object(torch.cuda, 'is_available', return_value=False), \
                mock.patch.object(torch.cuda.amp, 'autocast', side_effect=lambda **kw: nullcontext()):
            train_utils.train_one_epoch(model, optimizer, loader, loss_fn, mock.Mock(),
                accumulated_iter=0, optim_cfg=EasyDict(GRAD_NORM_CLIP=1e9), rank=rank,
                tbar=mock.Mock(), total_it_each_epoch=2, dataloader_iter=iter(loader),
                cur_epoch=0, accumulation_steps=2, scaler=TrackingScaler(enabled=False))
        torch.save(inner.state_dict(), Path(directory) / ('rank%d.pt' % rank))
    finally:
        dist.destroy_process_group()


class AccumulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(73)

    def test_accumulated_updates_match_real_batches_including_short_tail(self):
        actual = nn.Linear(1, 1)
        expected = copy.deepcopy(actual)
        aopt = torch.optim.SGD(actual.parameters(), lr=.01)
        eopt = torch.optim.SGD(expected.parameters(), lr=.01)
        loader = batches()
        for start in range(0, len(loader), 2):
            chunk = loader[start:start + 2]
            eopt.zero_grad()
            loss = (expected(torch.cat([b['input'] for b in chunk])) -
                    torch.cat([b['target'] for b in chunk])).square().mean()
            loss.backward()
            eopt.step()
        scaler, scheduler = CountingScaler(), mock.Mock()
        it = one_epoch(actual, loader, aopt, scaler, scheduler=scheduler)
        for a, b in zip(actual.parameters(), expected.parameters()):
            torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)
        self.assertEqual(it, 5)
        self.assertEqual(actual.optimizer_steps, 3)
        self.assertEqual(actual.successful_optimizer_steps, 3)
        self.assertEqual(scaler.scales, [8., 8., 16., 16., 32.])
        self.assertEqual(scaler.unscales, 3)
        self.assertEqual([call.args[0] for call in scheduler.step.call_args_list], [0, 1, 2])

    def test_no_sync_encloses_forward_and_backward_except_update_boundary(self):
        model = NoSyncModel(nn.Linear(1, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        one_epoch(model, batches(5), optimizer, CountingScaler())
        self.assertEqual(model.forward_states, [True, False, True, False, False])
        self.assertEqual(model.backward_states, model.forward_states)

    def test_scaler_skips_and_teacher_warmup_count_updates_not_microbatches(self):
        class SkipFirst(CountingScaler):
            def step(self, optimizer):
                if self.updates:
                    optimizer.step()

            def update(self):
                self.value = self.value / 2 if not self.updates else self.value * 2
                self.updates += 1

        model = nn.Linear(1, 1)
        generator = EasyDict(supervision_step=-1)
        model.fusion_vfe = EasyDict(online_diffusion=generator)
        seen = []

        def func(model, batch):
            seen.append(generator.supervision_step)
            return loss_fn(model, batch)

        scaler = SkipFirst()
        one_epoch(model, batches(4), torch.optim.SGD(model.parameters(), lr=.01), scaler, model_func=func)
        self.assertEqual(seen, [0, 0, 0, 0])
        self.assertEqual(scaler.scales, [8., 8., 4., 4.])
        self.assertEqual(model.optimizer_steps, 2)
        self.assertEqual(model.successful_optimizer_steps, 1)

    def test_onecycle_update_budget_matches_four_gpu_baseline(self):
        model = nn.Linear(1, 1)
        optimizer = build_optimizer(model, optimizer_config())
        old, _ = build_scheduler(optimizer, 1285, 25, -1, optimizer_config())
        accumulated, _ = build_scheduler(optimizer, 2570, 25, -1, optimizer_config(), accumulation_steps=2)
        self.assertEqual(old.total_step, accumulated.total_step)
        self.assertEqual(accumulated.total_step, 32125)
        tail, _ = build_scheduler(optimizer, 5, 2, -1, optimizer_config(), accumulation_steps=2)
        self.assertEqual(tail.total_step, 6)

    def test_checkpoints_only_save_complete_windows_and_resume_correct_batch(self):
        initial = CheckpointModel(1, 1)
        initial_state = copy.deepcopy(initial.state_dict())
        optimizer = torch.optim.SGD(initial.parameters(), lr=.01)
        scaler = CountingScaler()
        saved = []
        original_save = train_utils.save_checkpoint

        def capture(state, filename):
            saved.append((str(filename), copy.deepcopy(state)))
            original_save(state, filename)

        loader = batches()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(torch.cuda, 'is_available', return_value=False), \
                mock.patch.object(torch.cuda.amp, 'autocast', side_effect=lambda **kw: nullcontext()), \
                mock.patch.object(train_utils, 'save_checkpoint', side_effect=capture):
            train_utils.train_model(initial, optimizer, loader, loss_fn, mock.Mock(),
                optim_cfg=EasyDict(GRAD_NORM_CLIP=1e9), start_epoch=0, total_epochs=1, start_iter=0,
                rank=0, tb_log=None, ckpt_save_dir=Path(directory), cfg=EasyDict(),
                logger=mock.Mock(), ckpt_save_time_interval=1e-12, scaler=scaler,
                accumulation_steps=2, use_amp=True)
            intermediates = [state for name, state in saved if name.endswith('latest_model')]
            self.assertEqual([s['it'] for s in intermediates], [2, 4, 5])
            self.assertEqual(intermediates[-1]['epoch'], 1)
            state = intermediates[0]
            self.assertEqual(state['gradient_accumulation_steps'], 2)
            self.assertEqual(state['optimizer_steps'], 1)
            path = Path(directory) / 'resume.pth'
            torch.save(state, path)
            resumed = CheckpointModel(1, 1)
            resumed.load_state_dict(initial_state)
            ropt = torch.optim.SGD(resumed.parameters(), lr=.01)
            rscaler = CountingScaler()
            it, epoch = resumed.load_params_with_optimizer(str(path), to_cpu=True, optimizer=ropt,
                                                           scaler=rscaler, logger=mock.Mock())
            self.assertEqual((it, epoch), (2, 0))
            self.assertEqual(resumed.checkpoint_accumulation_steps, 2)
            seen, schedule = [], mock.Mock()

            def resumed_func(model, batch):
                seen.append(float(batch['input']))
                return loss_fn(model, batch)

            one_epoch(resumed, loader, ropt, rscaler, start=it, scheduler=schedule, model_func=resumed_func)
            self.assertEqual(seen, [3., 4., 5.])
            self.assertEqual([c.args[0] for c in schedule.step.call_args_list], [1, 2])
            for a, b in zip(initial.parameters(), resumed.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(resumed.optimizer_steps, initial.optimizer_steps)
            self.assertEqual(resumed.successful_optimizer_steps, initial.successful_optimizer_steps)
            self.assertEqual(rscaler.state_dict(), scaler.state_dict())

    def test_script_defaults_to_two_and_can_disable_accumulation(self):
        for count in ('1', '2', '3'):
            env = dict(os.environ, TRAIN_DRY_RUN='1', TRAIN_ACCUM_STEPS=count, TRAIN_RESUME_CKPT='')
            env.pop('TRAIN_GPUS', None)
            env.pop('TRAIN_CFG', None)
            run = subprocess.run(['bash', 'tools/research/run_ospe_full.sh'], cwd=ROOT,
                                 env=env, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            arguments = shlex.split(run.stdout.splitlines()[0])
            self.assertEqual(arguments[arguments.index('--accumulation_steps') + 1], count)
            self.assertEqual(arguments[arguments.index('--batch_size') + 1], '2')
        env.pop('TRAIN_ACCUM_STEPS')
        run = subprocess.run(['bash', 'tools/research/run_ospe_full.sh'], cwd=ROOT,
                             env=env, capture_output=True, text=True)
        self.assertIn('--accumulation_steps 2', run.stdout)
        for count in ('0', '-1', 'bad'):
            env['TRAIN_ACCUM_STEPS'] = count
            run = subprocess.run(['bash', 'tools/research/run_ospe_full.sh'], cwd=ROOT,
                                 env=env, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn('TRAIN_ACCUM_STEPS', run.stderr)

    @unittest.skipUnless(os.environ.get('RUN_DDP_ACCUM_TEST') == '1', 'opt-in two-process Gloo test')
    def test_real_two_rank_ddp_matches_one_four_sample_update(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(ddp_worker, args=(directory,), nprocs=2, join=True)
            torch.manual_seed(73)
            expected = nn.Linear(1, 1)
            optimizer = torch.optim.SGD(expected.parameters(), lr=.01)
            loader = batches(4)
            loss_fn(expected, dict(input=torch.cat([b['input'] for b in loader]),
                                   target=torch.cat([b['target'] for b in loader])))[0].backward()
            optimizer.step()
            for rank in (0, 1):
                actual = torch.load(Path(directory) / ('rank%d.pt' % rank))
                for name, value in expected.state_dict().items():
                    torch.testing.assert_close(actual[name], value, atol=1e-7, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
