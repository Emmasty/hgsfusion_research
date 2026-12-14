"""CPU lifecycle/checkpoint tests; no detector training or CUDA kernels required."""

import ast
from contextlib import nullcontext
import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
from easydict import EasyDict


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from train_utils import train_utils


def checkpoint_loader():
    # Exercise the actual loader method without importing detector backbones
    # and their CUDA extensions. No implementation is duplicated here.
    path = ROOT / 'pcdet/models/detectors/detector3d_template.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Detector3DTemplate')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'load_params_with_optimizer')
    namespace = {'os': os, 'torch': torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[method.name]


class CheckpointModel(torch.nn.Linear):
    load_params_with_optimizer = checkpoint_loader()

    def _load_state_dict(self, state, strict=True):
        return self.load_state_dict(state, strict=strict)


class TrackingScaler:
    """CPU optimizer-step double that makes resets visible between epochs."""
    def __init__(self, enabled=True, init_scale=8.):
        self.enabled = enabled
        self.value = float(init_scale)
        self.updates = 0

    def is_enabled(self):
        return self.enabled

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        pass

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        self.value *= 2
        self.updates += 1

    def get_scale(self):
        return self.value

    def state_dict(self):
        return {'scale': self.value, '_growth_tracker': self.updates}

    def load_state_dict(self, state):
        self.value = state['scale']
        self.updates = state['_growth_tracker']


class ScalerLifecycleTests(unittest.TestCase):
    def test_nonfinite_loss_stops_both_ranks_before_backward(self):
        model = torch.nn.Linear(1, 1)
        model.fusion_vfe = EasyDict(radar_occupancy=EasyDict(
            activation_peaks={'conv6': torch.tensor(48000.)}))
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        batch = {'batch_size': 1, 'frame_id': ['test-frame']}
        for local_loss in (float('nan'), 1.0):
            scaler, logger = mock.Mock(), mock.Mock()
            def reduce_error(flag, op):
                self.assertEqual(flag.item(), int(local_loss != local_loss))
                self.assertEqual(op, torch.distributed.ReduceOp.MAX)
                flag.fill_(1)
            with mock.patch.object(torch.distributed, 'is_initialized', return_value=True), \
                    mock.patch.object(torch.distributed, 'all_reduce', side_effect=reduce_error), \
                    self.assertRaisesRegex(FloatingPointError, 'test-frame.*loss_occ.*conv6'):
                train_utils.train_one_epoch(model, optimizer, [batch, batch],
                    lambda *_: (torch.tensor(local_loss), {'loss_occ': local_loss}, {}),
                    mock.Mock(), accumulated_iter=0, optim_cfg=EasyDict(GRAD_NORM_CLIP=10),
                    rank=1, tbar=mock.Mock(), total_it_each_epoch=2, accumulation_steps=2,
                    dataloader_iter=iter([batch, batch]), cur_epoch=1, logger=logger, scaler=scaler)
            scaler.scale.assert_not_called()
            logger.error.assert_called_once()

    def test_backward_oom_logs_frame_and_allocator_context_and_reraises(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        batch = {'batch_size': 1, 'frame_id': ['oom-frame']}
        failure = RuntimeError('CUDA out of memory. simulated backward failure')
        scaler = mock.Mock()
        scaler.scale.return_value.backward.side_effect = failure
        logger = mock.Mock()
        mib = 1024**2
        with mock.patch.multiple(torch.cuda,
                is_available=mock.Mock(return_value=True),
                current_device=mock.Mock(return_value=1),
                mem_get_info=mock.Mock(return_value=(128 * mib, 1024 * mib)),
                memory_allocated=mock.Mock(return_value=128 * mib),
                memory_reserved=mock.Mock(return_value=256 * mib),
                max_memory_allocated=mock.Mock(return_value=384 * mib),
                max_memory_reserved=mock.Mock(return_value=512 * mib),
                memory_summary=mock.Mock(return_value='simulated allocator summary')):
            with self.assertRaises(RuntimeError) as raised:
                train_utils.train_one_epoch(model, optimizer, [batch],
                    lambda model, batch: (model(torch.ones(1, 1)).square().mean(), {}, {}),
                    mock.Mock(), accumulated_iter=0, optim_cfg=EasyDict(GRAD_NORM_CLIP=10),
                    rank=1, tbar=mock.Mock(), total_it_each_epoch=1,
                    dataloader_iter=iter([batch]), cur_epoch=1, logger=logger, scaler=scaler)
        self.assertIs(raised.exception, failure)
        context = next(call.args for call in logger.error.call_args_list
                       if call.args[0].startswith('CUDA OOM context:'))
        self.assertEqual(context[1:6], (1, 1, 2, 1, ['oom-frame']))
        self.assertEqual(context[-1], .625)
        self.assertTrue(any(call.args[-1] == 'simulated allocator summary'
                            for call in logger.error.call_args_list))

    def test_checkpoint_is_published_only_after_a_complete_save(self):
        with tempfile.TemporaryDirectory() as directory:
            base = str(Path(directory) / 'checkpoint_epoch_1')
            train_utils.save_checkpoint({'it': 1}, base)
            with mock.patch.object(torch, 'save', side_effect=OSError('interrupted save')):
                with self.assertRaisesRegex(OSError, 'interrupted save'):
                    train_utils.save_checkpoint({'it': 2}, base)
            self.assertEqual(torch.load(base + '.pth')['it'], 1)
            train_utils.save_checkpoint({'it': 2}, base)
            self.assertEqual(torch.load(base + '.pth')['it'], 2)
            self.assertFalse(Path(base + '.pth.tmp').exists())

    def run_tiny_loop(self, directory, scaler=None, start_epoch=0, total_epochs=3, start_iter=0):
        model = CheckpointModel(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loader = [{'batch_size': 1, 'input': torch.ones(1, 1)} for _ in range(2)]

        def model_func(model, batch):
            return model(batch['input']).square().mean(), {}, {}

        train_utils.train_model(model, optimizer, loader, model_func, mock.Mock(),
            optim_cfg=EasyDict(GRAD_NORM_CLIP=10, LOSS_SCALE_FP16=8.),
            start_epoch=start_epoch, total_epochs=total_epochs, start_iter=start_iter,
            rank=0, tb_log=None, ckpt_save_dir=Path(directory), use_amp=True,
            cfg=EasyDict(), logger=mock.Mock(), ckpt_save_interval=1,
            ckpt_save_time_interval=1e-12, max_ckpt_save_num=10, scaler=scaler)

    def test_scaler_created_once_and_saved_in_both_checkpoint_paths(self):
        initial_scales = []
        train_epoch = train_utils.train_one_epoch

        def record_epoch(*args, **kwargs):
            initial_scales.append(kwargs['scaler'].get_scale())
            return train_epoch(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(torch.cuda.amp, 'GradScaler', side_effect=TrackingScaler) as constructor, \
             mock.patch.object(torch.cuda.amp, 'autocast', side_effect=lambda **kw: nullcontext()), \
             mock.patch.object(train_utils, 'train_one_epoch', side_effect=record_epoch):
            self.run_tiny_loop(directory)
            self.assertEqual(constructor.call_count, 1)
            self.assertEqual(initial_scales, [8., 32., 128.])
            latest = torch.load(Path(directory) / 'latest_model.pth', map_location='cpu')
            final = torch.load(Path(directory) / 'checkpoint_epoch_3.pth', map_location='cpu')
            self.assertEqual(latest['scaler_state'], final['scaler_state'])
            self.assertEqual(final['scaler_state'], {'scale': 512., '_growth_tracker': 6})

    def test_restored_instance_is_reused_without_reinitialization(self):
        scaler = TrackingScaler(init_scale=32.)
        scaler.updates = 2
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(torch.cuda.amp, 'GradScaler', side_effect=AssertionError('scaler recreated')), \
             mock.patch.object(torch.cuda.amp, 'autocast', side_effect=lambda **kw: nullcontext()):
            self.run_tiny_loop(directory, scaler, start_epoch=1, total_epochs=2, start_iter=2)
            saved = torch.load(Path(directory) / 'checkpoint_epoch_2.pth', map_location='cpu')
        self.assertEqual(scaler.value, 128.)
        self.assertEqual(saved['scaler_state']['_growth_tracker'], 4)

    def test_real_scaler_state_roundtrip_and_loader_return_compatibility(self):
        # Construction/state serialization are CPU-safe; no scaling of CUDA
        # tensors is attempted. The actual CUDA overflow path needs GPU testing.
        with mock.patch.object(torch.cuda, 'is_available', return_value=True):
            original = torch.cuda.amp.GradScaler(init_scale=256.)
            restored = torch.cuda.amp.GradScaler(init_scale=65536.)
        state = original.state_dict()
        state['_growth_tracker'] = 17
        original.load_state_dict(state)
        model = CheckpointModel(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'state.pth')
            train_utils.save_checkpoint(train_utils.checkpoint_state(
                model, optimizer, epoch=3, it=6, scaler=original), path[:-4])
            it, epoch = model.load_params_with_optimizer(path, to_cpu=True,
                optimizer=optimizer, logger=mock.Mock(), scaler=restored)
        self.assertEqual((it, epoch), (6, 3))
        self.assertEqual(restored.state_dict(), original.state_dict())

    def test_legacy_and_fp32_checkpoints_remain_loadable(self):
        model = CheckpointModel(1, 1)
        base = train_utils.checkpoint_state(model, epoch=2, it=4)
        for saved_state in ['absent', None, {}]:
            with self.subTest(scaler_state=saved_state), tempfile.TemporaryDirectory() as directory:
                state = copy.deepcopy(base)
                if saved_state == 'absent':
                    state.pop('scaler_state')
                else:
                    state['scaler_state'] = saved_state
                path = str(Path(directory) / 'legacy.pth')
                torch.save(state, path)
                scaler = TrackingScaler(init_scale=8.)
                self.assertEqual(model.load_params_with_optimizer(path, to_cpu=True,
                    logger=mock.Mock(), scaler=scaler), (4, 2))
                self.assertEqual(scaler.get_scale(), 8.)
                # Existing callers need not supply a scaler.
                self.assertEqual(model.load_params_with_optimizer(path, to_cpu=True,
                    logger=mock.Mock()), (4, 2))

    def test_disabled_amp_does_not_restore_enabled_scaler_state(self):
        model = CheckpointModel(1, 1)
        state = train_utils.checkpoint_state(model, epoch=1, it=2, scaler=TrackingScaler())
        scaler = mock.Mock()
        scaler.is_enabled.return_value = False
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'state.pth')
            torch.save(state, path)
            model.load_params_with_optimizer(path, to_cpu=True, logger=mock.Mock(), scaler=scaler)
        scaler.load_state_dict.assert_not_called()

    def test_s1_warmup_counts_successful_steps_and_survives_resume(self):
        from types import SimpleNamespace

        class SkipFirstScaler(TrackingScaler):
            def step(self, optimizer):
                if self.updates:
                    optimizer.step()

            def update(self):
                self.value = self.value / 2 if not self.updates else self.value * 2
                self.updates += 1

        model = CheckpointModel(1, 1)
        generator = SimpleNamespace(supervision_step=-1)
        model.fusion_vfe = SimpleNamespace(online_diffusion=generator)
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        seen = []

        def model_func(model, batch):
            seen.append(generator.supervision_step)
            return model(torch.ones(1, 1)).square().mean(), {}, {}

        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(torch.cuda.amp, 'autocast', side_effect=lambda **kw: nullcontext()):
            scaler = SkipFirstScaler()
            loader = [{'batch_size': 1} for _ in range(2)]
            common = dict(train_loader=loader, model_func=model_func, lr_scheduler=mock.Mock(),
                optim_cfg=EasyDict(GRAD_NORM_CLIP=10), rank=0, tb_log=None,
                ckpt_save_dir=Path(directory), cfg=EasyDict(), logger=mock.Mock(),
                ckpt_save_time_interval=1e9, use_amp=True, scaler=scaler)
            train_utils.train_model(model, optimizer, start_epoch=0, total_epochs=2, start_iter=0, **common)
            self.assertEqual(seen, [0, 0, 1, 2])
            path = Path(directory) / 'checkpoint_epoch_2.pth'
            saved = torch.load(path, map_location='cpu')
            self.assertEqual(saved['successful_optimizer_steps'], 3)
            self.assertEqual(saved['it'], 4)
            restored = CheckpointModel(1, 1)
            restored.fusion_vfe = SimpleNamespace(online_diffusion=generator)
            restored.load_params_with_optimizer(str(path), to_cpu=True, logger=mock.Mock())
            self.assertEqual(restored.successful_optimizer_steps, 3)
            seen.clear()
            new_optimizer = torch.optim.SGD(restored.parameters(), lr=.01)
            train_utils.train_model(restored, new_optimizer,
                start_epoch=2, total_epochs=3, start_iter=4, **common)
            self.assertEqual(seen, [3, 4])
            self.assertEqual(restored.successful_optimizer_steps, 5)


if __name__ == '__main__':
    unittest.main()
