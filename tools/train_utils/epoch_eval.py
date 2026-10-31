"""In-process validation between training epochs, with training RNG preserved."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch


@contextmanager
def preserve_training_state(model):
    """Validation must not advance training RNG or leave frozen layers in eval."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    modes = [(module, module.training) for module in model.modules()]
    devices = sorted({parameter.device.index for parameter in model.parameters() if parameter.is_cuda})
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for module, training in modes:
            module.training = training


def _json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray) and value.size == 1:
        return value.item()
    if torch.is_tensor(value) and value.numel() == 1:
        return value.item()
    raise TypeError(f'Unsupported evaluation metric type: {type(value)}')


class EpochEvaluator:
    """Reuse the existing evaluator and training DDP wrapper on every rank.

    The validation loader is built only at the first evaluation. Dependencies
    are explicit so lifecycle/synchronization checks need no CUDA detector.
    """
    def __init__(self, cfg, args, output_dir, logger, dist_test, tb_log,
                 loader_factory, evaluate, scalar_writer):
        self.cfg, self.args = cfg, args
        self.output_dir = Path(output_dir) / 'eval' / 'eval_with_train'
        self.logger, self.dist_test, self.tb_log = logger, dist_test, tb_log
        self.loader_factory, self.evaluate, self.scalar_writer = loader_factory, evaluate, scalar_writer
        self.loader = None

    def __call__(self, model, trained_epoch, accumulated_iter):
        # Rank 0 has just saved the epoch checkpoint. Keep all workers at the
        # same epoch before validation and until rank 0 finishes CPU AP metrics.
        if self.dist_test:
            torch.distributed.barrier()
        cuda_model = any(parameter.is_cuda for parameter in model.parameters())
        with preserve_training_state(model):
            if self.loader is None:
                _, self.loader, _ = self.loader_factory(
                    dataset_cfg=deepcopy(self.cfg.DATA_CONFIG), class_names=self.cfg.CLASS_NAMES,
                    batch_size=self.args.batch_size, dist=self.dist_test,
                    workers=self.args.workers, logger=self.logger, training=False)
            if cuda_model:
                torch.cuda.empty_cache()
            split = self.cfg.DATA_CONFIG.DATA_SPLIT['test']
            result_dir = self.output_dir / f'epoch_{trained_epoch}' / split
            self.logger.info('Start validation after training epoch %d (iteration %d)',
                             trained_epoch, accumulated_iter)
            model.eval()
            with torch.no_grad():
                metrics = self.evaluate(self.cfg, self.args, model, self.loader,
                    trained_epoch, self.logger, dist_test=self.dist_test, result_dir=result_dir)
            if self.cfg.LOCAL_RANK == 0:
                if self.tb_log is not None:
                    self.scalar_writer(self.tb_log, metrics, trained_epoch, prefix='val')
                    self.tb_log.flush()
                result_dir.mkdir(parents=True, exist_ok=True)
                temporary = result_dir / 'metrics.json.tmp'
                temporary.write_text(json.dumps(metrics, indent=2, default=_json_scalar, allow_nan=False) + '\n')
                os.replace(temporary, result_dir / 'metrics.json')
                record = self.output_dir / f'eval_list_{split}.txt'
                evaluated = record.read_text().splitlines() if record.exists() else []
                if str(trained_epoch) not in evaluated:
                    with record.open('a') as stream:
                        stream.write(f'{trained_epoch}\n')
                self.logger.info('Epoch %d has been evaluated', trained_epoch)
        if cuda_model:
            torch.cuda.empty_cache()
        if self.dist_test:
            torch.distributed.barrier()
