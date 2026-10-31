"""Two CPU/Gloo ranks: train -> real eval_one_epoch -> train -> eval.

Uses a tiny synthetic detector, without GPUs or research training data. Checks
the existing distributed result merge and DDP wrapper reuse, not detector AP.
"""
import argparse
from datetime import timedelta
import json
from pathlib import Path
import sys

import numpy as np
import torch
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from eval_utils import eval_utils
from pcdet.utils import common_utils
from train_utils.epoch_eval import EpochEvaluator


class TinyDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, batch):
        value = self.linear(batch['input'])
        if self.training:
            return value.square().mean()
        return [dict(score=value.detach())], {'roi_0.5': 1, 'rcnn_0.5': 1, 'gt': 1}


class TinyDataset:
    class_names = ['Car']

    def __len__(self):
        return 4

    def generate_prediction_dicts(self, batch, predictions, class_names, output_path=None):
        return [dict(name=np.array(['Car']))]

    def evaluation(self, predictions, class_names, **kwargs):
        assert len(predictions) == 4
        return 'Synthetic AP for lifecycle check only', {'synthetic_AP': np.float32(1.)}


class TinyLoader:
    dataset = TinyDataset()

    def __len__(self):
        return 2

    def __iter__(self):
        for _ in range(2):
            yield dict(input=torch.ones(1, 1))


def worker(rank, directory):
    torch.set_num_threads(1)
    output = Path(directory)
    torch.distributed.init_process_group('gloo', rank=rank, world_size=2,
        init_method='file://' + str(output / 'gloo_init'), timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(15)
        model = torch.nn.parallel.DistributedDataParallel(TinyDetector(), find_unused_parameters=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        cfg = EasyDict(LOCAL_RANK=rank, CLASS_NAMES=['Car'],
            DATA_CONFIG=dict(DATA_SPLIT=dict(test='val')),
            MODEL=dict(POST_PROCESSING=dict(RECALL_THRESH_LIST=[.5], EVAL_METRIC='synthetic')))
        args = argparse.Namespace(batch_size=1, workers=0, save_to_file=False)
        # The synthetic inputs already reside on CPU. All evaluation and merge
        # code otherwise uses the production implementation unchanged.
        eval_utils.load_data_to_gpu = lambda batch: None
        evaluator = EpochEvaluator(cfg, args, output, common_utils.create_logger(rank=rank),
            True, None, lambda **kwargs: (None, TinyLoader(), None),
            eval_utils.eval_one_epoch, None)
        losses = []
        for epoch in (15, 16):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = model(dict(input=torch.ones(1, 1) * (rank + 1)))
            loss.backward()
            assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                       for parameter in model.parameters())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            evaluator(model, epoch, epoch)
            assert model.training and model.module.training
        weights = model.module.linear.weight.detach().clone()
        gathered = [torch.zeros_like(weights) for _ in range(2)]
        torch.distributed.all_gather(gathered, weights)
        torch.testing.assert_close(gathered[0], gathered[1])
        if rank == 0:
            for epoch in (15, 16):
                report = json.loads((output / f'eval/eval_with_train/epoch_{epoch}/val/metrics.json').read_text())
                assert report['synthetic_AP'] == 1.
                assert report['recall/rcnn_0.5'] == 1.
            (output / 'ddp_smoke.json').write_text(json.dumps(dict(ranks=2, backend='gloo',
                epochs=[15, 16], training_resumed=True, synchronized_weights=True,
                metrics_merge_passed=True, losses_rank0=losses), indent=2) + '\n')
    finally:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    torch.multiprocessing.spawn(worker, args=(str(options.output.resolve()),), nprocs=2, join=True)
