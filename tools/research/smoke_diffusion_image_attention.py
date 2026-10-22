"""Two real-data AMP backward passes and LiDAR-free detector inference.

This validates integration, not accuracy. It starts no training run and writes
no checkpoint. --step_optimizer permits two isolated smoke updates. The
requested device must already be free.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import torch
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils
from train_utils.optimization import build_optimizer, build_scheduler


def gradient_stats(module):
    params = [p for p in module.parameters() if p.requires_grad]
    return dict(parameters=sum(p.numel() for p in params),
        missing=sum(p.grad is None for p in params),
        finite=all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params),
        norm=float(torch.stack([p.grad.float().norm() for p in params if p.grad is not None]).norm()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', default='tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_cross_attention.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--step_optimizer', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    common_utils.set_random_seed(666)
    cfg = cfg_from_yaml_file(args.cfg_file, EasyDict())
    cfg.DATA_CONFIG.PILOT_TRAIN_FRAMES = 4
    cfg.DATA_CONFIG.PILOT_VAL_FRAMES = 4
    logger = common_utils.create_logger()
    dataset, loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=0, logger=logger, training=True)
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset).cuda().train()
    generator = model.fusion_vfe.online_diffusion
    assert generator.use_image_attention
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    scheduler, _ = build_scheduler(optimizer, total_iters_each_epoch=1285,
        total_epochs=25, last_epoch=-1, optim_cfg=cfg.OPTIMIZATION)
    optimized = [p for group in optimizer.param_groups for p in group['params']]
    assert len(optimized) == len({id(p) for p in optimized})
    assert {id(p) for p in optimized} == {id(p) for p in model.parameters() if p.requires_grad}
    # Conservative fixed scale isolates graph/precision validity from early
    # full-training GradScaler adaptation.
    scaler = torch.cuda.amp.GradScaler(init_scale=128.)
    report = dict(config=args.cfg_file, amp_scale=128., weight_updates=0,
        optimizer=cfg.OPTIMIZATION.OPTIMIZER,
        optimizer_coverage_complete=True, optimizer_parameters_unique=True,
        parent_parameters_in_optimizer=['denoiser.level_embedding', 'denoiser.image_gain'], train=[])
    for index, batch in enumerate(loader):
        load_data_to_gpu(batch)
        scheduler.step(index)
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        with torch.cuda.amp.autocast():
            result, metrics, _ = model(batch)
            loss = result['loss'].mean()
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        modules = dict(query=generator.denoiser.query_projection,
            key=generator.denoiser.key_projection, value=generator.denoiser.value_projection,
            image_projection=generator.denoiser.image_projection,
            radar_condition=generator.base.condition,
            camera_channel_reduce=model.fusion_vfe.ImageVFE.ffn.channel_reduce)
        gradients = {name:gradient_stats(module) for name,module in modules.items()}
        assert all(row['finite'] and row['missing'] == 0 and row['norm'] > 0
                   for row in gradients.values()), gradients
        parent_updates = {}
        if args.step_optimizer:
            tracked = {name:getattr(generator.denoiser, name) for name in ('level_embedding', 'image_gain')}
            before = {name:p.detach().clone() for name,p in tracked.items()}
            torch.nn.utils.clip_grad_norm_(optimized, cfg.OPTIMIZATION.GRAD_NORM_CLIP)
            scaler.step(optimizer)
            parent_updates = {name:not torch.equal(before[name], p.detach()) for name,p in tracked.items()}
            assert all(parent_updates.values()), parent_updates
            report['weight_updates'] += 1
        report['train'].append(dict(frame=str(batch['frame_id'][0]), loss=float(loss.detach()),
            parent_parameters_updated=parent_updates,
            gradients=gradients, peak_memory_mb=torch.cuda.max_memory_allocated()/2**20,
            diffusion={k:v for k,v in metrics.items() if k.startswith('diffusion_')}))
        scaler.update()
        print(f'AMP backward {index+1}: loss={float(loss.detach()):.4f}, Q/K/V finite and nonzero', flush=True)
        del result, loss, batch
        if index == 1:
            break
    model.zero_grad(set_to_none=True)
    model.eval()
    _, val_loader, _ = build_dataloader(copy.deepcopy(cfg.DATA_CONFIG), cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=0, logger=logger, training=False)
    batch = next(iter(val_loader))
    assert 'diffusion_depth_map' not in batch and 'diffusion_surface_points' not in batch
    load_data_to_gpu(batch)
    with torch.no_grad():
        predictions, _ = model(batch)
    # A fresh detector can return zero boxes: check dense outputs as well, so
    # finiteness is not asserted only over empty post-NMS tensors.
    for name in ('batch_cls_preds', 'batch_box_preds'):
        assert batch[name].numel() > 0 and torch.isfinite(batch[name]).all(), name
    assert torch.isfinite(batch['points']).all()
    assert all(torch.isfinite(item['pred_boxes']).all() and torch.isfinite(item['pred_scores']).all()
               for item in predictions)
    report['inference'] = dict(frame=str(batch['frame_id'][0]),
        privileged_fields_absent=True, boxes=len(predictions[0]['pred_boxes']), finite=True,
        dense_logits_and_boxes_finite=True,
        generated=generator.metrics['diffusion_generated'])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(f'LiDAR-free inference passed; report: {args.output}/results.json', flush=True)


if __name__ == '__main__':
    main()
