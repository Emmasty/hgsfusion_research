"""Check source-aware pillars on real VoD batches, optionally with DDP + AMP.

Performs a few in-memory optimizer steps and one LiDAR-free inference batch;
does not save weights or start a formal training run.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils
from train_utils.optimization import build_optimizer


def gradient_summary(module):
    parameters = [p for p in module.parameters() if p.requires_grad]
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise AssertionError(f'Missing or nonfinite gradients in {type(module).__name__}')
    norm = float(torch.stack([g.float().norm() for g in gradients]).norm())
    if norm <= 0:
        raise AssertionError(f'Zero gradient norm in {type(module).__name__}')
    return dict(norm=norm, missing=len(parameters) - len(gradients), tensors=len(parameters))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', default='tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_source_pillars.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--launcher', choices=['none', 'pytorch'], default='none')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--amp', action='store_true')
    args = parser.parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    distributed = args.launcher == 'pytorch'
    if distributed:
        world_size, rank = common_utils.init_dist_pytorch(18888, args.local_rank, backend='nccl')
    else:
        torch.cuda.set_device(0)
        world_size, rank = 1, 0
    common_utils.set_random_seed(666 + rank)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(args.output / f'smoke_rank{rank}.log', rank=rank)
    cfg.DATA_CONFIG.PILOT_TRAIN_FRAMES = max(8, args.steps * world_size)
    cfg.DATA_CONFIG.PILOT_VAL_FRAMES = world_size
    dataset, loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1,
        distributed, workers=0, logger=logger, training=True, seed=666)
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    if distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda().train()
    radar = model.fusion_vfe.RadarVFE
    generator = model.fusion_vfe.online_diffusion
    reader = radar.reader
    if radar.real_points_only or not radar.source_aware_reader:
        raise AssertionError('The smoke configuration must enable the source-aware reader')
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    if hasattr(optimizer, 'lr'):
        optimizer.lr = cfg.OPTIMIZATION.LR / cfg.OPTIMIZATION.DIV_FACTOR
    # A conservative scale tests the computation without spending smoke steps
    # adapting the large initial scale used by full-length training.
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp, init_scale=128.)
    if distributed:
        wrapped = torch.nn.parallel.DistributedDataParallel(model,
            device_ids=[torch.cuda.current_device()], find_unused_parameters=True)
    else:
        wrapped = model
    rows = []
    for iteration, batch in enumerate(loader):
        if iteration >= args.steps:
            break
        load_data_to_gpu(batch)
        maskless = iteration == 1
        if maskless:
            batch['diffusion_mask_score_map'].zero_()
            batch['diffusion_mask_class_map'].zero_()
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=args.amp):
            ret, tb, _ = wrapped(batch)
            loss = ret['loss'].mean()
        if not torch.isfinite(loss):
            raise AssertionError('Nonfinite loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        blocks = dict(real_encoder=reader.real_encoder, generated_encoder=reader.generated_encoder,
                      reliability=reader.reliability, generated_projection=reader.generated_projection,
                      pillar_gate=reader.pillar_gate, radar_backbone=radar.backbone,
                      denoiser=generator.denoiser, condition_encoder=generator.base)
        gradients = {name: gradient_summary(block) for name, block in blocks.items()}
        if tb['pillar_generated_points'] != tb['diffusion_generated']:
            raise AssertionError('Valid generated points were lost before pillar encoding')
        if tb['pillar_generated_only_cells'] <= 0:
            raise AssertionError('Expected new occupied pillars on this real batch')
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
        scaler.step(optimizer)
        scaler.update()
        row = dict(step=iteration + 1, frame=list(batch['frame_id']), maskless=maskless,
                   loss=float(loss.detach()), diffusion_loss=tb['diffusion_aux_loss'],
                   metrics=dict(reader.metrics), gradients=gradients, amp_scale=scaler.get_scale(),
                   peak_memory_gib=torch.cuda.max_memory_allocated() / 1024**3)
        rows.append(row)
        logger.info('Source-aware step: %s', json.dumps(row))
        del ret, tb, loss, batch
    if len(rows) != args.steps:
        raise AssertionError('Insufficient smoke batches')
    model.zero_grad(set_to_none=True)
    del optimizer
    torch.cuda.empty_cache()
    _, val_loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1,
        distributed, workers=0, logger=logger, training=False)
    model.eval()
    batch = next(iter(val_loader))
    load_data_to_gpu(batch)
    # No LiDAR target maps or GT boxes are needed to construct generated pillars.
    batch.pop('diffusion_depth_map', None)
    batch.pop('gt_boxes', None)
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=args.amp):
        predictions, _ = model(batch)
    if not all(torch.isfinite(p['pred_boxes']).all() and torch.isfinite(p['pred_scores']).all()
               for p in predictions):
        raise AssertionError('Nonfinite inference predictions')
    result = dict(rank=rank, world_size=world_size, configuration=args.cfg_file,
                  training_steps=rows, inference=dict(frame=list(batch['frame_id']),
                  detections=[len(p['pred_boxes']) for p in predictions], metrics=dict(reader.metrics)),
                  status='passed')
    (args.output / f'result_rank{rank}.json').write_text(json.dumps(result, indent=2))
    logger.info('Source-aware smoke passed; no weights saved.')
    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
