"""Evaluate fixed weights at 4/8 diffusion steps with sparse fusion on/off.

Shares the image and real-only radar encoders across interventions. The first
batch is checked against ordinary model.forward before shared inference is used.
LiDAR is never loaded. GT boxes are used only for evaluation and feature-region
diagnostics. Writes predictions, AP logs and per-rank diagnostics separately.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


def region_masks(batch, height, width, point_range):
    device = batch['points'].device
    pc = point_range.to(device)
    x = pc[0] + (torch.arange(width, device=device) + .5) * (pc[3] - pc[0]) / width
    y = pc[1] + (torch.arange(height, device=device) + .5) * (pc[4] - pc[1]) / height
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    masks = {name: torch.zeros(height, width, dtype=torch.bool, device=device)
             for name in ('Car', 'Pedestrian', 'Cyclist')}
    if 'gt_boxes' in batch:
        for box in batch['gt_boxes'][0]:
            label = int(box[-1])
            if label not in (1, 2, 3) or min(float(box[3]), float(box[4])) <= 0:
                continue
            dx, dy = xx - box[0], yy - box[1]
            lx = dx * box[6].cos() + dy * box[6].sin()
            ly = -dx * box[6].sin() + dy * box[6].cos()
            masks[('Car', 'Pedestrian', 'Cyclist')[label - 1]] |= (
                (lx.abs() <= box[3] / 2) & (ly.abs() <= box[4] / 2))
    masks['foreground'] = masks['Car'] | masks['Pedestrian'] | masks['Cyclist']
    return masks


def contribution_record(batch, combined, sparse, effective_gain, point_range):
    delta = sparse * effective_gain
    base = combined - delta
    delta2 = delta[0].square().sum(0)
    base2 = base[0].square().sum(0)
    support = delta2 > 0
    height, width = delta2.shape
    masks = region_masks(batch, height, width, point_range)
    masks['all'] = torch.ones_like(support)
    masks['update_support'] = support
    row = {'frame': str(batch['frame_id'][0]), 'applied_gain': float(effective_gain),
           'support_cells': int(support.sum()), 'total_cells': support.numel(), 'regions': {}}
    for name, mask in masks.items():
        row['regions'][name] = {
            'cells': int(mask.sum()), 'updated_cells': int((mask & support).sum()),
            'delta_energy': float(delta2[mask].sum()), 'base_energy': float(base2[mask].sum()),
            'norm_ratio': float((delta2[mask].sum() / base2[mask].sum().clamp_min(1e-12)).sqrt())}
    return row


def validate_predictions(a, b):
    for left, right in zip(a, b):
        for key in ('pred_boxes', 'pred_scores', 'pred_labels'):
            torch.testing.assert_close(left[key].cpu(), right[key].cpu(), rtol=1e-5, atol=1e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', required=True)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--launcher', choices=('none', 'pytorch'), default='none')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--frames', type=int, default=0, help='0 uses the complete validation set')
    args = parser.parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    if args.frames:
        cfg.DATA_CONFIG.PILOT_VAL_FRAMES = args.frames
    if args.launcher == 'pytorch':
        _, rank = common_utils.init_dist_pytorch(18888, args.local_rank, backend='nccl')
    else:
        torch.cuda.set_device(0)
        rank = 0
    common_utils.set_random_seed(666 + rank)
    args.output.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(args.output / 'evaluation.log', rank=rank)
    dataset, loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1,
        args.launcher == 'pytorch', workers=args.workers, logger=logger, training=False)
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_with_optimizer(str(args.ckpt), to_cpu=True, logger=logger)
    model.cuda().eval()
    generator = model.fusion_vfe.online_diffusion
    radar = model.fusion_vfe.RadarVFE
    fusion = model.fusion_after_bev
    if not radar.real_points_only:
        raise ValueError('Shared-encoder evaluation requires REAL_POINTS_ONLY=True')
    if any((model.fusion_vfe.use_image_sampler, model.fusion_vfe.use_radar_occupancy,
            model.fusion_vfe.use_fore_sampler)):
        raise ValueError('Shared-encoder evaluation requires no generated-point-dependent samplers')
    index = next(i for i, module in enumerate(model.module_list) if module is fusion)
    prefix, suffix = model.module_list[:index], model.module_list[index:]
    if [type(m).__name__ for m in prefix] != ['FusionVFE']:
        raise ValueError('Unexpected prefix; inspect point-dependent modules before sharing encoders')
    gain = fusion.parameters_for_attention['gain']
    learned_gain = gain.detach().clone()
    variants = ('8_on', '4_on', '8_off', '4_off')
    outputs = {name: [] for name in variants}
    recalls = {name: {} for name in variants}
    diagnostic = (args.output / f'contributions_rank{rank}.jsonl').open('w')
    captured = {}
    original_scatter = fusion._scatter_updates

    def capture_scatter(*values, **kwargs):
        out = original_scatter(*values, **kwargs)
        captured['sparse'] = out
        return out

    fusion._scatter_updates = capture_scatter
    hook = fusion.output_norm.register_forward_pre_hook(
        lambda module, values: captured.update(combined=values[0]))
    if rank == 0:
        metadata = {'checkpoint': str(args.ckpt.resolve()),
                    'checkpoint_sha256': hashlib.file_digest(args.ckpt.open('rb'), 'sha256').hexdigest()
                    if hasattr(hashlib, 'file_digest') else hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
                    'config': args.cfg_file, 'samples': len(dataset), 'variants': variants,
                    'learned_gain': float(learned_gain), 'shared_prefix': 'image + real-only radar',
                    'cuda': torch.version.cuda, 'torch': torch.__version__}
        (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    logger.info('Offline interventions: %d val frames, variants=%s, learned gain=%.7f',
                len(dataset), variants, learned_gain)
    started = time.time()
    with torch.no_grad():
        for iteration, batch in enumerate(loader):
            load_data_to_gpu(batch)
            raw = dict(batch)
            ordinary_predictions = {}
            if iteration == 0:
                # Validate before caching the large camera voxel tensors: two
                # simultaneous image forwards exceed 2080 Ti inference memory.
                for name in variants:
                    steps, state = name.split('_')
                    generator.steps_eval = int(steps)
                    gain.copy_(learned_gain if state == 'on' else torch.zeros_like(learned_gain))
                    ordinary, _ = model(dict(raw))
                    ordinary_predictions[name] = [
                        {k: v.detach().cpu() for k, v in p.items()} for p in ordinary]
                    del ordinary
                    captured.clear()
                    torch.cuda.empty_cache()
            generator.steps_eval = 8
            shared = dict(batch)
            for module in prefix:
                shared = module(shared)
            groups = {8: (shared['points'], shared['diffusion_groups'])}
            generator.steps_eval = 4
            generated4 = generator(dict(raw))
            groups[4] = (generated4['points'], generated4['diffusion_groups'])
            per_frame = {}
            for name in variants:
                steps, state = name.split('_')
                gain.copy_(learned_gain if state == 'on' else torch.zeros_like(learned_gain))
                current = dict(shared)
                current['points'], current['diffusion_groups'] = groups[int(steps)]
                for module in suffix:
                    current = module(current)
                predictions, recall = model.post_processing(current)
                if iteration == 0:
                    per_frame[name] = [{k: v.detach().cpu() for k, v in p.items()} for p in predictions]
                    validate_predictions(per_frame[name], ordinary_predictions[name])
                record = contribution_record(current, captured['combined'], captured['sparse'],
                                             gain.detach(), fusion.point_range)
                record['variant'] = name
                diagnostic.write(json.dumps(record) + '\n')
                annotations = dataset.generate_prediction_dicts(current, predictions, cfg.CLASS_NAMES)
                outputs[name].extend(annotations)
                for key, value in recall.items():
                    recalls[name][key] = recalls[name].get(key, 0) + value
            if iteration == 0:
                validate_predictions(per_frame['8_off'], per_frame['4_off'])
                logger.info('Rank %d: shared inference matches ordinary forward for all variants', rank)
            if iteration % 25 == 0 or iteration + 1 == len(loader):
                diagnostic.flush()
                logger.info('Rank %d inference %d/%d, elapsed %.1fs', rank, iteration + 1,
                            len(loader), time.time() - started)
            captured.clear()
            del shared, current, generated4, groups, predictions, raw, batch
    diagnostic.close()
    hook.remove()
    fusion._scatter_updates = original_scatter
    with torch.no_grad():
        gain.copy_(learned_gain)
    for name in variants:
        path = args.output / name
        path.mkdir(exist_ok=True)
        annotations = outputs[name]
        if args.launcher == 'pytorch':
            annotations = common_utils.merge_results_dist(annotations, len(dataset), path / 'merge')
        if rank == 0:
            with (path / 'result.pkl').open('wb') as stream:
                pickle.dump(annotations, stream)
            logger.info('Evaluating variant %s on %d frames', name, len(annotations))
            result_str, metrics = dataset.evaluation(annotations, cfg.CLASS_NAMES,
                eval_metric=cfg.MODEL.POST_PROCESSING.EVAL_METRIC, output_path=path)
            (path / 'metrics.txt').write_text(result_str)
            logger.info('INTERVENTION %s\n%s', name, result_str)
        if args.launcher == 'pytorch':
            torch.distributed.barrier()
    logger.info('Completed offline interventions in %.1fs', time.time() - started)


if __name__ == '__main__':
    main()
