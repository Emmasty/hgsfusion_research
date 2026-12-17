"""Single-GPU OSPE validation. GT and LiDAR are used only after prediction."""
import argparse
from contextlib import nullcontext
import csv
import json
import os
import pickle
import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils, vod_utils

MODES = ('full', 'real', 'mask', 'random', 'quality', 'outside_mask')
SOFT = {'soft_0.5': .5, 'soft_0.25': .25, 'soft_0.1': .1, 'soft_0': 0.}


def soft_pooling(reader, supported, beta):
    """Scale only the final pooling multiplier, after counting all siblings."""
    original = reader._frame_features

    def frame_features(points, meta):
        frame = original(points, meta)
        inverse_count = frame[5]
        if inverse_count.shape != supported.shape:
            raise ValueError('Expected aligned generated points in a single frame')
        scaled = torch.where(supported, inverse_count, inverse_count * beta)
        return (*frame[:5], scaled)

    return patch.object(reader, '_frame_features', frame_features)


def inside(xyz, box):
    x, y, z, length, width, height, yaw = box[:7]
    dx, dy, dz = (xyz - [x, y, z]).T
    c, s = np.cos(yaw), np.sin(yaw)
    return ((abs(dx*c + dy*s) <= length/2) & (abs(dy*c - dx*s) <= width/2)
            & (abs(dz) <= height/2))


def distances(src, target):
    if not len(target):
        return np.full(len(src), np.inf)
    return cKDTree(target).query(src)[0]


def measure(ds, info, real, gen, selections, radius):
    frame = info['point_cloud']['lidar_idx']
    ann = info['annos']
    # Both sensors independently project to the rectified camera frame.
    cam = ds.get_diffusion_lidar_points(frame, info['image']['image_shape'])
    lidar = ds.get_calib(frame).rect_to_lidar(cam)
    for c, name in enumerate(cfg.CLASS_NAMES):
        _, ignore, _, _ = vod_utils.clean_data(ann, {'name': []}, c, 0)
        for j in np.flatnonzero(np.asarray(ignore) == 0):
            box = ann['gt_boxes_lidar'][j]
            x, _, z = ann['location'][j]
            ref = lidar[inside(lidar, box)]
            src = real[inside(real, box)]
            in_box = inside(gen, box)
            pts = gen[in_box]
            near = distances(pts, ref)
            covered = distances(ref, src) <= radius
            for mode, keep in selections.items():
                use = keep[in_box]
                added = (distances(ref, pts[use]) <= radius) & ~covered
                yield dict(frame=frame, gt_index=int(j), category=name, depth=float(z),
                           roi=int(abs(x) <= 4 and z <= 25), mode=mode,
                           source=len(src), generated=int(use.sum()), lidar=len(ref),
                           near=int((near[use] <= radius).sum()), covered=int(covered.sum()),
                           added=int(added.sum()))


def summarize(rows, mode, area, name):
    group = [r for r in rows if r['mode'] == mode and r['category'] == name
             and (area == 'EAA' or r['roi'])]
    valid = [r for r in group if r['lidar']]
    def mean(values):
        return float(np.mean(values)) if values else None
    total = sum(r['generated'] for r in valid)
    return dict(objects=len(group), with_lidar=len(valid),
                gen_per_object=mean([r['generated'] for r in group]),
                object_hit=mean([r['generated'] > 0 for r in group]),
                surface_precision=sum(r['near'] for r in valid)/total if total else None,
                source_coverage=mean([r['covered']/r['lidar'] for r in valid]),
                added_coverage=mean([r['added']/r['lidar'] for r in valid]))


def point_masks(batch, logits, seed):
    points = batch['points']
    generated = points[points[:, -2] <= .5]
    meta = batch['diffusion_groups'][0]
    n = len(generated)
    empty = torch.zeros(n, dtype=torch.bool, device=points.device)
    if not n:
        return {k: empty for k in MODES}
    if not torch.equal(generated[:, 1:4], meta['generated_xyz']) or logits.numel() != n:
        raise ValueError('Reader points and quality logits must align')
    supported = generated[:, 8:16].sum(1) > 0
    k = int(supported.sum())
    confidence = logits.flatten().sigmoid() * meta['geometry_score']
    rng = torch.Generator(device=points.device).manual_seed(seed)
    random = empty.clone()
    random[torch.randperm(n, generator=rng, device=points.device)[:k]] = True
    quality = empty.clone()
    quality[confidence.topk(k).indices] = True
    return dict(full=~empty, real=empty, mask=supported, random=random,
                quality=quality, outside_mask=~supported)


def replay(batch, cached, keep):
    points, meta = cached
    measured = points[:, -2] > .5
    selected = measured.clone()
    selected[~measured] = keep
    batch['points'] = points[selected]
    # source_index still refers to the full anchor table.
    batch['diffusion_groups'] = [None if meta is None else {
        key: val if key in ('anchor_xyz', 'anchor_attributes') else val[keep]
        for key, val in meta.items()}]
    return batch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', required=True)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=0)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--radius', type=float, default=.2)
    parser.add_argument('--modes', nargs='+', choices=MODES + tuple(SOFT), default=list(MODES))
    args = parser.parse_args()
    if args.frames < 0 or args.radius <= 0:
        parser.error('Use frames >= 0 and radius > 0')
    modes = list(dict.fromkeys(['full'] + args.modes))
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.DATA_CONFIG.PILOT_VAL_FRAMES = args.frames
    world = int(os.environ.get('WORLD_SIZE', 1))
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    if world > 1:
        dist.init_process_group('gloo', timeout=timedelta(hours=2))
    rank = dist.get_rank() if world > 1 else 0
    torch.set_num_threads(2)
    common_utils.set_random_seed(666)
    out = args.output
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    logger = common_utils.create_logger(out / (f'rank{rank}.log' if rank else 'evaluation.log'))
    ds, loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, world > 1,
                                    workers=args.workers, logger=logger, training=False)
    indices = range(rank, len(ds), world)
    logger.info('Rank %d of %d: %d frames', rank, world, len(indices))
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), ds)
    model.load_params_with_optimizer(args.ckpt, to_cpu=True, logger=logger)
    model.cuda().eval()
    vfe = model.fusion_vfe
    reader = vfe.RadarVFE.reader
    generator = vfe.online_diffusion
    if not (generator.use_offline_masks and generator.use_point_set and reader.quality_enabled):
        raise ValueError('Requires masked local XYZ diffusion with Reader quality')
    predictions = {m: [] for m in modes}
    rows = []
    counts = {m: 0 for m in modes}
    # The distributed sampler pads the last batch. Ignore those extra indices.
    for i, batch in zip(indices, loader):
        info = ds.kitti_infos[i]
        frame = str(batch['frame_id'][0])
        if frame != info['point_cloud']['lidar_idx']:
            raise ValueError('Unexpected validation order')
        load_data_to_gpu(batch)
        cache = {}
        def capture(module, inputs, output):
            cache['logits'] = output.detach()
        def save_camera(module, inputs):
            cache['camera'] = dict(inputs[0])
        full = dict(batch)
        with reader.reliability.register_forward_hook(capture), vfe.RadarVFE.register_forward_pre_hook(save_camera):
            pred, _ = model(full)
        cached = full['points'], full['diffusion_groups'][0]
        masks = point_masks(full, cache.get('logits', cached[0].new_empty(0)), 666 + int(frame))
        for mode in SOFT:
            masks[mode] = masks['full']
        del full
        def rerun(keep):
            # Use the post-F2V camera features unchanged. All radar and fusion
            # layers, including occupancy, run again on the selected points.
            inputs = replay(dict(cache['camera']), cached, keep)
            with patch.object(vfe.ImageVFE.ffn, 'forward', lambda x: x), \
                    patch.object(generator, 'forward', lambda x: x), \
                    patch.object(vfe.ImageVFE.f2v, 'forward', lambda x: x):
                return model(inputs)[0]
        if i == rank:
            check = rerun(masks['full'])
            for key in ('pred_boxes', 'pred_labels', 'pred_scores'):
                torch.testing.assert_close(check[0][key], pred[0][key], rtol=1e-5, atol=1e-5)
        for mode in modes:
            keep = masks[mode]
            counts[mode] += int(keep.sum())
            if mode != 'full':
                pooling = soft_pooling(reader, masks['mask'], SOFT[mode]) if mode in SOFT else nullcontext()
                with pooling:
                    pred = rerun(keep)
            predictions[mode].extend(ds.generate_prediction_dicts(batch, pred, cfg.CLASS_NAMES))
        points = cached[0].cpu().numpy()
        is_real = points[:, -2] > .5
        rows.extend(measure(ds, info, points[is_real, 1:4], points[~is_real, 1:4],
                            {m: masks[m].cpu().numpy() for m in modes}, args.radius))
        del cached, pred, cache
        done = i // world + 1
        if done == 1 or done % 50 == 0 or done == len(indices):
            logger.info('Rank %d evaluated %d/%d frames, generated counts %s', rank, done, len(indices), counts)
    if world > 1:
        shard = out/f'part{rank}.pkl'
        with shard.open('wb') as f:
            pickle.dump((predictions, rows, counts), f)
        dist.barrier()
        if rank == 0:
            predictions = {m: [None]*len(ds) for m in modes}
            rows = []
            counts = {m: 0 for m in modes}
            for r in range(world):
                with (out/f'part{r}.pkl').open('rb') as f:
                    preds, records, totals = pickle.load(f)
                rows.extend(records)
                for m in modes:
                    predictions[m][r::world] = preds[m]
                    counts[m] += totals[m]
            for preds in predictions.values():
                if any(x['frame_id'] != info['point_cloud']['lidar_idx']
                       for x, info in zip(preds, ds.kitti_infos)):
                    raise ValueError('Merged predictions out of order')
        dist.barrier()
        dist.destroy_process_group()
        if rank:
            return
    if rows:
        with (out/'objects.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    report = dict(checkpoint=args.ckpt, config=args.cfg_file, frames=len(ds),
                  radius_m=args.radius, modes={})
    for mode in modes:
        with (out/f'{mode}.pkl').open('wb') as f:
            pickle.dump(predictions[mode], f)
    for mode in modes:
        result = dict(generated_per_frame=counts[mode]/len(ds), geometry={
            area: {name: summarize(rows, mode, area, name) for name in cfg.CLASS_NAMES}
            for area in ('EAA', 'ROI')})
        if not args.frames:
            text, metrics = ds.evaluation(predictions[mode], cfg.CLASS_NAMES)
            result['AP'] = {k: float(v) for k,v in metrics.items() if '/' in k}
            logger.info('%s\n%s', mode, text)
        report['modes'][mode] = result
        (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    with (out/'summary.csv').open('w') as stream:
        writer = None
        for mode, result in report['modes'].items():
            for area, classes in result['geometry'].items():
                for name, values in classes.items():
                    ap = result.get('AP', {})
                    row = dict(mode=mode, area=area, category=name,
                               generated_per_frame=result['generated_per_frame'], **values,
                               AP11=ap.get(f'{area}/{name}_AP11'), AP40=ap.get(f'{area}/{name}_AP40'),
                               mAP11=ap.get(f'{area}/mAP11'), mAP40=ap.get(f'{area}/mAP40'))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
    logger.info('Finished. Results in %s', out)


if __name__ == '__main__':
    main()
