"""Offline training-split audit of LiDAR coverage and virtual pillar coverage.

Runs the frozen checkpoint generator on evenly spaced train frames. LiDAR/GT
are read after generation, only for diagnostics. Tests a gated inverse-depth
triangle interpolation teacher with held-out LiDAR pixels; this is an offline
proposal, not an installed training target or an inference input.
"""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from scipy.spatial import Delaunay, QhullError, cKDTree
import torch
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.utils.calibration_kitti import Calibration
from pcdet.utils.object3d_kitti import get_objects_from_label
from diffusion_online.geometry import lidar_depth_targets, camera_rays, ray_shift_bounds


def object_ids(xyz_camera, objects):
    labels = np.full(len(xyz_camera), -1, np.int32)
    for index, obj in enumerate(objects):
        delta = xyz_camera - obj.loc
        cosine, sine = np.cos(obj.ry), np.sin(obj.ry)
        x = delta[:, 0] * cosine - delta[:, 2] * sine
        z = delta[:, 0] * sine + delta[:, 2] * cosine
        inside = ((np.abs(x) <= obj.l / 2) & (np.abs(z) <= obj.w / 2) &
                  (delta[:, 1] >= -obj.h) & (delta[:, 1] <= 0))
        labels[(labels < 0) & inside] = index
    return labels


def interpolate_teacher(pixels, depths, queries, max_edge=12., max_spread=2.):
    target = np.zeros(len(queries), np.float64)
    accepted = np.zeros(len(queries), bool)
    if len(pixels) < 4:
        return target, accepted
    try:
        tri = Delaunay(pixels)
    except QhullError:
        return target, accepted
    simplex = tri.find_simplex(queries)
    possible = np.flatnonzero(simplex >= 0)
    if not len(possible):
        return target, accepted
    indices = simplex[possible]
    vertices = tri.simplices[indices]
    xy, z = pixels[vertices], depths[vertices]
    edges = np.stack([np.linalg.norm(xy[:, i] - xy[:, j], axis=1)
                      for i, j in [(0, 1), (0, 2), (1, 2)]], axis=1)
    good = (edges.max(1) <= max_edge) & (np.ptp(z, axis=1) <= max_spread)
    bary = np.einsum('nij,nj->ni', tri.transform[indices, :2],
                     queries[possible] - tri.transform[indices, 2])
    bary = np.column_stack([bary, 1 - bary.sum(1)])
    predicted = 1 / (bary / z).sum(1)
    good &= np.isfinite(predicted) & (predicted > .1)
    target[possible[good]] = predicted[good]
    accepted[possible[good]] = True
    return target, accepted


def rasterized_lidar(frame, root, shape):
    h, w = shape
    calibration = Calibration(root / 'calib' / f'{frame}.txt')
    xyz = np.fromfile(root / 'velodyne' / f'{frame}.bin', np.float32).reshape(-1, 4)[:, :3]
    camera = calibration.lidar_to_rect(xyz)
    uv, depth = calibration.lidar_to_img(xyz)
    px = np.rint(uv).astype(np.int64)
    valid = (np.isfinite(uv).all(1) & np.isfinite(depth) & (depth > .1) &
             (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h))
    px, depth, camera = px[valid], depth[valid], camera[valid]
    flat = px[:, 1] * w + px[:, 0]
    order = np.lexsort((depth, flat))
    _, first = np.unique(flat[order], return_index=True)
    chosen = order[first]
    return px[chosen], depth[chosen], camera[chosen]


def cell_set(xyz, size, point_range):
    xy = np.floor((xyz[:, :2] - point_range[:2]) / size).astype(np.int64)
    return set(map(tuple, xy.tolist()))


def feasible_first_targets(depth_map, queries, prior, lower, upper, radius):
    """Research-only matcher: filter unreachable depths before choosing pixels."""
    h, w = depth_map.shape
    centers = np.rint(queries).astype(int)
    yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
    px, py = centers[:, :1] + xx.ravel(), centers[:, 1:] + yy.ravel()
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    px, py = px.clip(0, w-1), py.clip(0, h-1)
    z = depth_map[py, px]
    gap2 = (px - queries[:, :1])**2 + (py - queries[:, 1:])**2
    delta = z - prior[:, None]
    available = (inside & (z > 0) & (gap2 <= radius**2) &
                 (delta >= lower[:, None]) & (delta <= upper[:, None]))
    distances = np.where(available, gap2, np.inf)
    best = distances.argmin(1)
    rows = np.arange(len(queries))
    valid = np.isfinite(distances[rows, best])
    span = np.where(available, z, -np.inf).max(1) - np.where(available, z, np.inf).min(1)
    valid &= span <= 2.
    return z[rows, best], valid, (py * w + px)[rows, best]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', required=True)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=64)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = cfg_from_yaml_file(args.cfg_file, EasyDict())
    path = ROOT / 'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py'
    spec = importlib.util.spec_from_file_location('supervision_audit_generator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.OnlineRadarDiffusion(config.MODEL.FusionVFE.OnlineDiffusion,
                                      config.DATA_CONFIG.POINT_CLOUD_RANGE).eval()
    checkpoint = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    prefix = 'fusion_vfe.online_diffusion.'
    model.load_state_dict({k[len(prefix):]: v for k, v in checkpoint['model_state'].items()
                           if k.startswith(prefix)}, strict=True)
    del checkpoint
    radar_root = ROOT / config.DATA_CONFIG.DATA_PATH / 'training'
    lidar_root = ROOT / config.DATA_CONFIG.DATA_LIDAR_PATH / 'training'
    ids = (ROOT / config.DATA_CONFIG.DATA_PATH / 'ImageSets/train.txt').read_text().split()
    selected = np.linspace(0, len(ids) - 1, min(args.frames, len(ids))).round().astype(int)
    point_range = np.array(config.DATA_CONFIG.POINT_CLOUD_RANGE)
    rows, totals = [], Counter()
    holdout_errors = {key: [] for key in ('nearest2', 'surface', 'common_nearest2', 'common_surface',
        'bounded_nearest2', 'bounded_nearest4', 'bounded_nearest6', 'bounded_surface',
        'bounded_feasible_first2', 'bounded_feasible_first4', 'bounded_feasible_first6')}
    residuals = []
    for frame_number, index in enumerate(selected):
        frame = ids[index]
        image = np.asarray(Image.open(radar_root / 'image_2' / f'{frame}.jpg'), np.float32) / 255
        h, w = image.shape[:2]
        calibration = Calibration(radar_root / 'calib' / f'{frame}.txt')
        raw = np.fromfile(radar_root / 'velodyne' / f'{frame}.bin', np.float32).reshape(-1, 7)
        uv, z = calibration.lidar_to_img(raw[:, :3])
        keep = ((uv >= [0, 0]) & (uv < [w, h])).all(1) & (z > 0)
        keep &= ((raw[:, :3] >= point_range[:3]) & (raw[:, :3] < point_range[3:])).all(1)
        raw = raw[keep]
        points = np.ones((len(raw), 18), np.float32)
        points[:, 0], points[:, 1:8] = 0, raw
        r2c = np.eye(4, dtype=np.float32)
        r2c[:3, :3], r2c[:3, 3] = calibration.R0 @ calibration.V2C[:, :3], calibration.R0 @ calibration.V2C[:, 3]
        with np.load(ROOT / config.DATA_CONFIG.ONLINE_MASK_DIR / f'{frame}.npz') as masks:
            score, classes = masks['soft_score'].astype(np.float32), masks['class_id'].astype(np.int64)
        batch = dict(points=torch.from_numpy(points), batch_size=1, frame_id=[frame],
            images=torch.from_numpy(image).permute(2, 0, 1)[None], image_shape=torch.tensor([[h, w]]),
            lidar_aug_matrix=torch.eye(4)[None], trans_lidar_to_cam=torch.from_numpy(r2c)[None],
            trans_cam_to_img=torch.from_numpy(calibration.P2)[None],
            diffusion_mask_score_map=torch.from_numpy(score)[None],
            diffusion_mask_class_map=torch.from_numpy(classes)[None])
        with torch.no_grad():
            meta = model(batch)['diffusion_groups'][0]
        if meta is None:
            continue
        # Privileged data starts here, after the generator has finished.
        objects = [obj for obj in get_objects_from_label(radar_root / 'label_2' / f'{frame}.txt')
                   if obj.cls_type in ('Car', 'Pedestrian', 'Cyclist')]
        pixels, depths, lidar_camera = rasterized_lidar(frame, lidar_root, (h, w))
        lidar_ids = object_ids(lidar_camera, objects)
        depth_map = np.zeros((h, w), np.float32)
        id_map = np.full((h, w), -1, np.int32)
        depth_map[pixels[:, 1], pixels[:, 0]] = depths
        id_map[pixels[:, 1], pixels[:, 0]] = lidar_ids
        query = meta['image_uv']
        prior = meta['prior_camera_depth'].numpy()
        source = meta['anchor_xyz'][meta['source_index']].numpy()
        source_ids = object_ids(calibration.lidar_to_rect(source), objects)
        origin, direction = camera_rays(query, batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0])
        low, high, ray_valid = ray_shift_bounds(origin, direction, torch.from_numpy(prior),
                                               torch.from_numpy(source).norm(dim=1), 3., 2.)
        low, high = low.numpy(), high.numpy()
        row = Counter(frame=frame, candidates=len(prior), raw_points=len(raw))
        for radius in (1, 2, 4, 6):
            target, found, consistent, _, target_index = lidar_depth_targets(
                torch.from_numpy(depth_map), query, radius, 2.)
            target, found, consistent, target_index = [x.numpy() for x in (target, found, consistent, target_index)]
            delta = target - prior
            reachable = (delta >= low) & (delta <= high) & ray_valid.numpy()
            matched = consistent & reachable
            target_ids = id_map.reshape(-1)[target_index]
            fg = source_ids >= 0
            row.update({f'r{radius}_found': int(found.sum()), f'r{radius}_ambiguous': int((found & ~consistent).sum()),
                f'r{radius}_matched': int(matched.sum()), f'r{radius}_fg_matched': int((matched & fg).sum()),
                f'r{radius}_fg_same_box': int((matched & fg & (target_ids == source_ids)).sum())})
            row[f'r{radius}_unique_targets'] = int(np.unique(target_index[matched]).size)
            if radius in (2, 4, 6):
                _, feasible, feasible_index = feasible_first_targets(depth_map, query.numpy(), prior, low, high, radius)
                feasible_ids = id_map.reshape(-1)[feasible_index]
                row[f'r{radius}_feasible_first_matched'] = int(feasible.sum())
                row[f'r{radius}_feasible_first_unique_targets'] = int(np.unique(feasible_index[feasible]).size)
                row[f'r{radius}_feasible_first_fg_matched'] = int((feasible & fg).sum())
                row[f'r{radius}_feasible_first_fg_same_box'] = int((feasible & fg & (feasible_ids == source_ids)).sum())
            if radius == 2:
                baseline_matched = matched
                row['unreachable'] = int((consistent & ~reachable).sum())
                row['rejected_fg'] = int((consistent & ~reachable & fg).sum())
                row['rejected_fg_same_box'] = int((consistent & ~reachable & fg & (target_ids == source_ids)).sum())
                residuals.extend(np.abs(delta[consistent & ~reachable]).tolist())
                target_xyz = origin.numpy() + direction.numpy() * target[:, None]
                range_bad = np.abs(np.linalg.norm(target_xyz, axis=1) - np.linalg.norm(source, axis=1)) > 2
                displacement_bad = np.linalg.norm(direction.numpy() * delta[:, None], axis=1) > 3
                for reason, mask in [('range_only', range_bad & ~displacement_bad),
                                     ('displacement_only', displacement_bad & ~range_bad),
                                     ('range_and_displacement', range_bad & displacement_bad)]:
                    row['rejected_' + reason] = int((consistent & ~reachable & mask).sum())
        plane_depth, plane_valid = interpolate_teacher(pixels.astype(float), depths, query.numpy())
        plane_delta = plane_depth - prior
        plane_matched = plane_valid & (plane_delta >= low) & (plane_delta <= high) & ray_valid.numpy()
        plane_xyz = origin.numpy() + direction.numpy() * plane_depth[:, None]
        plane_ids = object_ids(calibration.lidar_to_rect(plane_xyz), objects)
        row['surface_supported'] = int(plane_valid.sum())
        row['surface_matched'] = int(plane_matched.sum())
        row['surface_new_matched'] = int((plane_matched & ~baseline_matched).sum())
        row['union_matched'] = int((plane_matched | baseline_matched).sum())
        row['surface_fg_matched'] = int((plane_matched & (source_ids >= 0)).sum())
        row['surface_fg_same_box'] = int((plane_matched & (source_ids >= 0) & (plane_ids == source_ids)).sum())
        generated = meta['generated_xyz'].numpy()
        generated_ids = object_ids(calibration.lidar_to_rect(generated), objects)
        raw_ids = object_ids(calibration.lidar_to_rect(raw[:, :3]), objects)
        anchor_ids = object_ids(calibration.lidar_to_rect(meta['anchor_xyz'].numpy()), objects)
        for cls in ('Car', 'Pedestrian', 'Cyclist'):
            obj_ids = [i for i, obj in enumerate(objects) if obj.cls_type == cls]
            source_class = np.isin(source_ids, obj_ids)
            row[f'{cls}_objects'] = len(obj_ids)
            row[f'{cls}_raw_supported_objects'] = sum(bool((raw_ids == i).any()) for i in obj_ids)
            row[f'{cls}_anchor_supported_objects'] = sum(bool((anchor_ids == i).any()) for i in obj_ids)
            row[f'{cls}_generated_supported_objects'] = sum(bool((generated_ids == i).any()) for i in obj_ids)
            row[f'{cls}_source_candidates'] = int(source_class.sum())
            row[f'{cls}_direct_matched'] = int((baseline_matched & source_class).sum())
            row[f'{cls}_union_matched'] = int(((baseline_matched | plane_matched) & source_class).sum())
        # Spatial support of the actual bilinear scatter at the 160x160 head.
        # These are potential support cells, irrespective of learned values.
        support = np.zeros((160, 160), bool)
        xy = np.concatenate([generated[:, :2], meta['anchor_xyz'].numpy()[:, :2]])
        uv_bev = (xy - point_range[:2]) * 160 / (point_range[3:5] - point_range[:2]) - .5
        lower_bev = np.floor(uv_bev).astype(int)
        for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
            px, py = lower_bev[:, 0] + dx, lower_bev[:, 1] + dy
            valid = (px >= 0) & (px < 160) & (py >= 0) & (py < 160)
            support[py[valid], px[valid]] = True
        for obj in objects:
            center = obj.loc.copy();center[1] -= obj.h / 2
            radar_center = calibration.rect_to_lidar(center[None])[0]
            cell = np.rint((radar_center[:2] - point_range[:2]) * 159 /
                           (point_range[3:5] - point_range[:2])).astype(int)
            x, y = cell
            if not (0 <= x < 160 and 0 <= y < 160):
                continue
            row[f'{obj.cls_type}_center_in_range'] += 1
            for radius in (0, 1, 2):
                row[f'{obj.cls_type}_center_supported_r{radius}'] += int(
                    support[max(0, y-radius):min(160, y+radius+1),
                            max(0, x-radius):min(160, x+radius+1)].any())
        for size in (.16, .32):
            raw_cells = cell_set(raw[:, :3], size, point_range)
            generated_cells = cell_set(generated, size, point_range)
            row[f'cells_{size}_raw'] = len(raw_cells)
            row[f'cells_{size}_generated'] = len(generated_cells)
            row[f'cells_{size}_new'] = len(generated_cells - raw_cells)
            car_ids = [i for i, obj in enumerate(objects) if obj.cls_type == 'Car']
            car_cells = cell_set(generated[np.isin(generated_ids, car_ids)], size, point_range)
            row[f'cells_{size}_new_in_car'] = len(car_cells - raw_cells)
        historical = meta['source_scan_id'].numpy() != 0
        for name, mask in [('current', ~historical), ('historical', historical)]:
            row[name + '_candidates'] = int(mask.sum())
            row[name + '_matched'] = int((mask & baseline_matched).sum())
        # Hold out actual LiDAR measurements to quantify interpolation errors,
        # rather than evaluating a pseudo-label against the points that fit it.
        rng = np.random.default_rng(20261017 + int(frame))
        order = rng.permutation(len(depths));n_test = min(len(depths) // 5, 3000)
        test_ids, train_ids = order[:n_test], order[n_test:]
        sparse_depth = np.zeros_like(depth_map)
        sparse_depth[pixels[train_ids, 1], pixels[train_ids, 0]] = depths[train_ids]
        target, _, consistent, _, _ = lidar_depth_targets(torch.from_numpy(sparse_depth),
            torch.from_numpy(pixels[test_ids].astype(np.float32)), 2, 2.)
        nearest, nearest_valid = target.numpy(), consistent.numpy()
        surface, surface_valid = interpolate_teacher(pixels[train_ids].astype(float), depths[train_ids],
                                                     pixels[test_ids].astype(float))
        truth = depths[test_ids]
        common = nearest_valid & surface_valid
        row['holdout_total'] = len(test_ids)
        for name, predicted, valid in [('nearest2', nearest, nearest_valid), ('surface', surface, surface_valid)]:
            error = np.abs(predicted - truth)
            holdout_errors[name].extend(error[valid].tolist())
            holdout_errors['common_' + name].extend(error[common].tolist())
            row['holdout_' + name + '_accepted'] = int(valid.sum())
        # Query known LiDAR rays near existing anchors. This tests the proposed
        # extra TRAINING queries and label accuracy under the same geometry bounds.
        query_uv = torch.from_numpy(pixels[test_ids].astype(np.float32))
        lidar_radar = calibration.rect_to_lidar(lidar_camera[test_ids])
        anchor_xyz = meta['anchor_xyz'].numpy()
        distances, sources = cKDTree(anchor_xyz).query(lidar_radar)
        source_xyz = anchor_xyz[sources]
        source_r = np.linalg.norm(source_xyz, axis=1)
        qo, qd = camera_rays(query_uv, batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0])
        aa = qd.square().sum(1);bb = (qd * qo).sum(1)
        discriminant = bb.square() - aa * (qo.square().sum() - torch.from_numpy(source_r).square())
        query_prior = (-bb + discriminant.clamp_min(0).sqrt()) / aa
        qlo, qhi, qvalid = ray_shift_bounds(qo, qd, query_prior, torch.from_numpy(source_r), 3., 2.)
        truth_delta = torch.from_numpy(truth) - query_prior
        cosine = (source_xyz * lidar_radar).sum(1) / (
            np.linalg.norm(source_xyz, axis=1) * np.linalg.norm(lidar_radar, axis=1)).clip(1e-8)
        eligible = ((truth_delta >= qlo) & (truth_delta <= qhi) & qvalid & (discriminant >= 0)).numpy()
        eligible &= (distances <= 3) & (cosine >= np.cos(np.deg2rad(3)))
        row['extra_lidar_query_pool'] = int(eligible.sum())
        row['extra_lidar_query_pool_fg'] = int((eligible & (lidar_ids[test_ids] >= 0)).sum())
        for radius in (2, 4, 6):
            qt, _, qc, _, _ = lidar_depth_targets(torch.from_numpy(sparse_depth), query_uv, radius, 2.)
            delta = qt - query_prior
            valid = eligible & qc.numpy() & ((delta >= qlo) & (delta <= qhi)).numpy()
            holdout_errors[f'bounded_nearest{radius}'].extend(np.abs(qt.numpy()[valid] - truth[valid]).tolist())
            row[f'bounded_nearest{radius}_accepted'] = int(valid.sum())
            predicted, accepted, _ = feasible_first_targets(sparse_depth, query_uv.numpy(),
                query_prior.numpy(), qlo.numpy(), qhi.numpy(), radius)
            valid = eligible & accepted
            holdout_errors[f'bounded_feasible_first{radius}'].extend(np.abs(predicted[valid] - truth[valid]).tolist())
            row[f'bounded_feasible_first{radius}_accepted'] = int(valid.sum())
        delta = surface - query_prior.numpy()
        valid = eligible & surface_valid & (delta >= qlo.numpy()) & (delta <= qhi.numpy())
        holdout_errors['bounded_surface'].extend(np.abs(surface[valid] - truth[valid]).tolist())
        row['bounded_surface_accepted'] = int(valid.sum())
        counts = {k: int(v) for k, v in row.items() if k != 'frame'}
        totals.update(counts)
        rows.append({'frame': frame, **counts})
        if frame_number % 8 == 0 or frame_number + 1 == len(selected):
            print(json.dumps({'progress': frame_number + 1, 'frame': frame, 'candidates': len(prior),
                'direct': row['r2_matched'], 'union': row['union_matched']}), flush=True)
    quality = {name: {'count': len(errors), 'mae_m': float(np.mean(errors)),
        'p95_m': float(np.quantile(errors, .95)), 'over_1m_fraction': float((np.array(errors) > 1).mean())}
        for name, errors in holdout_errors.items() if errors}
    report = {'split': 'train', 'frames': len(rows), 'checkpoint': str(args.ckpt),
              'surface_parameters': {'max_edge_px': 12, 'max_depth_spread_m': 2},
              'totals': dict(totals), 'heldout_quality': quality,
              'rejected_residual_abs_quantiles_m': dict(zip(['p25', 'p50', 'p75', 'p90'],
                  map(float, np.quantile(residuals, [.25, .5, .75, .9])))), 'per_frame': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print('SUMMARY', json.dumps({k: v for k, v in report.items() if k != 'per_frame'}), flush=True)


if __name__ == '__main__':
    main()
