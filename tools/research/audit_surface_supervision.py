"""CPU audit of incremental surface labels and held-out measured depth.

Generation uses only radar/images. Surface teachers run afterwards. Withheld
pixels are removed from every teacher input before checking raw measured XYZ.
Random pixels and image-row bands are diagnostics, not physical LiDAR ring IDs.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.utils.calibration_kitti import Calibration
from diffusion_online.geometry import lidar_depth_targets, normalized_match_weights, camera_rays, ray_shift_bounds
from diffusion_online.lidar_teacher import local_depth_teacher, cap_support_mass
from diffusion_online.surface_teacher import local_surface_teacher, rasterize_depth_and_surface


def error_stats(values):
    x = np.asarray(values, float)
    return dict(count=len(x), mae_m=float(x.mean()) if len(x) else None,
        p95_m=float(np.quantile(x, .95)) if len(x) else None,
        over_1m_fraction=float((x > 1).mean()) if len(x) else None)


def load_frame(config, frame):
    root = ROOT / config.DATA_CONFIG.DATA_PATH / 'training'
    lidar_root = ROOT / config.DATA_CONFIG.DATA_LIDAR_PATH / 'training'
    image = np.asarray(Image.open(root / 'image_2' / f'{frame}.jpg'), np.float32) / 255
    h, w = image.shape[:2]
    calibration = Calibration(root / 'calib' / f'{frame}.txt')
    raw = np.fromfile(root / 'velodyne' / f'{frame}.bin', np.float32).reshape(-1, 7)
    uv, z = calibration.lidar_to_img(raw[:, :3])
    pc = np.asarray(config.DATA_CONFIG.POINT_CLOUD_RANGE)
    keep = (((uv >= [0, 0]) & (uv < [w, h])).all(1) & (z > 0) &
            ((raw[:, :3] >= pc[:3]) & (raw[:, :3] < pc[3:])).all(1))
    raw = raw[keep]
    points = np.ones((len(raw), 18), np.float32)
    points[:, 0], points[:, 1:8] = 0, raw
    r2c = np.eye(4, dtype=np.float32)
    r2c[:3, :3] = calibration.R0 @ calibration.V2C[:, :3]
    r2c[:3, 3] = calibration.R0 @ calibration.V2C[:, 3]
    with np.load(ROOT / config.DATA_CONFIG.ONLINE_MASK_DIR / f'{frame}.npz') as masks:
        score = masks['soft_score'].astype(np.float32)
        classes = masks['class_id'].astype(np.int64)
    batch = dict(points=torch.from_numpy(points), batch_size=1, frame_id=[frame],
        images=torch.from_numpy(image).permute(2, 0, 1)[None], image_shape=torch.tensor([[h, w]]),
        lidar_aug_matrix=torch.eye(4)[None], trans_lidar_to_cam=torch.from_numpy(r2c)[None],
        trans_cam_to_img=torch.from_numpy(calibration.P2)[None],
        diffusion_mask_score_map=torch.from_numpy(score)[None],
        diffusion_mask_class_map=torch.from_numpy(classes)[None])
    return batch, lidar_root, (h, w)


def references(depth, uv, prior, lower, upper, inside):
    target, _, consistent, pw, pi = lidar_depth_targets(depth, uv, 2, 2.)
    direct = consistent & inside & (target - prior >= lower) & (target - prior <= upper)
    direct_weight = normalized_match_weights(pw, pi, direct)
    weak = local_depth_teacher(depth, uv, prior, lower, upper, 'reachable6')
    valid = weak['valid'] & inside & ~direct
    weight, _ = cap_support_mass(weak['quality'], weak['support_ids'], weak['support_weights'],
                                valid, pi[direct], direct_weight[direct])
    used = (weak['support_weights'] * weight[:, None]) > 0
    reserve_ids = torch.cat((pi[direct], weak['support_ids'][used]))
    reserve_weight = torch.cat((direct_weight[direct], (weak['support_weights'] * weight[:, None])[used]))
    return direct, valid, reserve_ids, reserve_weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', default='tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_quality.yaml')
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=32)
    parser.add_argument('--holdout_queries', type=int, default=512)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    config = cfg_from_yaml_file(args.cfg_file, EasyDict())
    spec = importlib.util.spec_from_file_location('surface_audit_generator', ROOT / 'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.OnlineRadarDiffusion(config.MODEL.FusionVFE.OnlineDiffusion,
                                       config.DATA_CONFIG.POINT_CLOUD_RANGE).eval()
    model.collect_pilot_diagnostics = True
    state = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    prefix = 'fusion_vfe.online_diffusion.'
    model.load_state_dict({k[len(prefix):]:v for k,v in state['model_state'].items() if k.startswith(prefix)}, strict=True)
    del state
    ids = (ROOT / config.DATA_CONFIG.DATA_PATH / 'ImageSets/val.txt').read_text().split()
    selected = [ids[int(i)] for i in np.linspace(0, len(ids) - 1, min(args.frames, len(ids))).round()]
    surface_args = {k.lower():v for k,v in model.surface_cfg.items() if k not in ('ENABLED', 'WEIGHT', 'WARMUP_STEPS')}
    rows, arrays = [], []
    holds = {mode:dict(queries=0, eligible=0, accepted=0, reachable_reference=0,
                      errors=[], feasible_errors=[]) for mode in ['random20', 'rowbands25']}
    with torch.no_grad():
        for frame_index, frame in enumerate(selected):
            batch, lidar_root, shape = load_frame(config, frame)
            model(batch)
            rec = model.pilot_frames[0]
            # Read privileged data only after model inference.
            lc = Calibration(lidar_root / 'calib' / f'{frame}.txt')
            xyz = np.fromfile(lidar_root / 'velodyne' / f'{frame}.bin', np.float32).reshape(-1, 4)[:, :3]
            luv, z = lc.lidar_to_img(xyz)
            depth, records = rasterize_depth_and_surface(luv, lc.lidar_to_rect(xyz), shape)
            # Verify the old depth-map values remain exactly the same.
            old_depth = np.full(shape, np.inf, np.float32)
            finite = np.isfinite(luv).all(1) & np.isfinite(z)
            px = np.rint(np.where(np.isfinite(luv), luv, -1)).astype(int)
            in_image = finite & (z > .1) & ((px >= [0, 0]) & (px < [shape[1], shape[0]])).all(1)
            np.minimum.at(old_depth, (px[in_image, 1], px[in_image, 0]), z[in_image])
            old_depth[~np.isfinite(old_depth)] = 0
            np.testing.assert_array_equal(depth, old_depth)
            depth, records = torch.from_numpy(depth), torch.from_numpy(records)
            uv, prior, lo, hi = (rec[k] for k in ['uv', 'prior_depth', 'lower', 'upper'])
            direct, weak, reserve_ids, reserve_weight = references(depth, uv, prior, lo, hi, rec['inside'])
            eligible = rec['inside'] & ~direct & ~weak
            indices = eligible.nonzero(as_tuple=True)[0]
            teacher = local_surface_teacher(records, shape, uv[indices], prior[indices], lo[indices], hi[indices],
                                            batch['trans_cam_to_img'][0], **surface_args)
            weight, stats = cap_support_mass(teacher['quality'], teacher['support_ids'], teacher['support_weights'],
                                            teacher['valid'], reserve_ids, reserve_weight)
            count = int(teacher['valid'].sum())
            row = dict(frame=frame, generated=int(rec['inside'].sum()), direct=int(direct.sum()), weak=int(weak.sum()),
                       eligible=len(indices), surface=count, positive=int((weight > 0).sum()), mass=stats['effective_mass'],
                       max_pixel_mass=stats['max_pixel_mass'])
            rows.append(row)
            arrays.append(np.column_stack([np.full(len(indices), frame_index), indices.numpy(),
                teacher['valid'].numpy(), weight.numpy(), teacher['target'].numpy(), teacher['rmse'].numpy(),
                teacher['depth_uncertainty'].numpy(), teacher['quality'].numpy()]))
            rng = np.random.default_rng(20261019 + int(frame))
            # Full withheld points are removed; only query sampling is capped.
            for mode in holds:
                if mode == 'random20':
                    withheld = rng.random(len(records)) < .2
                else:
                    withheld = ((records[:, 0].long().numpy() // shape[1]) % 12) < 3
                support_records = records[~withheld]
                query_records = records[withheld]
                if len(query_records) > args.holdout_queries:
                    query_records = query_records[np.sort(rng.choice(len(query_records), args.holdout_queries, replace=False))]
                if not len(query_records):
                    continue
                p2 = batch['trans_cam_to_img'][0]
                projected = torch.cat((query_records[:, 1:], torch.ones(len(query_records), 1)), 1) @ p2.T
                query_uv = projected[:, :2] / query_records[:, 3:4]
                distance, nearest = torch.cdist(query_uv[None], uv[None])[0].min(1)
                query_prior = prior[nearest]
                origin, ray = camera_rays(query_uv, batch['trans_lidar_to_cam'][0], p2)
                qlo, qhi, valid_ray = ray_shift_bounds(origin, ray, query_prior,
                    rec['source_xyz'][nearest].norm(dim=1), model.max_residual_m, model.range_tolerance)
                valid_ray &= distance <= 12
                query_depth = torch.zeros(shape)
                support_ids = support_records[:, 0].long()
                query_depth.flatten()[support_ids] = support_records[:, 3]
                qdirect, qweak, _, _ = references(query_depth, query_uv, query_prior, qlo, qhi, valid_ray)
                use = valid_ray & ~qdirect & ~qweak
                choose = use.nonzero(as_tuple=True)[0]
                prediction = local_surface_teacher(support_records, shape, query_uv[choose], query_prior[choose],
                    qlo[choose], qhi[choose], p2, **surface_args)
                accepted = prediction['valid']
                truth = query_records[choose, 3]
                error = (prediction['target'] - truth).abs()
                reference_reachable = ((truth - query_prior[choose] >= qlo[choose]) &
                                       (truth - query_prior[choose] <= qhi[choose]))
                report = holds[mode]
                report['queries'] += int(valid_ray.sum())
                report['eligible'] += len(choose)
                report['accepted'] += int(accepted.sum())
                report['reachable_reference'] += int((accepted & reference_reachable).sum())
                report['errors'].extend(error[accepted].tolist())
                report['feasible_errors'].extend(error[accepted & reference_reachable].tolist())
            print(json.dumps(row), flush=True)
    summary = {key:float(np.mean([row[key] for row in rows])) for key in rows[0] if key != 'frame'}
    summary['s1_fraction'] = sum(row['direct'] + row['weak'] for row in rows) / sum(row['generated'] for row in rows)
    summary['surface_union_fraction'] = sum(row['direct'] + row['weak'] + row['surface'] for row in rows) / sum(row['generated'] for row in rows)
    for mode, values in holds.items():
        values['all_accepted_errors'] = error_stats(values.pop('errors'))
        values['reachable_reference_errors'] = error_stats(values.pop('feasible_errors'))
    report = dict(config=args.cfg_file, checkpoint=str(args.ckpt), split='val', frames=selected,
                  measured_xyz_depth_map_parity='exact', means=summary, rows=rows, heldout=holds,
                  caveat='Additional surface labels are weak; holdout queries are measured pixels near radar candidates, not exact runtime holes. Image-row bands are not physical scan rings.')
    (args.output / 'results.json').write_text(json.dumps(report, indent=2))
    np.savez_compressed(args.output / 'surface_queries.npz', rows=np.concatenate(arrays),
        columns=np.array(['frame_index', 'query_index', 'valid', 'weight', 'target_m', 'plane_rmse_m', 'depth_uncertainty_m', 'raw_quality']))
    print(json.dumps(dict(means=summary, heldout=holds), indent=2), flush=True)


if __name__ == '__main__':
    main()
