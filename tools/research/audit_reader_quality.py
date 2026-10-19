"""CPU held-out-frame audit of generator geometry and reader quality ranking.

Uses the actual generator and reader feature builders; no detector/AP rerun.
LiDAR is loaded only after inference. Scores are checked only where an
independent sparse camera-Z reference is available; missing labels stay unknown.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools/research'))

import numpy as np
from PIL import Image
import torch
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.utils.calibration_kitti import Calibration
from pcdet.utils.object3d_kitti import get_objects_from_label
from diffusion_online.geometry import lidar_depth_targets
from diffusion_online.lidar_teacher import local_depth_teacher
from audit_diffusion_supervision import rasterized_lidar, object_ids


def load_class(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def metrics(error, score=None):
    error = np.asarray(error)
    if not len(error):
        return {'count': 0}
    result = dict(count=len(error), mae_m=float(error.mean()), median_m=float(np.median(error)),
                  p95_m=float(np.quantile(error, .95)), over_1m_fraction=float((error > 1).mean()),
                  within_05m_fraction=float((error < .5).mean()))
    if score is None:
        return result
    from scipy.stats import rankdata, spearmanr
    score = np.asarray(score)
    label = error < .5
    npos, nneg = int(label.sum()), int((~label).sum())
    auc = ((rankdata(score)[label].sum() - npos * (npos + 1) / 2) / (npos * nneg)
           if npos and nneg else None)
    order = np.argsort(score)
    width = max(1, len(score) // 4)
    result.update(score_mean=float(score.mean()), score_std=float(score.std()),
                  brier=float(((score - label) ** 2).mean()),
                  constant_prevalence_brier=float(label.mean() * (1 - label.mean())),
                  auroc=None if auc is None else float(auc),
                  score_error_spearman=float(spearmanr(score, error).correlation),
                  low_score_quartile_mae_m=float(error[order[:width]].mean()),
                  high_score_quartile_mae_m=float(error[order[-width:]].mean()))
    result['score_bins'] = []
    for lo in np.arange(0, 1, .1):
        use = (score >= lo) & (score < lo + .1)
        if use.any():
            result['score_bins'].append(dict(lo=round(float(lo), 1), count=int(use.sum()),
                predicted=float(score[use].mean()), observed=float(label[use].mean()),
                mae_m=float(error[use].mean())))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--epochs', type=int, nargs='+', default=[1, 15, 25])
    parser.add_argument('--frames', type=int, default=32)
    parser.add_argument('--old_run', type=Path)
    parser.add_argument('--old_epoch', type=int, default=19)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    new_config = args.run / 'hgsfusion_vod_online_diffusion_s1_quality.yaml'
    config = cfg_from_yaml_file(str(new_config), EasyDict())
    radar_root = ROOT / config.DATA_CONFIG.DATA_PATH / 'training'
    lidar_root = ROOT / config.DATA_CONFIG.DATA_LIDAR_PATH / 'training'
    info_ids = []
    for name in config.DATA_CONFIG.INFO_PATH['test']:
        with (ROOT / config.DATA_CONFIG.DATA_PATH / name).open('rb') as stream:
            info_ids.extend(str(info['point_cloud']['lidar_idx']) for info in pickle.load(stream))
    ids = sorted(set(info_ids) & set((radar_root.parent / 'ImageSets/val.txt').read_text().split()))
    selected = [ids[int(i)] for i in np.linspace(0, len(ids) - 1, min(args.frames, len(ids))).round()]
    variants = [(f'new_e{e}', new_config, args.run / f'ckpt/checkpoint_epoch_{e}.pth') for e in args.epochs]
    if args.old_run:
        variants.append((f'old_e{args.old_epoch}', args.old_run / 'hgsfusion_vod_online_diffusion_source_pillars.yaml',
                         args.old_run / f'ckpt/checkpoint_epoch_{args.old_epoch}.pth'))
    Generator = load_class('pcdet/models/backbones_3d/vfe/online_radar_diffusion.py', 'OnlineRadarDiffusion')
    Reader = load_class('pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py',
                        'SourceAwarePillarFeatureNet')
    all_rows, report, references = {}, {}, {}
    for name, cfg_path, checkpoint in variants:
        cfg = cfg_from_yaml_file(str(cfg_path), EasyDict())
        pc = np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
        generator = Generator(cfg.MODEL.FusionVFE.OnlineDiffusion, pc).eval()
        generator.collect_pilot_diagnostics = True
        rcfg = cfg.MODEL.FusionVFE.RadarBackbone.READER
        reader = Reader(rcfg.NUM_FILTERS, rcfg.PILLAR_SIZE, rcfg.PC_RANGE,
                        gate_init=rcfg.get('GENERATED_GATE_INIT', .1),
                        quality_config=rcfg.get('GEOMETRY_QUALITY')).eval()
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        for model, prefix in [(generator, 'fusion_vfe.online_diffusion.'), (reader, 'fusion_vfe.RadarVFE.reader.')]:
            model.load_state_dict({k[len(prefix):]:v for k,v in state['model_state'].items()
                                   if k.startswith(prefix)}, strict=True)
        successful = state.get('successful_optimizer_steps', state['it'])
        del state
        rows, frame_metrics = [], []
        with torch.no_grad():
            for frame_index, frame in enumerate(selected):
                image = np.asarray(Image.open(radar_root / 'image_2' / f'{frame}.jpg'), np.float32) / 255
                h, w = image.shape[:2]
                calibration = Calibration(radar_root / 'calib' / f'{frame}.txt')
                raw = np.fromfile(radar_root / 'velodyne' / f'{frame}.bin', np.float32).reshape(-1, 7)
                uv, z = calibration.lidar_to_img(raw[:, :3])
                keep = (((uv >= [0, 0]) & (uv < [w, h])).all(1) & (z > 0) &
                        ((raw[:, :3] >= pc[:3]) & (raw[:, :3] < pc[3:])).all(1))
                raw = raw[keep]
                points = np.ones((len(raw), 18), np.float32)
                points[:, 0], points[:, 1:8] = 0, raw
                r2c = np.eye(4, dtype=np.float32)
                r2c[:3, :3] = calibration.R0 @ calibration.V2C[:, :3]
                r2c[:3, 3] = calibration.R0 @ calibration.V2C[:, 3]
                with np.load(ROOT / cfg.DATA_CONFIG.ONLINE_MASK_DIR / f'{frame}.npz') as masks:
                    score = masks['soft_score'].astype(np.float32)
                    classes = masks['class_id'].astype(np.int64)
                batch = dict(points=torch.from_numpy(points), batch_size=1, frame_id=[frame],
                    images=torch.from_numpy(image).permute(2, 0, 1)[None], image_shape=torch.tensor([[h, w]]),
                    lidar_aug_matrix=torch.eye(4)[None], trans_lidar_to_cam=torch.from_numpy(r2c)[None],
                    trans_cam_to_img=torch.from_numpy(calibration.P2)[None],
                    diffusion_mask_score_map=torch.from_numpy(score)[None],
                    diffusion_mask_class_map=torch.from_numpy(classes)[None])
                batch = generator(batch)
                meta = batch['diffusion_groups'][0]
                if meta is None:
                    raise RuntimeError(f'No generated points: {frame}')
                record = generator.pilot_frames[0]
                uv_array = record['uv'].numpy()
                if frame in references:
                    np.testing.assert_array_equal(uv_array, references[frame])
                else:
                    references[frame] = uv_array.copy()
                pts = batch['points'][:, 1:]
                reader.encode_pillars([pts], [meta])
                frame_metrics.append(dict(reader.metrics))
                features = reader._frame_features(pts, meta)[3]
                encoded = features if reader.quality_enabled else reader.generated_encoder(features)
                probability = reader.reliability(encoded).sigmoid().flatten().numpy()
                # Privileged reference starts after generator and reader inference.
                pixels, depths, _ = rasterized_lidar(frame, lidar_root, (h, w))
                depth = torch.zeros(h, w)
                depth[pixels[:, 1], pixels[:, 0]] = torch.from_numpy(depths)
                target, _, consistent, _, _ = lidar_depth_targets(depth, record['uv'], 2, 2.)
                delta = target - record['prior_depth']
                direct = (consistent & record['ray_valid'] & (delta >= record['lower']) &
                          (delta <= record['upper']))
                weak = local_depth_teacher(depth, record['uv'], record['prior_depth'],
                                          record['lower'], record['upper'], 'reachable6')
                objects = [obj for obj in get_objects_from_label(
                    radar_root / 'label_2' / f'{frame}.txt') if obj.cls_type in ('Car', 'Pedestrian', 'Cyclist')]
                source_camera = calibration.lidar_to_rect(record['source_xyz'].numpy())
                source_obj = object_ids(source_camera, objects)
                source_class = np.array([0 if idx < 0 else {'Car':1, 'Pedestrian':2, 'Cyclist':3}[objects[idx].cls_type]
                                         for idx in source_obj])
                inside = record['inside'].numpy()
                query = np.flatnonzero(inside)
                final_depth = record['prior_depth'] + record['shift']
                assert len(query) == len(probability)
                error = (final_depth - target).abs().numpy()
                weak_error = (final_depth - weak['target']).abs().numpy()
                saturated = ((record['raw_shift'] <= record['lower'] + 1e-5) |
                             (record['raw_shift'] >= record['upper'] - 1e-5)).numpy()
                rows.append(np.column_stack([np.full(len(query), frame_index), query, direct.numpy()[inside],
                    error[inside], weak['valid'].numpy()[inside], weak_error[inside], probability,
                    meta['geometry_score'].numpy(), source_class[inside],
                    record['source_xyz'].norm(dim=1).numpy()[inside], saturated[inside]]))
                if (frame_index + 1) % 8 == 0:
                    print(f'{name}: {frame_index+1}/{len(selected)} frames', flush=True)
        array = np.concatenate(rows)
        all_rows[name] = array
        selected_direct = array[:, 2] > 0
        selected_weak = (array[:, 4] > 0) & ~selected_direct
        report[name] = dict(checkpoint=str(checkpoint), successful_updates=successful,
            frames=len(selected), generated=len(array), direct_fraction=float(selected_direct.mean()),
            weak_extra_fraction=float(selected_weak.mean()),
            direct=metrics(array[selected_direct, 3], array[selected_direct, 6]),
            weak_extra=metrics(array[selected_weak, 5], array[selected_weak, 6]),
            classes={str(c):metrics(array[selected_direct & (array[:, 8] == c), 3],
                                   array[selected_direct & (array[:, 8] == c), 6]) for c in range(4)},
            saturation_fraction=float(array[:, 10].mean()),
            reader_mean={key:float(np.mean([row[key] for row in frame_metrics])) for key in frame_metrics[0]})
        print(name, json.dumps(report[name]['direct']), flush=True)
    keys = [set(map(tuple, array[array[:, 2] > 0, :2].astype(int))) for array in all_rows.values()]
    common = set.intersection(*keys)
    common_metrics = {}
    for name, array in all_rows.items():
        use = np.array([tuple(row[:2].astype(int)) in common for row in array])
        common_metrics[name] = metrics(array[use, 3], array[use, 6])
    output = dict(split='validation', frame_ids=selected, selection='evenly spaced sorted official val IDs intersect info IDs',
                  full_val_frames=len(ids), query_uv_equal=True, reference='independent sparse LiDAR camera-Z radius2, spread2m, reachable',
                  caveat=f'{len(selected)}-frame CPU FP32 diagnostic; not full-val AP, unlabeled points have unknown geometry quality',
                  variants=report, common_direct=common_metrics)
    (args.output / 'results.json').write_text(json.dumps(output, indent=2))
    np.savez_compressed(args.output / 'queries.npz', **all_rows,
        columns=np.array(['frame_index','query_index','direct','direct_error_m','weak','weak_error_m',
                          'score','geometry_prior','source_class','source_range_m','saturated']))
    print('Saved', args.output / 'results.json', flush=True)


if __name__ == '__main__':
    main()
