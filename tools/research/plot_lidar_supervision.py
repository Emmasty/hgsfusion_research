"""Explain relative point density versus sparse projected depth supervision.

Only one frame is read. LiDAR is an offline plotting reference and is never
passed to the generator. No optimizer or detection evaluation is run.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/hgsfusion-matplotlib')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
import torch
from easydict import EasyDict

from pcdet.config import cfg_from_yaml_file
from pcdet.utils.calibration_kitti import Calibration
from diffusion_online.geometry import lidar_depth_targets, camera_rays, ray_shift_bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame', default='01487')
    parser.add_argument('--config', type=Path, default=ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_lidar_geometry.yaml')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/figures/lidar_density_vs_depth_supervision_01487.png')
    args = parser.parse_args()
    torch.set_num_threads(2)
    font_path = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11})
    cfg = cfg_from_yaml_file(str(args.config), EasyDict())
    radar_root = ROOT / cfg.DATA_CONFIG.DATA_PATH / 'training'
    lidar_root = ROOT / cfg.DATA_CONFIG.DATA_LIDAR_PATH / 'training'
    image = np.asarray(Image.open(radar_root / 'image_2' / f'{args.frame}.jpg'), dtype=np.float32) / 255
    h, w = image.shape[:2]
    radar = np.fromfile(radar_root / 'velodyne' / f'{args.frame}.bin', dtype=np.float32).reshape(-1, 7)
    lidar = np.fromfile(lidar_root / 'velodyne' / f'{args.frame}.bin', dtype=np.float32).reshape(-1, 4)
    rc = Calibration(radar_root / 'calib' / f'{args.frame}.txt')
    lc = Calibration(lidar_root / 'calib' / f'{args.frame}.txt')

    def visible(calib, xyz):
        uv, z = calib.lidar_to_img(xyz)
        valid = (np.isfinite(uv).all(1) & (z > 0.1) & (uv[:, 0] >= 0) &
                 (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h))
        return uv, z, valid

    ruv, _, rvalid = visible(rc, radar[:, :3])
    luv, lz, lvalid = visible(lc, lidar[:, :3])
    px = np.rint(luv[lvalid]).astype(np.int64)
    px[:, 0], px[:, 1] = px[:, 0].clip(0, w - 1), px[:, 1].clip(0, h - 1)
    depth = np.full((h, w), np.inf, dtype=np.float32)
    np.minimum.at(depth, (px[:, 1], px[:, 0]), lz[lvalid])
    occupied = np.isfinite(depth)
    depth[~occupied] = 0
    yy, xx = np.ogrid[-2:3, -2:3]
    nearby = binary_dilation(occupied, structure=xx * xx + yy * yy <= 4)

    path = ROOT / 'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py'
    spec = importlib.util.spec_from_file_location('plot_online_diffusion', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.OnlineRadarDiffusion(cfg.MODEL.FusionVFE.OnlineDiffusion,
                                       cfg.DATA_CONFIG.POINT_CLOUD_RANGE).eval()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    prefix = 'fusion_vfe.online_diffusion.'
    model.load_state_dict({k[len(prefix):]: v for k, v in checkpoint['model_state'].items()
                           if k.startswith(prefix)}, strict=True)
    del checkpoint
    pc = np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
    keep = rvalid & ((radar[:, :3] >= pc[:3]) & (radar[:, :3] < pc[3:])).all(1)
    points = np.zeros((int(keep.sum()), 18), dtype=np.float32)
    points[:, 1:8], points[:, 8:16], points[:, -2:] = radar[keep], 1, 1
    r2c = np.eye(4, dtype=np.float32)
    r2c[:3, :3], r2c[:3, 3] = rc.R0 @ rc.V2C[:, :3], rc.R0 @ rc.V2C[:, 3]
    with np.load(ROOT / cfg.DATA_CONFIG.ONLINE_MASK_DIR / f'{args.frame}.npz') as masks:
        score = np.asarray(masks['soft_score'], dtype=np.float32)
        classes = np.asarray(masks['class_id'], dtype=np.int64)
    batch = dict(points=torch.from_numpy(points), batch_size=1, frame_id=[args.frame],
        images=torch.from_numpy(image).permute(2, 0, 1)[None], image_shape=torch.tensor([[h, w]]),
        lidar_aug_matrix=torch.eye(4)[None], trans_lidar_to_cam=torch.from_numpy(r2c)[None],
        trans_cam_to_img=torch.from_numpy(rc.P2)[None],
        diffusion_mask_score_map=torch.from_numpy(score)[None],
        diffusion_mask_class_map=torch.from_numpy(classes)[None])
    with torch.no_grad():
        meta = model(batch)['diffusion_groups'][0]
    uv = meta['image_uv']
    target, found, consistent, _, target_index = lidar_depth_targets(torch.from_numpy(depth), uv, 2, 2.)
    origin, direction = camera_rays(uv, batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0])
    lo, hi, ray_valid = ray_shift_bounds(origin, direction, meta['prior_camera_depth'],
        meta['anchor_xyz'][meta['source_index']].norm(dim=1), 3., 2.)
    delta = target - meta['prior_camera_depth']
    eligible = consistent & ray_valid & (delta >= lo) & (delta <= hi)
    uv, found, target_index = uv.numpy(), found.numpy(), target_index.numpy()

    # Choose an actual 48x36 pixel patch containing examples of both outcomes.
    distance = np.abs(uv[:, None] - uv[None])
    in_window = (distance[:, :, 0] < 22) & (distance[:, :, 1] < 16)
    successes = (in_window & found[None]).sum(1)
    misses = (in_window & ~found[None]).sum(1)
    score = np.minimum(successes, 4) + np.minimum(misses, 4)
    score[(uv[:, 0] < 25) | (uv[:, 0] > w - 25) | (uv[:, 1] < 19) | (uv[:, 1] > h - 19)] = -1
    center = np.rint(uv[np.argmax(score)]).astype(int)
    x0, y0 = center - [24, 18]
    crop = occupied[y0:y0 + 36, x0:x0 + 48]
    inside = ((uv[:, 0] >= x0 + 2) & (uv[:, 0] < x0 + 46) &
              (uv[:, 1] >= y0 + 2) & (uv[:, 1] < y0 + 34))
    chosen = np.r_[np.flatnonzero(inside & found)[:3], np.flatnonzero(inside & ~found)[:3]]
    stats = dict(frame=args.frame, image_width=w, image_height=h,
        lidar_points_total=len(lidar), radar_points_total=len(radar),
        lidar_points_in_camera_fov=int(lvalid.sum()), radar_points_in_camera_fov=int(rvalid.sum()),
        unique_lidar_depth_pixels=int(occupied.sum()), exact_pixel_coverage=float(occupied.mean()),
        within_2px_coverage=float(nearby.mean()), generated_candidates=len(uv),
        candidates_with_nearby_lidar=int(found.sum()), candidates_after_filters=int(eligible.sum()),
        crop_xywh=[int(x0), int(y0), 48, 36])

    blue, orange, green = '#287bb5', '#df742b', '#199464'
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    a, b, c, d = axes.flat
    a.imshow(image)
    a.scatter(luv[lvalid, 0], luv[lvalid, 1], s=1.3, color=blue, alpha=.55, linewidths=0,
              label=f'LiDAR：{int(lvalid.sum()):,} 个点')
    a.scatter(ruv[rvalid, 0], ruv[rvalid, 1], s=8, color=orange, alpha=.8, linewidths=0,
              label=f'雷达（5帧累积）：{int(rvalid.sum()):,} 个点')
    a.set_title('① 相对雷达，LiDAR 确实更稠密', loc='left', weight='bold')
    a.legend(loc='upper left', fontsize=9, facecolor='white', framealpha=.95)
    a.text(.02, .04, '同一相机视野内的真实投影；标记放大便于观察', transform=a.transAxes,
           fontsize=9, bbox=dict(facecolor='white', alpha=.9, edgecolor='none'))
    a.set_xlim(0, w); a.set_ylim(h, 0); a.axis('off')

    rgb = np.ones((h, w, 3))
    rgb[occupied] = matplotlib.colors.to_rgb(blue)
    b.imshow(rgb, interpolation='nearest')
    b.set_title('② 但逐像素深度标签仍有大量空位', loc='left', weight='bold')
    b.text(.02, .95, f'图像：{w} × {h} = {w*h:,} 像素\n'
           f'有实测深度：{int(occupied.sum()):,} 像素（{occupied.mean()*100:.2f}%）\n'
           f'允许 2 px 邻域：覆盖整图约 {nearby.mean()*100:.2f}%',
           va='top', transform=b.transAxes, bbox=dict(facecolor='white', alpha=.95, edgecolor='#dddddd'))
    b.add_patch(plt.Rectangle((x0, y0), 48, 36, fill=False, edgecolor='#c93745', linewidth=1.5))
    b.text(.02, .04, '蓝色＝有实测深度；白色＝未采样（不是物体不存在）\n占比含天空；不是候选可监督比例。红框在下图放大。',
           transform=b.transAxes, fontsize=9, bbox=dict(facecolor='white', alpha=.92, edgecolor='none'))
    b.axis('off')

    c.imshow(crop, origin='upper', interpolation='nearest', cmap=matplotlib.colors.ListedColormap(['white', blue]),
             extent=(x0 - .5, x0 + 47.5, y0 + 35.5, y0 - .5), vmin=0, vmax=1)
    c.set_xticks(np.arange(x0 - .5, x0 + 48, 1), minor=True)
    c.set_yticks(np.arange(y0 - .5, y0 + 36, 1), minor=True)
    c.grid(which='minor', color='#dddddd', linewidth=.25)
    c.tick_params(which='minor', length=0)
    for j, k in enumerate(chosen):
        color = green if found[k] else orange
        c.add_patch(Circle(uv[k], 2, fill=False, color=color, linewidth=1.4))
        c.plot(*uv[k], marker='x', color=color, ms=5)
        if found[k]:
            ty, tx = divmod(int(target_index[k]), w)
            c.plot([uv[k, 0], tx], [uv[k, 1], ty], color=green, lw=.8)
    c.plot([], [], 'x', color=green, label='候选：2 px 内找到标签')
    c.plot([], [], 'x', color=orange, label='候选：2 px 内无标签')
    c.set_title('③ 真实局部放大：小圆半径只有 2 像素', loc='left', weight='bold')
    c.set_xlabel('图像横坐标 / px'); c.set_ylabel('图像纵坐标 / px')
    c.legend(fontsize=8, loc='lower left', facecolor='white', framealpha=.95)

    d.set_title('④ 表面连续，LiDAR 观测是离散采样（示意）', loc='left', weight='bold')
    d.plot([6, 6], [1.1, 4.7], color='#555555', lw=3)
    d.scatter([6, 6, 6, 6], [1.6, 2.6, 3.6, 4.6], s=65, color=blue, zorder=4)
    d.scatter([0], [0], s=90, marker='s', color='#444444')
    d.text(-.3, -.55, '相机', fontsize=12)
    d.annotate('', (6, 2.6), (0, 0), arrowprops=dict(arrowstyle='->', color=green, lw=2))
    d.annotate('', (6, 3.1), (0, 0), arrowprops=dict(arrowstyle='->', color=orange, lw=2))
    d.text(2.0, .55, '候选射线 A：命中采样点', color=green, rotation=22, fontsize=10)
    d.text(1.4, 1.5, '候选射线 B：落在采样间隙', color=orange, rotation=26, fontsize=10)
    d.text(6.25, 3.7, '蓝点：LiDAR 实测位置\n灰线：连续表面', fontsize=10, va='center')
    d.text(.15, 4.7, 'B 也可能落在真实物体上，\n但当前 2 px 配对没有提供标签。', fontsize=12,
           bbox=dict(facecolor='#fff2dd', edgecolor='#e8bc7a', boxstyle='round,pad=.6'))
    d.set_xlim(-.6, 9.3); d.set_ylim(-.7, 5.7); d.axis('off')
    fig.suptitle(f'LiDAR“比雷达稠密”与“相机深度图逐像素稀疏”可以同时成立｜VoD {args.frame}',
                 fontsize=17, weight='bold')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    args.output.with_suffix('.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(args.output)


if __name__ == '__main__':
    main()
