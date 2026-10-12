"""Four-column BEV comparison for VoD training frames.

Columns are raw radar, raw LiDAR, RHGM virtual points, and depth diffusion
virtual points. LiDAR is transformed into the radar frame for display only.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import LIDAR_ROOT, POINT_RANGE, RADAR_ROOT, RHGM_DIR, frame_ids, in_range, lidar_in_radar
from visualize import load_points


def raw_radar(frame_id, radar_root):
    path = radar_root / "training/velodyne" / f"{frame_id}.bin"
    data = np.fromfile(path, dtype=np.float32)
    if data.size % 7:
        raise ValueError(f"{path}: raw VoD radar must have 7 float32 columns")
    return data.reshape(-1, 7)[:, :3]


def draw(ax, xyz, color, size, alpha, title, radar=None):
    if len(xyz):
        ax.scatter(xyz[:, 0], xyz[:, 1], s=size, c=color, alpha=alpha,
                   linewidths=0, rasterized=True)
    if radar is not None and len(radar):
        ax.scatter(radar[:, 0], radar[:, 1], s=8, c="#171717", alpha=0.85,
                   linewidths=0, rasterized=True)
    ax.set_xlim(POINT_RANGE[0], POINT_RANGE[3])
    ax.set_ylim(POINT_RANGE[1], POINT_RANGE[4])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Radar x / forward (m)")
    ax.set_ylabel("Radar y / lateral (m)")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", nargs="+", help="VoD frame IDs; default: first 10 train frames")
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--rhgm-dir", type=Path, default=RHGM_DIR)
    parser.add_argument("--diffusion-dir", type=Path,
                        default=Path("diffusion_test/exports/depth_diffusion_train10"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("diffusion_test/plots/four_columns_train10"))
    args = parser.parse_args()

    allowed_ids = (set(frame_ids("train", args.radar_root)) |
                   set(frame_ids("val", args.radar_root)))
    ids = args.frames or frame_ids("train", args.radar_root)[:10]
    if not ids or len(set(ids)) != len(ids):
        parser.error("provide one or more distinct frame IDs")
    if any(frame not in allowed_ids for frame in ids):
        parser.error("all --frames must appear in the selected radar root's train or val split")
    missing = [str(args.diffusion_dir / f"{frame}.pkl.npy") for frame in ids
               if not (args.diffusion_dir / f"{frame}.pkl.npy").is_file()]
    if missing:
        parser.error("missing diffusion exports; run export_depth.py --split train first: "
                     + ", ".join(missing))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for frame in ids:
        radar_all = raw_radar(frame, args.radar_root)
        lidar_all = lidar_in_radar(frame, args.radar_root, args.lidar_root)
        rhgm = load_points(args.rhgm_dir, frame)
        diffusion = load_points(args.diffusion_dir, frame)
        radar = radar_all[in_range(radar_all)]
        lidar = lidar_all[in_range(lidar_all)]
        rhgm_virtual = rhgm["virtual_points"]
        rhgm_virtual = rhgm_virtual[in_range(rhgm_virtual[:, :3]), :3]
        diffusion_virtual = diffusion["virtual_points"]
        diffusion_virtual = diffusion_virtual[in_range(diffusion_virtual[:, :3]), :3]

        fig, axes = plt.subplots(1, 4, figsize=(22, 5.3), constrained_layout=True)
        draw(axes[0], radar, "#171717", 6, 0.75, f"Raw radar ({len(radar):,})")
        draw(axes[1], lidar, "#277344", 0.55, 0.36, f"Raw LiDAR ({len(lidar):,})")
        draw(axes[2], rhgm_virtual, "#e76f51", 2, 0.52,
             f"RHGM virtual ({len(rhgm_virtual):,})", radar=radar)
        draw(axes[3], diffusion_virtual, "#3482c3", 2, 0.52,
             f"Depth diffusion virtual ({len(diffusion_virtual):,})", radar=radar)
        fig.suptitle(f"VoD {frame} | common radar-frame BEV | black overlay: raw radar",
                     fontsize=13)
        output = args.output_dir / f"{frame}_four_columns.png"
        fig.savefig(output, dpi=150)
        plt.close(fig)
        row = {"frame": frame, "radar_raw": len(radar_all), "radar_shown": len(radar),
               "lidar_raw": len(lidar_all), "lidar_shown": len(lidar),
               "rhgm_virtual_raw": len(rhgm["virtual_points"]),
               "rhgm_virtual_shown": len(rhgm_virtual),
               "diffusion_virtual_raw": len(diffusion["virtual_points"]),
               "diffusion_virtual_shown": len(diffusion_virtual),
               "image": str(output)}
        summary.append(row)
        print(f"saved {output}: radar={len(radar)} lidar={len(lidar)} "
              f"RHGM={len(rhgm_virtual)} diffusion={len(diffusion_virtual)}", flush=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
