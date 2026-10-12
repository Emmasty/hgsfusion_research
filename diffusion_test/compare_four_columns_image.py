"""Project radar, LiDAR, RHGM and diffusion points onto the same VoD image."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common import LIDAR_ROOT, RADAR_ROOT, RHGM_DIR, frame_ids, in_range, read_calib
from compare_four_columns import raw_radar
from depth_data import calibration, project
from visualize import load_points


def lidar_xyz(frame_id, lidar_root):
    path = lidar_root / "training/velodyne" / f"{frame_id}.bin"
    data = np.fromfile(path, dtype=np.float32)
    if data.size % 4:
        raise ValueError(f"{path}: raw VoD LiDAR must have 4 float32 columns")
    return data.reshape(-1, 4)[:, :3]


def visible_pixels(xyz, to_camera, p2, width, height):
    uv, _, valid = project(xyz, to_camera, p2)
    valid &= ((uv[:, 0] >= 0) & (uv[:, 0] < width)
              & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    return uv[valid]


def draw(ax, image, uv, color, size, alpha, title, radar_uv=None):
    ax.imshow(image)
    if len(uv):
        ax.scatter(uv[:, 0], uv[:, 1], s=size, c=color, alpha=alpha,
                   linewidths=0, rasterized=True)
    if radar_uv is not None and len(radar_uv):
        ax.scatter(radar_uv[:, 0], radar_uv[:, 1], s=6, c="#ffe45c",
                   alpha=0.8, linewidths=0, rasterized=True)
    ax.set_xlim(0, image.shape[1])
    ax.set_ylim(image.shape[0], 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", nargs="+", help="VoD frame IDs; default: first 10 train frames")
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--rhgm-dir", type=Path, default=RHGM_DIR)
    parser.add_argument("--diffusion-dir", type=Path,
                        default=Path("diffusion_test/exports/depth_diffusion_train10"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("diffusion_test/plots/four_columns_image_train10"))
    args = parser.parse_args()

    train_ids = frame_ids("train", args.radar_root)
    allowed_ids = set(train_ids) | set(frame_ids("val", args.radar_root))
    ids = args.frames or train_ids[:10]
    if not ids or len(set(ids)) != len(ids):
        parser.error("provide one or more distinct frame IDs")
    if any(frame not in allowed_ids for frame in ids):
        parser.error("all frames must appear in the selected radar root's train or val split")
    missing = [str(args.diffusion_dir / f"{frame}.pkl.npy") for frame in ids
               if not (args.diffusion_dir / f"{frame}.pkl.npy").is_file()]
    if missing:
        parser.error("missing diffusion exports: " + ", ".join(missing))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for frame in ids:
        image_path = args.lidar_root / "training/image_2" / f"{frame}.jpg"
        image = np.asarray(Image.open(image_path).convert("RGB"))
        height, width = image.shape[:2]
        radar_to_camera, radar_p2 = calibration(
            args.radar_root / "training/calib" / f"{frame}.txt")
        lidar_calib = args.lidar_root / "training/calib" / f"{frame}.txt"
        lidar_to_camera = read_calib(lidar_calib)
        _, lidar_p2 = calibration(lidar_calib)
        radar = raw_radar(frame, args.radar_root)
        lidar = lidar_xyz(frame, args.lidar_root)
        rhgm = load_points(args.rhgm_dir, frame)["virtual_points"][:, :3]
        diffusion = load_points(args.diffusion_dir, frame)["virtual_points"][:, :3]
        # The diffusion exporter already applies this detector range. Apply the
        # same range to RHGM so the two virtual-point columns are comparable.
        rhgm_shown = rhgm[in_range(rhgm)]
        diffusion_shown = diffusion[in_range(diffusion)]
        radar_uv = visible_pixels(radar, radar_to_camera, radar_p2, width, height)
        lidar_uv = visible_pixels(lidar, lidar_to_camera, lidar_p2, width, height)
        rhgm_uv = visible_pixels(rhgm_shown, radar_to_camera, radar_p2, width, height)
        diffusion_uv = visible_pixels(diffusion_shown, radar_to_camera, radar_p2, width, height)

        fig, axes = plt.subplots(1, 4, figsize=(22, 4.2), constrained_layout=True)
        draw(axes[0], image, radar_uv, "#ffe45c", 8, 0.85,
             f"Raw radar ({len(radar_uv):,} visible)")
        draw(axes[1], image, lidar_uv, "#00eea0", 2.5, 0.62,
             f"Raw LiDAR ({len(lidar_uv):,} visible)")
        draw(axes[2], image, rhgm_uv, "#ff6848", 2.4, 0.62,
             f"RHGM virtual ({len(rhgm_uv):,} visible)", radar_uv)
        draw(axes[3], image, diffusion_uv, "#2784ed", 2.4, 0.62,
             f"Depth diffusion virtual ({len(diffusion_uv):,} visible)", radar_uv)
        fig.suptitle(f"VoD train {frame} | virtual points in common detector range | yellow: raw radar",
                     fontsize=13)
        path = args.output_dir / f"{frame}_four_columns_image.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        row = {"frame": frame, "radar_raw": len(radar), "radar_visible": len(radar_uv),
               "lidar_raw": len(lidar), "lidar_visible": len(lidar_uv),
               "rhgm_virtual_raw": len(rhgm), "rhgm_virtual_in_range": len(rhgm_shown),
               "rhgm_virtual_visible": len(rhgm_uv),
               "diffusion_virtual_raw": len(diffusion),
               "diffusion_virtual_in_range": len(diffusion_shown),
               "diffusion_virtual_visible": len(diffusion_uv), "image": str(path)}
        summary.append(row)
        print(f"saved {path}: radar={len(radar_uv)} LiDAR={len(lidar_uv)} "
              f"RHGM={len(rhgm_uv)} diffusion={len(diffusion_uv)}", flush=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
