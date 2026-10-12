"""Compare RHGM and diffusion virtual points on a common VoD frame."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, RADAR_ROOT, RHGM_DIR, POINT_RANGE, read_calib


COLORS = {"RHGM": "#e76f51", "Diffusion": "#3482c3"}


def load_points(directory, frame):
    path = Path(directory) / f"{frame}.pkl.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run diffusion_test/export.py first")
    data = np.load(path, allow_pickle=True).item()
    result = {}
    for name in ("real_points", "virtual_points"):
        array = np.asarray(data[name], dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != 15:
            raise ValueError(f"{path}: {name} must have 15 columns, got {array.shape}")
        result[name] = array
    return result


def choose_center(real, first, second):
    if len(real):
        seeds = real[:, :3]
        score = np.zeros(len(seeds), dtype=np.int64)
        for points in (first, second):
            if len(points):
                score += cKDTree(points[:, :3]).query_ball_point(
                    seeds, r=3.0, return_length=True)
        return seeds[np.argmax(score), :2]
    all_points = [points[:, :2] for points in (first, second) if len(points)]
    if all_points:
        return np.median(np.concatenate(all_points), axis=0)
    return np.array([25.6, 0], dtype=np.float32)


def camera_projection(xyz, calib_file, image_shape):
    lines = Path(calib_file).read_text().splitlines()
    fields = {name: np.fromstring(values, sep=" ", dtype=np.float64)
              for line in lines if ":" in line
              for name, values in [line.split(":", 1)]}
    p2 = fields["P2"].reshape(3, 4)
    transform = read_calib(calib_file)
    camera = xyz @ transform[:3, :3].T + transform[:3, 3]
    projected = camera @ p2[:, :3].T + p2[:, 3]
    depth = projected[:, 2]
    valid_depth = depth > 1e-3
    uv = np.zeros((len(xyz), 2), dtype=np.float64)
    uv[valid_depth] = projected[valid_depth, :2] / depth[valid_depth, None]
    height, width = image_shape[:2]
    valid = (valid_depth & (uv[:, 0] >= 0) & (uv[:, 0] < width)
             & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    return uv[valid]


def draw_bev(ax, points, real, color, title, center=None, radius=6.0):
    if len(points):
        ax.scatter(points[:, 0], points[:, 1], s=3 if center is None else 8,
                   c=color, alpha=0.48, linewidths=0, rasterized=True)
    if len(real):
        ax.scatter(real[:, 0], real[:, 1], s=13 if center is None else 25,
                   c="black", alpha=0.85, linewidths=0, rasterized=True)
    if center is None:
        ax.set_xlim(POINT_RANGE[0], POINT_RANGE[3])
        ax.set_ylim(POINT_RANGE[1], POINT_RANGE[4])
    else:
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.plot(center[0], center[1], "+", color="black", markersize=13)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Radar x / forward (m)")
    ax.set_ylabel("Radar y / lateral (m)")
    ax.set_title(title)
    ax.grid(alpha=0.18)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True, help="VoD frame ID, e.g. 00000")
    parser.add_argument("--diffusion-dir", type=Path, required=True)
    parser.add_argument("--rhgm-dir", type=Path, default=RHGM_DIR)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"),
                        help="Center for BEV zoom; default: densest foreground radar seed")
    parser.add_argument("--radius", type=float, default=6.0)
    parser.add_argument("--class-id", type=int, choices=range(8),
                        help="Keep one semantic channel (0-7) from columns 7-14")
    parser.add_argument("--match-count", action="store_true",
                        help="Randomly downsample both virtual clouds to equal size")
    parser.add_argument("--no-image", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.radius <= 0:
        parser.error("--radius must be positive")

    rhgm = load_points(args.rhgm_dir, args.frame)
    diffusion = load_points(args.diffusion_dir, args.frame)
    real = rhgm["real_points"]
    if real.shape != diffusion["real_points"].shape or not np.allclose(
            real, diffusion["real_points"], atol=1e-5):
        raise ValueError("The two files have different real_points; comparison is not aligned")
    clouds = {"RHGM": rhgm["virtual_points"],
              "Diffusion": diffusion["virtual_points"]}
    if args.class_id is not None:
        channel = 7 + args.class_id
        real = real[real[:, channel] > 0.5]
        clouds = {name: points[points[:, channel] > 0.5]
                  for name, points in clouds.items()}
    original_counts = {name: len(points) for name, points in clouds.items()}
    if args.match_count:
        rng = np.random.default_rng(args.seed)
        target = min(original_counts.values())
        clouds = {name: points[rng.choice(len(points), target, replace=False)]
                  if target else points[:0] for name, points in clouds.items()}
    center = (np.array(args.center) if args.center is not None else
              choose_center(real, clouds["RHGM"], clouds["Diffusion"]))

    image_file = args.lidar_root / "training/image_2" / f"{args.frame}.jpg"
    show_image = image_file.is_file() and not args.no_image
    rows = 3 if show_image else 2
    fig, axes = plt.subplots(rows, 2, figsize=(17, 6.2 * rows),
                             constrained_layout=True)
    image = np.asarray(Image.open(image_file).convert("RGB")) if show_image else None
    calib_file = args.radar_root / "training/calib" / f"{args.frame}.txt"
    for column, name in enumerate(("RHGM", "Diffusion")):
        points = clouds[name]
        label = f"{name}: {len(points)} virtual / {len(real)} radar"
        if args.match_count:
            label += f" (original {original_counts[name]})"
        draw_bev(axes[0, column], points, real, COLORS[name], label)
        draw_bev(axes[1, column], points, real, COLORS[name],
                 f"{name}: local BEV at ({center[0]:.1f}, {center[1]:.1f}) m",
                 center, args.radius)
        if show_image:
            ax = axes[2, column]
            ax.imshow(image)
            projected = camera_projection(points[:, :3], calib_file, image.shape)
            radar_uv = camera_projection(real[:, :3], calib_file, image.shape)
            if len(projected):
                ax.scatter(projected[:, 0], projected[:, 1], c=COLORS[name],
                           s=4, alpha=0.5, linewidths=0, rasterized=True)
            if len(radar_uv):
                ax.scatter(radar_uv[:, 0], radar_uv[:, 1], c="yellow",
                           s=12, alpha=0.9, linewidths=0, rasterized=True)
            ax.set_xlim(0, image.shape[1])
            ax.set_ylim(image.shape[0], 0)
            ax.set_title(f"{name}: camera projection ({len(projected)} visible)")
            ax.axis("off")
    fig.suptitle(f"VoD {args.frame} | black/yellow: real radar | orange: RHGM | blue: diffusion",
                 fontsize=14)
    output = args.output or Path("diffusion_test/plots") / f"{args.frame}_compare.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Saved {output.resolve()}")
    print(f"Virtual counts: RHGM={original_counts['RHGM']}, "
          f"diffusion={original_counts['Diffusion']}; zoom center={center}")


if __name__ == "__main__":
    main()
