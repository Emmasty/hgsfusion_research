"""Compare RHGM and diffusion at identical LiDAR pixels inside shared instance masks.

The two generators need not emit the same candidate pixels. Each LiDAR target is
paired independently to the nearest projected virtual point of the same mask.
Only targets with both pairings inside --pixel-radius enter the error comparison.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, RADAR_ROOT, RHGM_DIR, in_range, read_calib
from depth_data import calibration, project
from segment_one import CLASS_NAMES


def metrics(pred, target):
    if not len(pred):
        return {"count": 0}
    error = np.abs(pred - target)
    return {"count": len(pred), "mae_m": float(error.mean()),
            "median_ae_m": float(np.median(error)),
            "p90_ae_m": float(np.percentile(error, 90))}


def load_virtual(directory, frame, owner, classes, r2c, p2):
    record = np.load(directory / f"{frame}.pkl.npy", allow_pickle=True).item()
    points = np.asarray(record["virtual_points"], dtype=np.float32)
    height, width = owner.shape
    uv, depth, valid = project(points[:, :3], r2c, p2)
    valid &= in_range(points[:, :3])
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    valid &= np.isfinite(depth)
    px = np.rint(uv).astype(np.int64)
    px[:, 0] = np.clip(px[:, 0], 0, width - 1)
    px[:, 1] = np.clip(px[:, 1], 0, height - 1)
    assigned = owner[px[:, 1], px[:, 0]]
    valid &= assigned >= 0
    valid &= points[:, 7:15].sum(axis=1) > 0
    valid &= classes[np.maximum(assigned, 0)] == np.argmax(points[:, 7:15], axis=1)
    return uv[valid], depth[valid], assigned[valid], int(valid.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--mask-file", type=Path, required=True)
    parser.add_argument("--diffusion-dir", type=Path, required=True)
    parser.add_argument("--rhgm-dir", type=Path, default=RHGM_DIR)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--pixel-radius", type=float, default=3.0)
    args = parser.parse_args()
    if args.pixel_radius <= 0:
        parser.error("--pixel-radius must be positive")
    masks_file = np.load(args.mask_file)
    masks = np.asarray(masks_file["masks"], dtype=bool)
    classes = np.asarray(masks_file["classes"], dtype=np.int64)
    scores = np.asarray(masks_file["scores"], dtype=np.float32)
    if masks.ndim != 3 or len(masks) != len(classes) or len(classes) != len(scores):
        raise ValueError("mask file has inconsistent masks/classes/scores")
    if np.any((classes < 0) | (classes >= len(CLASS_NAMES))):
        raise ValueError("mask class outside Cityscapes foreground IDs")
    height, width = masks.shape[1:]
    owner = np.full((height, width), -1, dtype=np.int32)
    for index in np.argsort(scores, kind="stable"):
        owner[masks[index]] = index
    r2c, p2 = calibration(args.radar_root / "training/calib" / f"{args.frame}.txt")
    predictions = {
        name: load_virtual(folder, args.frame, owner, classes, r2c, p2)
        for name, folder in (("rhgm", args.rhgm_dir), ("diffusion", args.diffusion_dir))
    }
    lidar = np.fromfile(args.lidar_root / "training/velodyne" / f"{args.frame}.bin",
                        dtype=np.float32).reshape(-1, 4)[:, :3]
    l2c = read_calib(args.lidar_root / "training/calib" / f"{args.frame}.txt")
    lidar_uv, lidar_depth, valid = project(lidar, l2c, p2)
    valid &= (lidar_uv[:, 0] >= 0) & (lidar_uv[:, 0] < width)
    valid &= (lidar_uv[:, 1] >= 0) & (lidar_uv[:, 1] < height)
    px = np.rint(lidar_uv).astype(np.int64)
    px[:, 0] = np.clip(px[:, 0], 0, width - 1)
    px[:, 1] = np.clip(px[:, 1], 0, height - 1)
    lidar_owner = owner[px[:, 1], px[:, 0]]
    valid &= lidar_owner >= 0
    rows = []
    coverage = {"rhgm": 0, "diffusion": 0}
    for mask_index in np.unique(lidar_owner[valid]):
        target_ids = np.flatnonzero(valid & (lidar_owner == mask_index))
        pairs = {}
        for name, (uv, depth, instance, _) in predictions.items():
            ids = np.flatnonzero(instance == mask_index)
            if not len(ids):
                pairs[name] = (np.full(len(target_ids), np.inf), np.full(len(target_ids), np.nan))
                continue
            gap, nearest = cKDTree(uv[ids]).query(lidar_uv[target_ids], k=1)
            pairs[name] = (gap, depth[ids[nearest]])
            coverage[name] += int(np.count_nonzero(gap <= args.pixel_radius))
        rgap, rz = pairs["rhgm"]
        dgap, dz = pairs["diffusion"]
        common = np.flatnonzero((rgap <= args.pixel_radius) & (dgap <= args.pixel_radius))
        for pos in common:
            lid = target_ids[pos]
            rows.append({"frame": args.frame, "lidar_index": int(lid),
                         "mask_index": int(mask_index),
                         "class_id": int(classes[mask_index]),
                         "class_name": CLASS_NAMES[classes[mask_index]],
                         "u": float(lidar_uv[lid, 0]), "v": float(lidar_uv[lid, 1]),
                         "z_lidar": float(lidar_depth[lid]),
                         "z_rhgm": float(rz[pos]), "z_diffusion": float(dz[pos]),
                         "rhgm_pixel_gap": float(rgap[pos]),
                         "diffusion_pixel_gap": float(dgap[pos]),
                         "rhgm_abs_error_m": float(abs(rz[pos] - lidar_depth[lid])),
                         "diffusion_abs_error_m": float(abs(dz[pos] - lidar_depth[lid]))})
    target = np.asarray([row["z_lidar"] for row in rows])
    rhgm = np.asarray([row["z_rhgm"] for row in rows])
    diffusion = np.asarray([row["z_diffusion"] for row in rows])
    by_class = {}
    for category in sorted({row["class_name"] for row in rows}):
        selected = np.asarray([row["class_name"] == category for row in rows])
        by_class[category] = {"rhgm": metrics(rhgm[selected], target[selected]),
                              "diffusion": metrics(diffusion[selected], target[selected])}
    report = {"frame": args.frame, "mask_file": str(args.mask_file),
              "pixel_radius": args.pixel_radius,
              "pairing": "same LiDAR targets and Swin-L mask; nearest virtual pixel per method, independently",
              "mask_lidar_targets": int(valid.sum()),
              "virtual_points_inside_matching_masks": {name: item[3] for name, item in predictions.items()},
              "matched_lidar_targets_per_method": coverage,
              "common_lidar_targets": len(rows),
              "rhgm": metrics(rhgm, target), "diffusion": metrics(diffusion, target),
              "diffusion_better_fraction": float(np.mean(np.abs(diffusion-target) < np.abs(rhgm-target))) if len(rows) else None,
              "by_class": by_class,
              "same_candidate_pixels": False}
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with args.output_prefix.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("frame", "lidar_index", "mask_index",
                                "class_id", "class_name", "u", "v", "z_lidar", "z_rhgm",
                                "z_diffusion", "rhgm_pixel_gap", "diffusion_pixel_gap",
                                "rhgm_abs_error_m", "diffusion_abs_error_m"))
        writer.writeheader()
        writer.writerows(rows)
    args.output_prefix.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
