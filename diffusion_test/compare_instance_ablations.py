"""Evaluate three depth-diffusion ablations on exactly the same LiDAR pairs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, RADAR_ROOT, read_calib
from depth_data import calibration, project
from evaluate_image_depth import metrics


VARIANTS = ("anchor_pointwise", "radar_pointwise", "radar_joint")


def load_export(directory, frame, expected):
    path = directory / f"{frame}.pkl.npy"
    record = np.load(path, allow_pickle=True).item()
    if record.get("source") != "raw_radar_instance_joint_diffusion":
        raise ValueError(f"{path}: expected independent instance diffusion export")
    if record.get("model_variant") != expected:
        raise ValueError(f"{path}: expected variant {expected}, got {record.get('model_variant')}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--mask-file", type=Path, required=True)
    parser.add_argument("--anchor-dir", type=Path, required=True)
    parser.add_argument("--radar-dir", type=Path, required=True)
    parser.add_argument("--joint-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--pixel-radius", type=float, default=3.0)
    args = parser.parse_args()
    if args.pixel_radius <= 0:
        parser.error("pixel radius must be positive")
    directories = (args.anchor_dir, args.radar_dir, args.joint_dir)
    records = {name: load_export(path, args.frame, name)
               for name, path in zip(VARIANTS, directories)}
    first = records[VARIANTS[0]]
    objective = first.get("training_objective", "legacy_log_depth_only")
    uv = np.asarray(first["all_candidate_uv"], dtype=np.float64)
    anchor = np.asarray(first["all_anchor_depth"], dtype=np.float64)
    instance = np.asarray(first["all_mask_index"], dtype=np.int64)
    if not len(uv):
        raise ValueError("No candidate pixels were exported")
    if len(anchor) != len(uv) or len(instance) != len(uv):
        raise ValueError("Anchor metadata is not aligned")
    for name, record in records.items():
        if record.get("training_objective", "legacy_log_depth_only") != objective:
            raise ValueError("all models must use the same training objective")
        for key, reference in (("all_candidate_uv", uv), ("all_anchor_depth", anchor),
                               ("all_mask_index", instance)):
            candidate = np.asarray(record[key])
            if candidate.shape != reference.shape or not np.array_equal(candidate, reference):
                raise ValueError(f"{name} differs in {key}; use identical frame, mask, seed and candidate count")
        if len(record["all_predicted_depth"]) != len(uv) or len(record["all_in_range"]) != len(uv):
            raise ValueError(f"{name}: depth or in-range flags are not aligned")
    data = np.load(args.mask_file)
    masks = np.asarray(data["masks"], dtype=bool)
    classes = np.asarray(data["classes"], dtype=np.int64)
    scores = (np.asarray(data["scores"], dtype=np.float32) if "scores" in data
              else np.ones(len(classes), dtype=np.float32))
    if masks.ndim != 3 or len(masks) != len(classes) or len(scores) != len(classes):
        raise ValueError("mask file has invalid shapes")
    height, width = masks.shape[1:]
    if np.any((instance < 0) | (instance >= len(masks))):
        raise ValueError("candidate mask index out of range")
    owner = np.full((height, width), -1, dtype=np.int32)
    for idx in np.argsort(scores, kind="stable"):
        if 0 <= classes[idx] < 8:
            owner[masks[idx]] = idx
    _, p2 = calibration(args.radar_root / "training/calib" / f"{args.frame}.txt")
    lidar_path = args.lidar_root / "training/velodyne" / f"{args.frame}.bin"
    lidar = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)[:, :3]
    l2c = read_calib(args.lidar_root / "training/calib" / f"{args.frame}.txt")
    lidar_uv, lidar_depth, lidar_ok = project(lidar, l2c, p2)
    lidar_ok &= ((lidar_uv[:, 0] >= 0) & (lidar_uv[:, 0] < width)
                 & (lidar_uv[:, 1] >= 0) & (lidar_uv[:, 1] < height))
    lidar_px = np.rint(lidar_uv).astype(np.int64)
    lidar_px[:, 0] = np.clip(lidar_px[:, 0], 0, width - 1)
    lidar_px[:, 1] = np.clip(lidar_px[:, 1], 0, height - 1)
    lidar_owner = np.full(len(lidar), -1, dtype=np.int32)
    lidar_owner[lidar_ok] = owner[lidar_px[lidar_ok, 1], lidar_px[lidar_ok, 0]]
    rows = []
    for mask_index in np.unique(instance):
        candidate_idx = np.flatnonzero(instance == mask_index)
        lidar_idx = np.flatnonzero(lidar_owner == mask_index)
        if not len(lidar_idx):
            continue
        gap, nearest = cKDTree(lidar_uv[lidar_idx]).query(uv[candidate_idx], k=1)
        for index, distance, near in zip(candidate_idx, gap, nearest):
            if distance > args.pixel_radius:
                continue
            target_idx = lidar_idx[near]
            row = {"frame": args.frame, "candidate_index": int(index),
                   "mask_index": int(mask_index), "class_id": int(classes[mask_index]),
                   "u": float(uv[index, 0]), "v": float(uv[index, 1]),
                   "lidar_pixel_gap": float(distance),
                   "z_lidar": float(lidar_depth[target_idx]),
                   "z_anchor": float(anchor[index])}
            for name, record in records.items():
                row[f"z_{name}"] = float(record["all_predicted_depth"][index])
                row[f"exported_{name}"] = int(record["all_in_range"][index])
            rows.append(row)
    if not rows:
        raise ValueError("No same-instance LiDAR pairs within the pixel radius")
    target = np.asarray([row["z_lidar"] for row in rows])
    baseline = np.asarray([row["z_anchor"] for row in rows])
    report = {"frame": args.frame, "pixel_radius": args.pixel_radius,
              "training_objective": objective,
              "candidates": len(uv), "shared_lidar_pairs": len(rows),
              "candidate_key_sha256": hashlib.sha256(uv.tobytes() + instance.tobytes()).hexdigest(),
              "pairing": "same instance owner, nearest LiDAR pixel, no depth-ratio gate",
              "raw_radar_anchor": metrics(baseline, target), "models": {}}
    for name, record in records.items():
        predicted = np.asarray([row[f"z_{name}"] for row in rows])
        exported = np.asarray(record["all_in_range"], dtype=bool)
        report["models"][name] = {
            "depth": metrics(predicted, target),
            "better_than_anchor_fraction": float(np.mean(np.abs(predicted - target) <
                                                         np.abs(baseline - target))),
            "exported_points": int(np.count_nonzero(exported)),
            "exported_fraction": float(np.mean(exported)),
            "exported_fraction_on_shared_pairs":
                float(np.mean([row[f"exported_{name}"] for row in rows])),
            "checkpoint_training_frames": record.get("checkpoint_training_frames", [])}
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with args.output_prefix.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
