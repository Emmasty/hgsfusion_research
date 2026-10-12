"""Measure independent mask-conditioned diffusion depth against projected LiDAR."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, RADAR_ROOT, read_calib
from depth_data import calibration, project


FIELDS = ("frame", "candidate_index", "mask_index", "class_id", "exported_in_range",
          "u", "v", "lidar_u", "lidar_v",
          "pixel_gap", "z_diffusion", "z_anchor", "z_lidar",
          "diffusion_abs_error_m", "anchor_abs_error_m")


def metrics(predicted, target):
    if not len(predicted):
        return {"count": 0}
    error = predicted - target
    ratio = np.maximum(predicted / target, target / predicted)
    return {"count": len(predicted),
            "mae_m": float(np.mean(np.abs(error))),
            "median_ae_m": float(np.median(np.abs(error))),
            "rmse_m": float(np.sqrt(np.mean(error ** 2))),
            "bias_m": float(np.mean(error)),
            "abs_rel": float(np.mean(np.abs(error) / target)),
            "delta_1_25": float(np.mean(ratio < 1.25))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--mask-file", type=Path, required=True)
    parser.add_argument("--diffusion-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--pixel-radius", type=float, default=3.0)
    args = parser.parse_args()
    if args.pixel_radius <= 0:
        parser.error("--pixel-radius must be positive")
    record = np.load(args.diffusion_dir / f"{args.frame}.pkl.npy", allow_pickle=True).item()
    if record.get("source") not in ("raw_radar_and_instance_mask",
                                    "raw_radar_instance_joint_diffusion"):
        parser.error("diffusion file was not exported by the independent mask pipeline")
    virtual = np.asarray(record["virtual_points"], dtype=np.float32)
    all_mode = "all_candidate_uv" in record
    uv_saved = np.asarray(record["all_candidate_uv" if all_mode else "candidate_uv"],
                          dtype=np.float64)
    anchor_depth = np.asarray(record["all_anchor_depth" if all_mode else "anchor_depth"],
                              dtype=np.float64)
    if len(uv_saved) != len(anchor_depth):
        raise ValueError("candidate UV and anchor depth counts differ")
    if all_mode and len(virtual) == 1 and not len(uv_saved):
        virtual = virtual[:0]
    if not all_mode and len(virtual) != len(uv_saved):
        # Exporter may insert a single out-of-range placeholder for empty frames.
        if not (len(virtual) == 1 and not len(uv_saved)):
            raise ValueError("virtual point and candidate counts differ")
        virtual = virtual[:0]
    masks_npz = np.load(args.mask_file)
    masks = np.asarray(masks_npz["masks"], dtype=bool)
    classes = np.asarray(masks_npz["classes"], dtype=np.int64)
    if masks.ndim != 3 or len(masks) != len(classes):
        raise ValueError("mask file must contain aligned masks[N,H,W] and classes[N]")
    height, width = masks.shape[1:]
    r2c, p2 = calibration(args.radar_root / "training/calib" / f"{args.frame}.txt")
    if all_mode:
        uv = uv_saved
        pred_depth = np.asarray(record["all_predicted_depth"], dtype=np.float64)
        exported = np.asarray(record["all_in_range"], dtype=bool)
        if len(pred_depth) != len(uv) or len(exported) != len(uv):
            raise ValueError("all-candidate depth and exported flags must align")
        if int(exported.sum()) != len(virtual):
            raise ValueError("exported flags do not match saved virtual points")
        if len(virtual):
            projected_uv, projected_depth, projected_ok = project(virtual[:, :3], r2c, p2)
            if (not np.all(projected_ok) or
                    np.max(np.linalg.norm(projected_uv - uv[exported], axis=1)) > 1e-2 or
                    np.max(np.abs(projected_depth - pred_depth[exported])) > 1e-2):
                raise ValueError("saved virtual points disagree with all-candidate predictions")
        pred_ok = np.isfinite(pred_depth) & (pred_depth > 0)
    else:
        uv, pred_depth, pred_ok = project(virtual[:, :3], r2c, p2)
        exported = np.ones(len(uv), dtype=bool)
        if len(uv) and np.max(np.linalg.norm(uv - uv_saved, axis=1)) > 1e-2:
            raise ValueError("exported candidate pixels do not match projected virtual points")
    pred_ok &= (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    lidar_path = args.lidar_root / "training/velodyne" / f"{args.frame}.bin"
    lidar = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)[:, :3]
    l2c = read_calib(args.lidar_root / "training/calib" / f"{args.frame}.txt")
    lidar_uv, lidar_depth, lidar_ok = project(lidar, l2c, p2)
    lidar_ok &= ((lidar_uv[:, 0] >= 0) & (lidar_uv[:, 0] < width)
                 & (lidar_uv[:, 1] >= 0) & (lidar_uv[:, 1] < height))
    saved_mask_index = record.get("all_mask_index" if all_mode else "mask_index")
    if saved_mask_index is not None:
        saved_mask_index = np.asarray(saved_mask_index, dtype=np.int64)
        if len(saved_mask_index) != len(uv):
            raise ValueError("saved mask indices do not align with virtual points")
        if np.any((saved_mask_index < 0) | (saved_mask_index >= len(masks))):
            raise ValueError("saved mask index out of range")
        classes_pred = classes[saved_mask_index]
        mask_groups = [(int(i), int(classes[i]), masks[i],
                        np.flatnonzero(pred_ok & (saved_mask_index == i)))
                       for i in np.unique(saved_mask_index)]
    else:
        classes_pred = np.argmax(virtual[:, 7:15], axis=1)
        mask_groups = [(None, category, np.any(masks[classes == category], axis=0),
                        np.flatnonzero(pred_ok & (classes_pred == category)))
                       for category in range(8) if np.any(classes == category)]
    rows = []
    for mask_index, category, foreground, pred_idx in mask_groups:
        if len(pred_idx) and np.any(classes_pred[pred_idx] != category):
            raise ValueError("virtual point class differs from assigned mask class")
        lidar_idx = np.flatnonzero(lidar_ok)
        if not len(pred_idx) or not len(lidar_idx):
            continue
        lidar_px = np.rint(lidar_uv[lidar_idx]).astype(np.int64)
        lidar_px[:, 0] = np.clip(lidar_px[:, 0], 0, width - 1)
        lidar_px[:, 1] = np.clip(lidar_px[:, 1], 0, height - 1)
        lidar_idx = lidar_idx[foreground[lidar_px[:, 1], lidar_px[:, 0]]]
        if not len(lidar_idx):
            continue
        gaps, near = cKDTree(lidar_uv[lidar_idx]).query(uv[pred_idx], k=1)
        for candidate_idx, gap, near_idx in zip(pred_idx, gaps, near):
            if gap > args.pixel_radius:
                continue
            target_idx = lidar_idx[near_idx]
            z_pred = float(pred_depth[candidate_idx])
            z_anchor = float(anchor_depth[candidate_idx])
            z_lidar = float(lidar_depth[target_idx])
            rows.append({"frame": args.frame, "candidate_index": int(candidate_idx),
                         "mask_index": mask_index if mask_index is not None else "",
                         "exported_in_range": int(exported[candidate_idx]),
                         "class_id": category,
                         "u": float(uv[candidate_idx, 0]), "v": float(uv[candidate_idx, 1]),
                         "lidar_u": float(lidar_uv[target_idx, 0]),
                         "lidar_v": float(lidar_uv[target_idx, 1]),
                         "pixel_gap": float(gap),
                         "z_diffusion": z_pred, "z_anchor": z_anchor,
                         "z_lidar": z_lidar,
                         "diffusion_abs_error_m": abs(z_pred - z_lidar),
                         "anchor_abs_error_m": abs(z_anchor - z_lidar)})
    pred = np.asarray([row["z_diffusion"] for row in rows])
    anchor = np.asarray([row["z_anchor"] for row in rows])
    target = np.asarray([row["z_lidar"] for row in rows])
    training_frames = record.get("checkpoint_training_frames",
                                 [record.get("checkpoint_training_frame")])
    report = {"frame": args.frame,
              "checkpoint_training_frames": training_frames,
              "evaluation_is_training_frame": args.frame in training_frames,
              "candidate_points": len(uv),
              "exported_points": int(np.count_nonzero(exported)),
              "exported_fraction": float(np.mean(exported)) if len(exported) else 0,
              "matched_points": len(rows), "matched_fraction": len(rows) / len(uv) if len(uv) else 0,
              "pixel_radius": args.pixel_radius,
              "pairing": ("nearest LiDAR pixel inside same instance mask; no depth gate"
                          if saved_mask_index is not None else
                          "nearest LiDAR pixel inside same class mask; no depth gate"),
              "diffusion": metrics(pred, target), "raw_radar_anchor": metrics(anchor, target),
              "diffusion_better_fraction": float(np.mean(np.abs(pred - target) <
                                                         np.abs(anchor - target))) if len(rows) else None}
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with args.output_prefix.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
