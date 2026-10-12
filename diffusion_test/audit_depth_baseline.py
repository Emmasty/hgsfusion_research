"""Audit paired RHGM/diffusion depths and their shared LiDAR labels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, RADAR_ROOT, RHGM_DIR, frame_ids, in_range, read_calib
from depth_data import _record, make_candidates, project
from evaluate_depth import unique_pixel_index


FIELDS = ("frame", "candidate_index", "diffusion_index", "class_id", "u", "v",
          "z_anchor", "z_rhgm", "z_lidar", "r0", "rhat", "image_pixel_gap",
          "lidar_pixel_gap", "rhgm_to_same_class_radar_depth_gap_m",
          "rhgm_abs_error_m", "diffusion_abs_error_m")


def describe(rows):
    if not rows:
        return {"count": 0}
    value = lambda key: np.asarray([row[key] for row in rows], dtype=np.float64)
    r0 = value("r0")
    rhat = value("rhat")
    rhgm = value("rhgm_abs_error_m")
    diffusion = value("diffusion_abs_error_m")
    zero = np.abs(r0) <= 1e-4
    result = {"count": len(rows), "r0_near_zero_fraction_1e-4": float(np.mean(zero)),
              "r0_abs_median": float(np.median(np.abs(r0))),
              "r0_abs_p90": float(np.quantile(np.abs(r0), 0.9)),
              "r0_abs_max": float(np.max(np.abs(r0))),
              "rhat_abs_median": float(np.median(np.abs(rhat))),
              "rhgm_mae_m": float(np.mean(rhgm)),
              "diffusion_mae_m": float(np.mean(diffusion)),
              "rhgm_median_ae_m": float(np.median(rhgm)),
              "diffusion_median_ae_m": float(np.median(diffusion)),
              "diffusion_win_fraction": float(np.mean(diffusion < rhgm)),
              "image_pixel_gap_max": float(np.max(value("image_pixel_gap"))),
              "rhgm_depth_matches_some_same_class_radar_within_1mm":
                  float(np.mean(value("rhgm_to_same_class_radar_depth_gap_m") < 1e-3))}
    for name, mask in (("r0_near_zero", zero), ("r0_nonzero", ~zero)):
        if np.any(mask):
            result[name] = {"count": int(np.count_nonzero(mask)),
                            "rhgm_mae_m": float(np.mean(rhgm[mask])),
                            "diffusion_mae_m": float(np.mean(diffusion[mask])),
                            "diffusion_win_fraction": float(np.mean(diffusion[mask] < rhgm[mask]))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--max-frames", type=int, default=200,
                        help="Use 0 for the whole split")
    parser.add_argument("--frames", nargs="+", help="Explicit IDs from the selected split")
    parser.add_argument("--diffusion-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=RHGM_DIR)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--pixel-radius", type=float, default=3.0)
    parser.add_argument("--max-log-ratio", type=float, default=0.4)
    parser.add_argument("--require-rhgm-in-range", action="store_true",
                        help="Compare only RHGM points drawn in the four-column images")
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    if args.max_frames < 0 or args.pixel_radius <= 0 or args.max_log_ratio <= 0:
        parser.error("frame count and matching thresholds must be valid")
    split_ids = frame_ids(args.split, args.radar_root)
    ids = args.frames or (split_ids[:args.max_frames] if args.max_frames else split_ids)
    if any(frame not in set(split_ids) for frame in ids):
        parser.error("all frames must belong to --split")

    rows = []
    counts = {"candidate_points": 0, "candidate_unique_keys": 0,
              "candidate_in_range_points": 0,
              "diffusion_points": 0, "diffusion_unique_keys": 0,
              "same_unique_pixel_and_class": 0, "verified_same_candidate": 0,
              "lidar_within_radius": 0, "paired_after_anchor_gate": 0}
    for number, frame in enumerate(ids, 1):
        record, _, uv, anchor, candidate, r2c, p2 = make_candidates(
            frame, args.source, args.radar_root, args.lidar_root)
        output = _record(args.diffusion_dir, frame)["virtual_points"]
        counts["candidate_points"] += len(candidate)
        counts["diffusion_points"] += len(output)
        candidate_in_range = in_range(candidate[:, :3])
        counts["candidate_in_range_points"] += int(np.count_nonzero(candidate_in_range))
        if not len(candidate) or not len(output):
            continue
        _, z_rhgm, _ = project(candidate[:, :3], r2c, p2)
        real = record["real_points"]
        _, real_depth, _ = project(real[:, :3], r2c, p2)
        real_classes = np.argmax(real[:, 7:15], axis=1)
        same_class_radar_depths = [real_depth[real_classes == category]
                                   for category in range(8)]
        output_uv, z_output, output_valid = project(output[:, :3], r2c, p2)
        output_idx = np.flatnonzero(output_valid)
        ref_allowed = (np.flatnonzero(candidate_in_range) if args.require_rhgm_in_range
                       else np.arange(len(candidate)))
        ref_local = unique_pixel_index(uv[ref_allowed],
                                       np.argmax(candidate[ref_allowed, 7:15], axis=1))
        ref = {key: int(ref_allowed[index]) for key, index in ref_local.items()}
        pred = unique_pixel_index(output_uv[output_idx],
                                  np.argmax(output[output_idx, 7:15], axis=1))
        counts["candidate_unique_keys"] += len(ref)
        counts["diffusion_unique_keys"] += len(pred)
        shared = sorted(ref.keys() & pred.keys())
        counts["same_unique_pixel_and_class"] += len(shared)
        if not shared:
            continue
        ref_idx = np.fromiter((ref[key] for key in shared), dtype=np.int64)
        pred_idx = output_idx[np.fromiter((pred[key] for key in shared), dtype=np.int64)]
        image_gap = np.linalg.norm(uv[ref_idx] - output_uv[pred_idx], axis=1)
        same_attrs = np.all(np.isclose(candidate[ref_idx, 3:15],
                                       output[pred_idx, 3:15], atol=1e-5, rtol=0), axis=1)
        same_candidate = (image_gap <= 1e-3) & same_attrs
        counts["verified_same_candidate"] += int(np.count_nonzero(same_candidate))
        ref_idx = ref_idx[same_candidate]
        pred_idx = pred_idx[same_candidate]
        image_gap = image_gap[same_candidate]
        if not len(ref_idx):
            continue

        lidar_file = args.lidar_root / "training/velodyne" / f"{frame}.bin"
        xyz = np.fromfile(lidar_file, dtype=np.float32).reshape(-1, 4)[:, :3]
        l2c = read_calib(args.lidar_root / "training/calib" / f"{frame}.txt")
        lidar_uv, lidar_depth, lidar_valid = project(xyz, l2c, p2)
        lidar_uv, lidar_depth = lidar_uv[lidar_valid], lidar_depth[lidar_valid]
        if not len(lidar_uv):
            continue
        distance, nearest = cKDTree(lidar_uv).query(uv[ref_idx], k=1)
        z_lidar = lidar_depth[nearest]
        near = distance <= args.pixel_radius
        counts["lidar_within_radius"] += int(np.count_nonzero(near))
        good = near & (np.abs(np.log(z_lidar / anchor[ref_idx])) <= args.max_log_ratio)
        counts["paired_after_anchor_gate"] += int(np.count_nonzero(good))
        ref_idx, pred_idx = ref_idx[good], pred_idx[good]
        image_gap, distance, z_lidar = image_gap[good], distance[good], z_lidar[good]
        for i, j, gap, lidar_gap, z_gt in zip(ref_idx, pred_idx, image_gap, distance, z_lidar):
            z_a, z_r, z_d = float(anchor[i]), float(z_rhgm[i]), float(z_output[j])
            category = int(np.argmax(candidate[i, 7:15]))
            radar_depth_gap = float(np.min(np.abs(same_class_radar_depths[category] - z_r)))
            rows.append({"frame": frame, "candidate_index": int(i),
                         "diffusion_index": int(j),
                         "class_id": category,
                         "u": float(uv[i, 0]), "v": float(uv[i, 1]),
                         "z_anchor": z_a, "z_rhgm": z_r, "z_lidar": float(z_gt),
                         "r0": float(np.log(z_r / z_a)),
                         "rhat": float(np.log(z_d / z_a)),
                         "image_pixel_gap": float(gap), "lidar_pixel_gap": float(lidar_gap),
                         "rhgm_to_same_class_radar_depth_gap_m": radar_depth_gap,
                         "rhgm_abs_error_m": abs(z_r - z_gt),
                         "diffusion_abs_error_m": abs(z_d - z_gt)})
        if number % 50 == 0 or number == len(ids):
            print(f"audited {number}/{len(ids)} frames", flush=True)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_prefix.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {"split": args.split, "frames": len(ids),
              "require_rhgm_in_range": args.require_rhgm_in_range,
              "pixel_radius": args.pixel_radius,
              "max_log_ratio": args.max_log_ratio, "counts": counts,
              "paired": describe(rows), "per_frame": {frame: describe([row for row in rows
                                                              if row["frame"] == frame])
                                                   for frame in ids},
              "csv": str(csv_path)}
    json_path = args.output_prefix.with_suffix(".json")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"counts": counts, "paired": report["paired"],
                      "csv": str(csv_path), "json": str(json_path)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
