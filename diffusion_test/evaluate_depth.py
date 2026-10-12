"""Paired camera-depth evaluation on held-out VoD LiDAR projections."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, RADAR_ROOT, RHGM_DIR, frame_ids, read_calib
from depth_data import _record, make_candidates, project


def unique_pixel_index(uv, classes):
    """Map one-decimal-pixel/class keys to indices; discard ambiguous duplicates."""
    result = {}
    duplicates = set()
    rounded = np.rint(uv * 10).astype(np.int64)
    for index, (pixel, category) in enumerate(zip(rounded, classes)):
        key = (int(pixel[0]), int(pixel[1]), int(category))
        if key in result:
            duplicates.add(key)
        else:
            result[key] = index
    for key in duplicates:
        del result[key]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diffusion-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=RHGM_DIR)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--max-frames", type=int, default=50,
                        help="0 means the complete val split")
    parser.add_argument("--pixel-radius", type=float, default=3.0)
    parser.add_argument("--max-log-ratio", type=float, default=0.4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_frames < 0 or args.pixel_radius <= 0 or args.max_log_ratio <= 0:
        parser.error("invalid frame count or matching threshold")
    ids = frame_ids("val", args.radar_root)
    if args.max_frames:
        ids = ids[:args.max_frames]
    rhgm_error, diffusion_error, radar_error, sampled_log_ratio = [], [], [], []
    rhgm_signed, diffusion_signed, radar_signed = [], [], []
    candidate_pixels = common_pixels = lidar_near_pixels = 0
    frames_with_matches = 0
    for frame_id in ids:
        _, _, uv, anchor_depth, candidate, radar_to_camera, p2 = make_candidates(
            frame_id, args.source, args.radar_root, args.lidar_root)
        candidate_pixels += len(candidate)
        if not len(candidate):
            continue
        output = _record(args.diffusion_dir, frame_id)["virtual_points"]
        if not len(output):
            continue
        _, rhgm_depth, _ = project(candidate[:, :3], radar_to_camera, p2)
        output_uv, output_depth, output_valid = project(output[:, :3], radar_to_camera, p2)
        candidate_classes = np.argmax(candidate[:, 7:15], axis=1)
        output_classes = np.argmax(output[:, 7:15], axis=1)
        reference = unique_pixel_index(uv, candidate_classes)
        prediction = unique_pixel_index(output_uv[output_valid], output_classes[output_valid])
        valid_output_depth = output_depth[output_valid]
        common = sorted(reference.keys() & prediction.keys())
        common_pixels += len(common)
        if not common:
            continue
        ref_idx = np.fromiter((reference[key] for key in common), dtype=np.int64)
        pred_idx = np.fromiter((prediction[key] for key in common), dtype=np.int64)
        lidar_file = args.lidar_root / "training/velodyne" / f"{frame_id}.bin"
        lidar_xyz = np.fromfile(lidar_file, dtype=np.float32).reshape(-1, 4)[:, :3]
        lidar_to_camera = read_calib(args.lidar_root / "training/calib" / f"{frame_id}.txt")
        lidar_uv, lidar_depth, lidar_valid = project(lidar_xyz, lidar_to_camera, p2)
        lidar_uv, lidar_depth = lidar_uv[lidar_valid], lidar_depth[lidar_valid]
        if not len(lidar_uv):
            continue
        distance, nearest = cKDTree(lidar_uv).query(uv[ref_idx], k=1)
        true_depth = lidar_depth[nearest]
        lidar_near_pixels += int(np.count_nonzero(distance <= args.pixel_radius))
        good = (distance <= args.pixel_radius)
        good &= np.abs(np.log(true_depth / anchor_depth[ref_idx])) <= args.max_log_ratio
        if not np.any(good):
            continue
        frames_with_matches += 1
        ref_idx, pred_idx, true_depth = ref_idx[good], pred_idx[good], true_depth[good]
        rhgm_error.extend(np.abs(rhgm_depth[ref_idx] - true_depth).tolist())
        diffusion_error.extend(np.abs(valid_output_depth[pred_idx] - true_depth).tolist())
        radar_error.extend(np.abs(anchor_depth[ref_idx] - true_depth).tolist())
        rhgm_signed.extend((rhgm_depth[ref_idx] - true_depth).tolist())
        diffusion_signed.extend((valid_output_depth[pred_idx] - true_depth).tolist())
        radar_signed.extend((anchor_depth[ref_idx] - true_depth).tolist())
        sampled_log_ratio.extend(np.log(valid_output_depth[pred_idx] /
                                           anchor_depth[ref_idx]).tolist())
    if not rhgm_error:
        raise RuntimeError("No paired LiDAR depth labels found")
    result = {"evaluated_frames": len(ids), "frames_with_matches": frames_with_matches,
              "paired_pixels": len(rhgm_error), "pixel_radius": args.pixel_radius,
              "max_log_ratio": args.max_log_ratio,
              "candidate_pixels": candidate_pixels, "common_pixels": common_pixels,
              "lidar_within_radius_pixels": lidar_near_pixels,
              "paired_fraction_of_candidates": len(rhgm_error) / candidate_pixels}
    for name, errors, signed in (("radar_anchor", radar_error, radar_signed),
                                 ("rhgm", rhgm_error, rhgm_signed),
                                 ("diffusion", diffusion_error, diffusion_signed)):
        array = np.asarray(errors)
        signed_array = np.asarray(signed)
        result[name] = {"mae_m": float(np.mean(array)),
                        "median_ae_m": float(np.median(array)),
                        "p90_ae_m": float(np.quantile(array, 0.9)),
                        "bias_m": float(np.mean(signed_array)),
                        "rmse_m": float(np.sqrt(np.mean(signed_array ** 2))),
                        "fraction_ae_below_1m": float(np.mean(array < 1)),
                        "fraction_ae_below_2m": float(np.mean(array < 2))}
    rhgm_array = np.asarray(rhgm_error)
    diffusion_array = np.asarray(diffusion_error)
    ratio_array = np.abs(np.asarray(sampled_log_ratio))
    result["diffusion_diagnostics"] = {
        "fraction_lower_error_than_rhgm": float(np.mean(diffusion_array < rhgm_array)),
        "fraction_at_log_ratio_limit": float(np.mean(ratio_array >= args.max_log_ratio - 0.005)),
        "median_absolute_log_ratio": float(np.median(ratio_array)),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
