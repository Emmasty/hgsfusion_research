"""Audit fixed radar-prior candidates and the existing 3D proxy diffusion export."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "diffusion_test"))
from common import in_range, read_calib  # noqa: E402
from depth_data import project, unproject  # noqa: E402
from radar_prior_data import make_candidates  # noqa: E402


def camera_values(xyz, data):
    uv, depth, valid = project(xyz, data["radar_to_camera"], data["p2"])
    height, width = data["image_shape"]
    in_image = valid & (uv[:, 0] >= 0) & (uv[:, 0] < width)
    in_image &= (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return uv, depth, in_image


def lidar_pair(data, lidar_root, radius):
    frame = data["frame"]
    lidar_root = Path(lidar_root)
    xyz = np.fromfile(lidar_root / "training/velodyne" / f"{frame}.bin",
                      dtype=np.float32).reshape(-1, 4)[:, :3]
    transform = read_calib(lidar_root / "training/calib" / f"{frame}.txt")
    uv, depth, valid = project(xyz, transform, data["p2"])
    height, width = data["image_shape"]
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] < width)
    valid &= (uv[:, 1] >= 0) & (uv[:, 1] < height)
    valid_ids = np.flatnonzero(valid)
    gap, nearest = cKDTree(uv[valid_ids]).query(data["uv"])
    matched = (gap <= radius) & data["image_visible"]
    return matched, gap, valid_ids[nearest], depth[valid_ids[nearest]], uv[valid_ids[nearest]]


def stat(values):
    values = np.asarray(values)
    if not len(values):
        return {"count": 0}
    return {"count": int(len(values)), "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90))}


def pearson(a, b):
    if len(a) < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def grouped(rows, field, edges):
    result = []
    values = np.asarray([row[field] for row in rows])
    for lo, hi in zip(edges[:-1], edges[1:]):
        selected = [row for row, value in zip(rows, values) if lo <= value < hi]
        result.append({"from": lo, "to": hi if np.isfinite(hi) else "inf",
                       "count": len(selected),
                       **{f"{name}_mae_m": float(np.mean([row[f"ae_{name}_m"] for row in selected]))
                          if selected else None for name in ("prior", "base", "diffusion")}})
    return result


def voxel_audit(xyz, raw_xyz, voxel_size):
    valid = in_range(xyz) & np.isfinite(xyz).all(axis=1)
    points = xyz[valid]
    raw = raw_xyz[in_range(raw_xyz) & np.isfinite(raw_xyz).all(axis=1)]
    voxel = np.floor(points / voxel_size).astype(np.int64)
    raw_voxel = np.floor(raw / voxel_size).astype(np.int64)
    virtual_unique = len(np.unique(voxel, axis=0))
    raw_unique = len(np.unique(raw_voxel, axis=0))
    combined_unique = len(np.unique(np.concatenate((raw_voxel, voxel)), axis=0))
    near_raw, _ = cKDTree(raw).query(points)
    return {"in_detector_range": len(points),
            "raw_in_detector_range": len(raw),
            "raw_unique_voxels": raw_unique,
            "raw_duplicate_voxel_rows": len(raw) - raw_unique,
            "unique_virtual_voxels": virtual_unique,
            "virtual_duplicate_voxel_rows": len(points) - virtual_unique,
            "raw_plus_virtual_rows": len(raw) + len(points),
            "raw_plus_virtual_unique_voxels": combined_unique,
            "raw_plus_virtual_duplicate_voxel_rows": len(raw) + len(points) - combined_unique,
            "incremental_duplicate_voxel_rows_after_adding_virtual":
                len(points) - (combined_unique - raw_unique),
            "virtual_near_raw_0p1m": int(np.count_nonzero(near_raw <= 0.1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--mask-file", type=Path, required=True)
    parser.add_argument("--radar-root", type=Path, required=True)
    parser.add_argument("--lidar-root", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--pixel-radius", type=float, default=2.0)
    args = parser.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    data = make_candidates(args.frame, args.radar_root, args.lidar_root,
                           args.mask_file, cfg["samples_per_anchor"],
                           cfg["sigma_range"], cfg["sigma_az_deg"],
                           cfg["sigma_el_deg"], cfg["patch_size"], 0, cfg["seed"])
    saved = np.load(args.export)
    n = len(data["prior_xyz"])
    if (len(saved["prior_xyz"]) != n or
            not np.array_equal(saved["source_radar_index"], data["source_index"]) or
            not np.allclose(saved["prior_xyz"], data["prior_xyz"], atol=1e-6) or
            not np.allclose(saved["candidate_uv"], data["uv"], atol=1e-6)):
        raise ValueError("saved export and regenerated candidate/source indices disagree")
    prior = data["prior_xyz"]
    base = np.asarray(saved["base_xyz"], np.float32)
    diff = np.asarray(saved["diffusion_xyz"], np.float32)
    if base.shape != prior.shape or diff.shape != prior.shape:
        raise ValueError("method outputs do not align one-to-one with candidates")
    prior_uv, z_prior, prior_visible = camera_values(prior, data)
    base_uv, z_base, base_visible = camera_values(base, data)
    diff_uv, z_diff, diff_visible = camera_values(diff, data)
    if not np.allclose(z_prior, data["prior_depth"], atol=1e-4):
        raise ValueError("saved prior camera depth disagrees with projection")
    matched, gap, lidar_index, z_lidar, lidar_uv = lidar_pair(
        data, args.lidar_root, args.pixel_radius)
    lidar_xyz = np.fromfile(args.lidar_root / "training/velodyne" / f"{args.frame}.bin",
                            dtype=np.float32).reshape(-1, 4)[:, :3]
    lidar_to_camera = read_calib(args.lidar_root / "training/calib" / f"{args.frame}.txt")
    lidar_to_radar = np.linalg.solve(data["radar_to_camera"], lidar_to_camera)
    lidar_radar_xyz = (lidar_xyz @ lidar_to_radar[:3, :3].T +
                       lidar_to_radar[:3, 3])
    lidar_in_detector_range = in_range(lidar_radar_xyz)
    selected = np.flatnonzero(matched & np.isfinite(z_diff) & (z_diff > 0))
    r_base = z_base - z_prior
    r_diff = z_diff - z_prior
    base_delta = base - prior
    diff_delta = diff - prior
    base_lateral = base_delta - data["ray_radar"] * r_base[:, None]
    diff_lateral = diff_delta - data["ray_radar"] * r_diff[:, None]
    rows = []
    for idx in selected:
        rows.append({"frame": args.frame, "candidate_index": int(idx),
                     "source_radar_index": int(data["source_index"][idx]),
                     "lidar_index": int(lidar_index[idx]),
                     "lidar_in_detector_range": int(lidar_in_detector_range[lidar_index[idx]]),
                     "u": float(data["uv"][idx, 0]), "v": float(data["uv"][idx, 1]),
                     "lidar_u": float(lidar_uv[idx, 0]), "lidar_v": float(lidar_uv[idx, 1]),
                     "pixel_gap": float(gap[idx]), "z_lidar": float(z_lidar[idx]),
                     "z_prior": float(z_prior[idx]), "z_base": float(z_base[idx]),
                     "z_diffusion": float(z_diff[idx]),
                     "prior_lidar_depth_gap_m": float(abs(z_prior[idx] - z_lidar[idx])),
                     "r_base_m": float(r_base[idx]), "r_diffusion_m": float(r_diff[idx]),
                     "residual_difference_m": float(r_diff[idx] - r_base[idx]),
                     "base_3d_residual_norm_m": float(np.linalg.norm(base_delta[idx])),
                     "diffusion_3d_residual_norm_m": float(np.linalg.norm(diff_delta[idx])),
                     "diffusion_pixel_drift": float(np.linalg.norm(diff_uv[idx] - prior_uv[idx])),
                     "mask_score": float(data["mask_score"][idx]),
                     **{f"ae_{name}_m": float(abs(z[idx] - z_lidar[idx]))
                        for name, z in (("prior", z_prior), ("base", z_base),
                                        ("diffusion", z_diff))}})
    lidar_reuse = np.asarray([row["lidar_index"] for row in rows], np.int64)
    subset = selected[:min(1000, len(selected))]
    roundtrip = unproject(data["uv"][subset], z_prior[subset],
                          data["radar_to_camera"], data["p2"])
    ray_camera_z = data["ray_radar"] @ data["radar_to_camera"][2, :3]
    height, width = data["image_shape"]
    border = data["image_visible"] & (
        (data["uv"][:, 0] < 2) | (data["uv"][:, 0] >= width - 2) |
        (data["uv"][:, 1] < 2) | (data["uv"][:, 1] >= height - 2))
    report = {
        "frame": args.frame, "candidate_count": n, "matched_count": len(rows),
        "train_frame": args.frame in ckpt["train_frames"],
        "same_candidate_and_source_index_verified": True,
        "residual_camera_depth_m": {
            "base": stat(r_base[selected]), "diffusion": stat(r_diff[selected]),
            "difference": stat(r_diff[selected] - r_base[selected]),
            "pearson": pearson(r_base[selected], r_diff[selected])},
        "matched_error_m": {name: stat([row[f"ae_{name}_m"] for row in rows])
                            for name in ("prior", "base", "diffusion")},
        "pairing": {"pixel_radius": args.pixel_radius,
                    "unique_lidar_indices": int(len(np.unique(lidar_reuse))),
                    "reused_lidar_rows": int(len(rows) - len(np.unique(lidar_reuse))),
                    "lidar_outside_detector_range_rows": int(sum(
                        row["lidar_in_detector_range"] == 0 for row in rows)),
                    "pixel_gap": stat(gap[selected]),
                    "prior_lidar_depth_gap_m": stat(abs(z_prior[selected] - z_lidar[selected]))},
        "groups": {
            "pixel_gap_px": grouped(rows, "pixel_gap", [0, 0.5, 1, 2, float("inf")]),
            "prior_lidar_depth_gap_m": grouped(
                rows, "prior_lidar_depth_gap_m", [0, 2, 5, 10, 20, float("inf")]),
            "lidar_camera_depth_m": grouped(rows, "z_lidar", [0, 10, 20, 40, 80, float("inf")])},
        "geometry_checks": {
            "max_prior_roundtrip_xyz_error_m": float(np.max(np.linalg.norm(
                roundtrip - prior[subset], axis=1))) if len(subset) else None,
            "max_ray_camera_depth_derivative_error": float(np.max(abs(ray_camera_z - 1))),
            "camera_z_vs_radar_euclidean_range_abs_m": stat(
                abs(z_prior[selected] - np.linalg.norm(prior[selected], axis=1))),
            "prior_image_visible": int(prior_visible.sum()),
            "base_image_visible": int(base_visible.sum()),
            "diffusion_image_visible": int(diff_visible.sum()),
            "candidates_within_2px_image_border": int(border.sum()),
            "base_pixel_drift": stat(np.linalg.norm(base_uv[selected] - prior_uv[selected], axis=1)),
            "diffusion_pixel_drift": stat(np.linalg.norm(diff_uv[selected] - prior_uv[selected], axis=1)),
            "base_off_ray_residual_norm_m": stat(np.linalg.norm(base_lateral[selected], axis=1)),
            "diffusion_off_ray_residual_norm_m": stat(np.linalg.norm(diff_lateral[selected], axis=1)),
            "diffusion_residual_at_3m_cap_fraction": float(np.mean(
                np.linalg.norm(diff_delta, axis=1) >= 2.999)),
            "base_detector_range": int(in_range(base).sum()),
            "diffusion_detector_range": int(in_range(diff).sum()),
            "saved_exported_count": int(np.count_nonzero(saved["export_keep"]))},
        "duplicate_checks_0p1m_voxels": {
            name: voxel_audit(points, data["raw_radar"][:, :3], 0.1)
            for name, points in (("prior", prior), ("base", base), ("diffusion", diff))}}
    out = args.output_prefix
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open("w", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
