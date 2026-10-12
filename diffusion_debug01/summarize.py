"""Join stage-one and stage-two fixed candidates and make pooled diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


METHODS = ("prior", "base", "base_random", "diffusion_1d", "diffusion_3d")


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def stats(values):
    data = np.asarray(values, np.float64)
    return {"count": int(len(data)), "mean": float(data.mean()),
            "median": float(np.median(data)),
            "p90": float(np.percentile(data, 90))}


def group(rows, field, limits):
    result = []
    for lo, hi in zip(limits[:-1], limits[1:]):
        selected = [row for row in rows if lo <= float(row[field]) < hi]
        result.append({"from": lo, "to": hi if np.isfinite(hi) else "inf",
                       "count": len(selected),
                       **{f"{name}_mae_m": float(np.mean(
                           [float(row[f"ae_{name}_m"]) for row in selected]))
                          if selected else None for name in METHODS}})
    return result


def pearson(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.corrcoef(a, b)[0, 1])


def plot_summary(path, rows, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    names = ["Prior", "Base", "Base+noise", "1D diffusion", "3D diffusion"]
    values = [report["pooled_mae_m"][name] for name in METHODS]
    axes[0, 0].bar(names, values, color=["#999999", "#2c7fb8", "#7fcdbb",
                                           "#fdae61", "#d7191c"])
    axes[0, 0].tick_params(axis="x", rotation=20)
    axes[0, 0].set_ylabel("Depth MAE (m)")
    base = np.asarray([float(row["r_base_m"]) for row in rows])
    r1 = np.asarray([float(row["r_diffusion_1d_m"]) for row in rows])
    r3 = np.asarray([float(row["r_diffusion_3d_m"]) for row in rows])
    subset = np.linspace(0, len(rows) - 1, min(len(rows), 2500)).astype(int)
    axes[0, 1].scatter(base[subset], r3[subset], s=3, alpha=0.2, label="3D")
    axes[0, 1].scatter(base[subset], r1[subset], s=3, alpha=0.2, label="1D")
    axes[0, 1].plot([-5, 5], [-5, 5], color="black", lw=1)
    axes[0, 1].set(xlabel="Base residual (m)", ylabel="Diffusion residual (m)")
    axes[0, 1].legend()
    bins = report["groups"]["prior_lidar_depth_gap_m"]
    labels = [f"{v['from']}–{v['to']}" for v in bins]
    for name, label in [("base", "Base"), ("diffusion_1d", "1D"),
                        ("diffusion_3d", "3D")]:
        axes[1, 0].plot(labels, [v[f"{name}_mae_m"] for v in bins],
                        marker="o", label=label)
    axes[1, 0].set(xlabel="|prior depth – LiDAR depth| (m)", ylabel="Depth MAE (m)")
    axes[1, 0].legend()
    drift = np.asarray([float(row["diffusion_3d_pixel_drift"]) for row in rows])
    axes[1, 1].hist(np.clip(drift, 0, 200), bins=50, color="#d7191c", alpha=0.7)
    axes[1, 1].set(xlabel="3D diffusion pixel drift, clipped at 200 px",
                   ylabel="Matched candidate count")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-dir", type=Path, required=True)
    parser.add_argument("--stage2-dir", type=Path, required=True)
    parser.add_argument("--frames", nargs="+", required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.frames)) != len(args.frames):
        parser.error("frame IDs must be unique")
    combined = []
    per_frame = []
    check_max_roundtrip = 0.0
    check_max_1d_drift = 0.0
    unique_lidar = 0
    virtual_duplicate_voxels = 0
    virtual_near_raw = 0
    union_duplicate_voxels = 0
    incremental_duplicate_voxels = 0
    cap_weighted = 0.0
    lateral_mean_weighted = 0.0
    lateral_count = 0
    for frame in args.frames:
        first = json.loads((args.stage1_dir / f"{frame}.json").read_text())
        second = json.loads((args.stage2_dir / f"{frame}.json").read_text())
        if first["train_frame"] or second["train_frame"]:
            parser.error(f"{frame} is a training frame")
        if first["candidate_count"] != second["candidate_count"]:
            raise ValueError(f"{frame}: candidate count changed")
        a = read_rows(args.stage1_dir / f"{frame}.csv")
        b = read_rows(args.stage2_dir / f"{frame}.csv")
        if len(a) != len(b):
            raise ValueError(f"{frame}: LiDAR matched count changed")
        frame_rows = []
        for old, new in zip(a, b):
            for key in ("frame", "candidate_index", "source_radar_index", "lidar_index"):
                if old[key] != new[key]:
                    raise ValueError(f"{frame}: mismatched pairing at candidate {old['candidate_index']}")
            for old_key, new_key in (("z_prior", "z_prior"), ("z_base", "z_base_teacher"),
                                     ("z_lidar", "z_lidar"), ("pixel_gap", "pixel_gap")):
                if abs(float(old[old_key]) - float(new[new_key])) > 1e-3:
                    raise ValueError(f"{frame}: changed {old_key} at candidate {old['candidate_index']}")
            row = {
                "frame": frame, "candidate_index": old["candidate_index"],
                "source_radar_index": old["source_radar_index"],
                "lidar_index": old["lidar_index"], "pixel_gap": old["pixel_gap"],
                "z_lidar": old["z_lidar"], "prior_lidar_depth_gap_m": old["prior_lidar_depth_gap_m"],
                "lidar_in_detector_range": old["lidar_in_detector_range"],
                "r_base_m": old["r_base_m"],
                "r_diffusion_1d_m": new["r_diffusion_1d_m"],
                "r_diffusion_3d_m": old["r_diffusion_m"],
                "diffusion_3d_pixel_drift": old["diffusion_pixel_drift"],
                **{f"ae_{name}_m": new[f"ae_{name}_m"]
                   for name in ("prior", "base", "base_random", "diffusion_1d")},
                "ae_base_teacher_m": new["ae_base_teacher_m"],
                "ae_diffusion_3d_m": old["ae_diffusion_m"]}
            frame_rows.append(row)
        combined.extend(frame_rows)
        per_frame.append({"frame": frame, "candidate_count": first["candidate_count"],
                          "matched_count": len(frame_rows),
                          "mae_m": {name: float(np.mean(
                              [float(row[f"ae_{name}_m"]) for row in frame_rows]))
                              for name in METHODS},
                          "median_3d_pixel_drift": first["geometry_checks"][
                              "diffusion_pixel_drift"]["median"]})
        check_max_roundtrip = max(check_max_roundtrip,
                                  first["geometry_checks"]["max_prior_roundtrip_xyz_error_m"])
        check_max_1d_drift = max(check_max_1d_drift,
                                 second["geometry_checks"]["maximum_pixel_drift_by_method"][
                                     "diffusion_1d"])
        unique_lidar += first["pairing"]["unique_lidar_indices"]
        duplicate = first["duplicate_checks_0p1m_voxels"]["diffusion"]
        virtual_duplicate_voxels += duplicate["virtual_duplicate_voxel_rows"]
        virtual_near_raw += duplicate["virtual_near_raw_0p1m"]
        union_duplicate_voxels += duplicate["raw_plus_virtual_duplicate_voxel_rows"]
        incremental_duplicate_voxels += duplicate[
            "incremental_duplicate_voxel_rows_after_adding_virtual"]
        cap_weighted += (first["geometry_checks"]["diffusion_residual_at_3m_cap_fraction"] *
                         first["candidate_count"])
        off_ray = first["geometry_checks"]["diffusion_off_ray_residual_norm_m"]
        lateral_mean_weighted += off_ray["mean"] * off_ray["count"]
        lateral_count += off_ray["count"]
    report = {
        "frames": args.frames, "all_holdout": True,
        "same_candidate_source_lidar_pairings_verified": True,
        "candidate_count": sum(row["candidate_count"] for row in per_frame),
        "matched_candidate_count": len(combined),
        "unique_lidar_return_count": unique_lidar,
        "reused_lidar_pair_rows": len(combined) - unique_lidar,
        "lidar_outside_detector_range_pair_rows": sum(
            row["lidar_in_detector_range"] == "0" for row in combined),
        "pooled_mae_m": {name: float(np.mean(
            [float(row[f"ae_{name}_m"]) for row in combined])) for name in METHODS},
        "uncapped_base_teacher_mae_m": float(np.mean(
            [float(row["ae_base_teacher_m"]) for row in combined])),
        "pooled_median_ae_m": {name: float(np.median(
            [float(row[f"ae_{name}_m"]) for row in combined])) for name in METHODS},
        "residual_correlation_with_base": {
            "diffusion_1d": pearson(
                [r["r_base_m"] for r in combined],
                [r["r_diffusion_1d_m"] for r in combined]),
            "diffusion_3d_camera_depth": pearson(
                [r["r_base_m"] for r in combined],
                [r["r_diffusion_3d_m"] for r in combined])},
        "pixel_drift": {"diffusion_3d_matched": stats(
                            [float(r["diffusion_3d_pixel_drift"]) for r in combined]),
                        "diffusion_1d_max_all_candidates": check_max_1d_drift},
        "geometry_checks": {"max_prior_roundtrip_xyz_error_m": check_max_roundtrip,
                            "diffusion_3d_duplicate_0p1m_voxel_rows": virtual_duplicate_voxels,
                            "diffusion_3d_near_raw_0p1m": virtual_near_raw,
                            "raw_plus_diffusion_3d_duplicate_0p1m_voxel_rows":
                                union_duplicate_voxels,
                            "incremental_duplicate_0p1m_voxel_rows_from_diffusion_3d":
                                incremental_duplicate_voxels,
                            "diffusion_3d_residual_at_3m_cap_fraction":
                                cap_weighted / sum(row["candidate_count"] for row in per_frame),
                            "diffusion_3d_off_ray_residual_mean_m":
                                lateral_mean_weighted / lateral_count},
        "groups": {
            "lidar_in_detector_range": group(
                combined, "lidar_in_detector_range", [0, 1, 2]),
            "pixel_gap_px": group(combined, "pixel_gap", [0, 0.5, 1, 2, float("inf")]),
            "prior_lidar_depth_gap_m": group(
                combined, "prior_lidar_depth_gap_m", [0, 2, 5, 10, 20, float("inf")]),
            "lidar_camera_depth_m": group(
                combined, "z_lidar", [0, 10, 20, 40, 80, float("inf")])},
        "per_frame": per_frame}
    output = args.output_prefix
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    with output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=combined[0].keys())
        writer.writeheader()
        writer.writerows(combined)
    plot_summary(output.with_suffix(".png"), combined, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
