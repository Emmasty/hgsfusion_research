"""Four-way comparison on identical radar anchors and candidate pixels."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "diffusion_test"))
from common import in_range  # noqa: E402
from depth_data import project  # noqa: E402
from radar_prior_data import make_candidates  # noqa: E402
from radar_prior_model import BaseDepthModel  # noqa: E402
from audit_stage1 import lidar_pair, pearson, stat  # noqa: E402
from oned_model import DepthDenoiser, DepthSchedule  # noqa: E402


METHODS = ("prior", "base", "base_random", "diffusion_1d")


def grouped_four(rows, field, edges):
    result = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        selected = [row for row in rows if lo <= row[field] < hi]
        result.append({"from": lo, "to": hi if np.isfinite(hi) else "inf",
                       "count": len(selected),
                       **{f"{name}_mae_m": float(np.mean([row[f"ae_{name}_m"]
                                                        for row in selected]))
                          if selected else None for name in METHODS}})
    return result


def sample_1d(data, checkpoint, steps, draws, batch_size, device):
    base = BaseDepthModel().to(device)
    base.load_state_dict(checkpoint["base_state"])
    base.eval()
    denoiser = DepthDenoiser().to(device)
    denoiser.load_state_dict(checkpoint["denoiser"])
    denoiser.eval()
    schedule = DepthSchedule().to(device)
    torch.manual_seed(checkpoint["candidate_config"]["seed"] + int(data["frame"]))
    shifts = []
    stds = []
    teacher_depths = []
    with torch.no_grad():
        for start in range(0, len(data["uv"]), batch_size):
            end = start + batch_size
            features = torch.from_numpy(data["features"][start:end]).to(device)
            patches = torch.from_numpy(data["patches"][start:end]).to(device)
            prior_depth = torch.from_numpy(data["prior_depth"][start:end]).to(device)
            condition, base_depth, teacher_shift = base(features, patches, prior_depth)
            condition = torch.cat((condition, (teacher_shift / 5)[:, None]), dim=1)
            samples = torch.stack([schedule.sample(denoiser, condition, steps)
                                   for _ in range(draws)]).cpu().numpy()
            shifts.append(np.median(samples, axis=0))
            stds.append(samples.std(axis=0))
            teacher_depths.append(base_depth.cpu().numpy())
    return np.concatenate(shifts), np.concatenate(stds), np.concatenate(teacher_depths)


def plot_diagnostic(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = np.asarray([row["r_base_m"] for row in rows])
    diffusion = np.asarray([row["r_diffusion_1d_m"] for row in rows])
    errors = {name: np.asarray([row[f"ae_{name}_m"] for row in rows]) for name in METHODS}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
    axes[0].scatter(base, diffusion, s=2, alpha=0.2)
    axes[0].plot([-5, 5], [-5, 5], color="black", lw=1)
    axes[0].set(xlabel="Base depth residual (m)", ylabel="1D diffusion residual (m)")
    for name, values in errors.items():
        axes[1].hist(np.clip(values, 0, 25), bins=40, alpha=0.35, label=name)
        axes[2].plot(np.linspace(0, 25, 101),
                     [np.mean(values <= threshold) for threshold in np.linspace(0, 25, 101)],
                     label=name)
    axes[1].set(xlabel="Absolute depth error, clipped at 25 m", ylabel="Candidate count")
    axes[2].set(xlabel="Absolute depth error threshold (m)", ylabel="Fraction at or below")
    axes[1].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-export", type=Path, required=True)
    parser.add_argument("--mask-file", type=Path, required=True)
    parser.add_argument("--radar-root", type=Path, required=True)
    parser.add_argument("--lidar-root", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--random-sigma-m", type=float, default=1.0)
    parser.add_argument("--max-3d-residual-m", type=float, default=3.0,
                        help="Same Euclidean 3D residual cap as the existing 3D diffusion")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.draws, args.batch_size, args.random_sigma_m,
           args.max_3d_residual_m) <= 0:
        parser.error("invalid sampling or random perturbation settings")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("method") != "radar_prior_1d_proxy_diffusion_v1":
        parser.error("wrong 1D checkpoint method")
    cfg = checkpoint["candidate_config"]
    data = make_candidates(args.frame, args.radar_root, args.lidar_root,
                           args.mask_file, cfg["samples_per_anchor"],
                           cfg["sigma_range"], cfg["sigma_az_deg"],
                           cfg["sigma_el_deg"], cfg["patch_size"], 0, cfg["seed"])
    old = np.load(args.baseline_export)
    if (not np.array_equal(data["source_index"], old["source_radar_index"]) or
            not np.allclose(data["prior_xyz"], old["prior_xyz"], atol=1e-6) or
            not np.allclose(data["uv"], old["candidate_uv"], atol=1e-6)):
        raise ValueError("candidate/source mismatch with existing 3D baseline export")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    diffusion_shift, sample_std, teacher_depth = sample_1d(
        data, checkpoint, args.steps, args.draws, args.batch_size, device)
    _, saved_base_depth, _ = project(old["base_xyz"], data["radar_to_camera"], data["p2"])
    if np.max(abs(teacher_depth - saved_base_depth)) > 1e-3:
        raise ValueError("frozen teacher depth differs from original baseline")
    z_prior = data["prior_depth"]
    z_base_teacher = saved_base_depth
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], int(args.frame), 41]))
    random_draws = rng.normal(0, args.random_sigma_m, (args.draws, len(z_prior)))
    random_shift = np.median(random_draws, axis=0)
    # All corrected methods use the existing 3D diffusion's 3 m Euclidean cap.
    # Keep the uncapped teacher separately for a faithful checkpoint audit.
    per_candidate_depth_cap = args.max_3d_residual_m / np.linalg.norm(
        data["ray_radar"], axis=1)
    z_base = np.maximum(0.1, z_prior + np.clip(
        z_base_teacher - z_prior, -per_candidate_depth_cap,
        per_candidate_depth_cap))
    z_random = np.maximum(0.1, z_prior + np.clip(
        z_base_teacher - z_prior + random_shift, -per_candidate_depth_cap,
        per_candidate_depth_cap))
    z_diff = np.maximum(0.1, z_prior + np.clip(
        diffusion_shift, -per_candidate_depth_cap, per_candidate_depth_cap))
    depths = {"prior": z_prior, "base": z_base,
              "base_random": z_random, "diffusion_1d": z_diff}
    xyz = {name: data["prior_xyz"] +
           data["ray_radar"] * (z - z_prior)[:, None]
           for name, z in depths.items()}
    matched, gap, lidar_index, z_lidar, lidar_uv = lidar_pair(
        data, args.lidar_root, cfg["pixel_radius"])
    # All methods have finite, positive depths; this is one fixed evaluation set.
    valid = matched & np.logical_and.reduce(
        [np.isfinite(value) & (value > 0) for value in depths.values()])
    ids = np.flatnonzero(valid)
    rows = []
    for idx in ids:
        rows.append({"frame": args.frame, "candidate_index": int(idx),
                     "source_radar_index": int(data["source_index"][idx]),
                     "lidar_index": int(lidar_index[idx]),
                     "pixel_gap": float(gap[idx]),
                     "u": float(data["uv"][idx, 0]), "v": float(data["uv"][idx, 1]),
                     "lidar_u": float(lidar_uv[idx, 0]), "lidar_v": float(lidar_uv[idx, 1]),
                     "z_lidar": float(z_lidar[idx]), "z_prior": float(z_prior[idx]),
                     "z_base_teacher": float(z_base_teacher[idx]),
                     "ae_base_teacher_m": float(abs(z_base_teacher[idx] - z_lidar[idx])),
                     "prior_lidar_depth_gap_m": float(abs(z_prior[idx] - z_lidar[idx])),
                     "mask_score": float(data["mask_score"][idx]),
                     "r_base_m": float(z_base[idx] - z_prior[idx]),
                     "r_diffusion_1d_m": float(z_diff[idx] - z_prior[idx]),
                     "diffusion_sample_std_m": float(sample_std[idx]),
                     **{f"z_{name}": float(depth[idx]) for name, depth in depths.items()
                        if name != "prior"},
                     **{f"ae_{name}_m": float(abs(depth[idx] - z_lidar[idx]))
                        for name, depth in depths.items()}})
    projection_drift = {}
    for name, points in xyz.items():
        uv, projected_depth, _ = project(points, data["radar_to_camera"], data["p2"])
        if np.max(abs(projected_depth - depths[name])) > 1e-3:
            raise ValueError(f"{name} camera-depth reconstruction mismatch")
        projection_drift[name] = float(np.max(np.linalg.norm(
            uv[data["image_visible"]] - data["uv"][data["image_visible"]], axis=1)))
    report = {
        "frame": args.frame, "train_frame": args.frame in checkpoint["train_frames"],
        "candidate_count": len(z_prior), "matched_count": len(rows),
        "same_anchor_candidate_and_teacher_verified": True,
        "random_perturbation": {"sigma_m": args.random_sigma_m,
                                "draws": args.draws,
                                "aggregation": "median of independent zero-mean Gaussian draws"},
        "sampled_method_euclidean_residual_cap_m": args.max_3d_residual_m,
        "diffusion": {"steps": args.steps, "draws": args.draws,
                      "residual_correlation_with_base": pearson(
                          z_base[ids] - z_prior[ids], z_diff[ids] - z_prior[ids]),
                      "sample_std_m": stat(sample_std[ids])},
        "matched_error_m": {name: stat([row[f"ae_{name}_m"] for row in rows])
                            for name in METHODS},
        "uncapped_base_teacher_error_m": stat(
            [row["ae_base_teacher_m"] for row in rows]),
        "groups": {
            "pixel_gap_px": grouped_four(rows, "pixel_gap", [0, 0.5, 1, 2, float("inf")]),
            "prior_lidar_depth_gap_m": grouped_four(
                rows, "prior_lidar_depth_gap_m", [0, 2, 5, 10, 20, float("inf")]),
            "lidar_camera_depth_m": grouped_four(
                rows, "z_lidar", [0, 10, 20, 40, 80, float("inf")])},
        "geometry_checks": {"maximum_pixel_drift_by_method": projection_drift,
                             "detector_range_count": {name: int(in_range(points).sum())
                                                      for name, points in xyz.items()}}}
    output = args.output_prefix
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix(".npz"),
                        raw_radar=data["raw_radar"], source_radar_index=data["source_index"],
                        candidate_uv=data["uv"], prior_xyz=xyz["prior"],
                        base_xyz=xyz["base"], base_teacher_xyz=old["base_xyz"],
                        base_random_xyz=xyz["base_random"],
                        diffusion_1d_xyz=xyz["diffusion_1d"],
                        mask_score=data["mask_score"], sample_std_m=sample_std)
    with output.with_suffix(".csv").open("w", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    if args.plot and rows:
        plot_diagnostic(output.with_suffix(".png"), rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
