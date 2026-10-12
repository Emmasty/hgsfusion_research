"""Export and evaluate radar-prior candidates, base depths and proxy diffusion."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, POINT_RANGE, RADAR_ROOT, in_range, read_calib
from depth_data import project
from radar_prior_data import make_candidates, match_lidar
from radar_prior_model import BaseDepthModel, ResidualDenoiser, ResidualSchedule


def metrics(pred, target):
    if not len(pred):
        return {"count": 0}
    err = pred - target
    absolute = np.abs(err)
    return {"count": len(pred), "mae_m": float(absolute.mean()),
            "median_ae_m": float(np.median(absolute)),
            "p90_ae_m": float(np.percentile(absolute, 90)),
            "bias_m": float(err.mean())}


def inference(data, checkpoint, device, steps, draws, batch_size, seed):
    base = BaseDepthModel().to(device)
    denoiser = ResidualDenoiser().to(device)
    base.load_state_dict(checkpoint["base"])
    denoiser.load_state_dict(checkpoint["denoiser"])
    base.eval()
    denoiser.eval()
    schedule = ResidualSchedule().to(device)
    torch.manual_seed(seed + int(data["frame"]))
    base_xyz_parts, diff_xyz_parts, spread_parts = [], [], []
    with torch.no_grad():
        for start in range(0, len(data["features"]), batch_size):
            end = start + batch_size
            features = torch.from_numpy(data["features"][start:end]).to(device)
            patches = torch.from_numpy(data["patches"][start:end]).to(device)
            prior_depth = torch.from_numpy(data["prior_depth"][start:end]).to(device)
            condition, base_depth, _ = base(features, patches, prior_depth)
            condition = torch.cat((condition,
                                   ((base_depth - prior_depth) / 5)[:, None]), dim=1)
            ray = data["ray_radar"][start:end]
            base_xyz_parts.append(data["prior_xyz"][start:end] +
                                  ray * (base_depth.cpu().numpy() -
                                         data["prior_depth"][start:end])[:, None])
            samples = torch.stack([schedule.sample(denoiser, condition, steps)
                                   for _ in range(draws)]).cpu().numpy()
            residual = np.median(samples, axis=0)
            length = np.linalg.norm(residual, axis=1)
            residual *= np.minimum(1, 3.0 / np.maximum(length, 1e-9))[:, None]
            diff_xyz_parts.append(data["prior_xyz"][start:end] + residual)
            spread_parts.append(np.linalg.norm(samples.std(axis=0), axis=1))
    return (np.concatenate(base_xyz_parts).astype(np.float32),
            np.concatenate(diff_xyz_parts).astype(np.float32),
            np.concatenate(spread_parts).astype(np.float32))


def export_filter(data, diff_xyz, spread, voxel_size=0.5, max_per_voxel=4):
    """Geometry, sample spread and voxel budget; mask score only soft-weighted."""
    uv, depth, valid = project(diff_xyz, data["radar_to_camera"], data["p2"])
    height, width = data["image_shape"]
    valid &= in_range(diff_xyz)
    valid &= np.isfinite(diff_xyz).all(axis=1)
    residual_norm = np.linalg.norm(diff_xyz - data["prior_xyz"], axis=1)
    confidence = (np.exp(-spread / 2) * np.exp(-residual_norm / 3) *
                  (0.7 + 0.3 * data["mask_score"]) *
                  (0.7 + 0.3 * data["image_quality"]))
    keep = np.zeros(len(diff_xyz), bool)
    counts = {}
    for idx in np.argsort(-confidence):
        if not valid[idx]:
            continue
        voxel = tuple(np.floor((diff_xyz[idx] - POINT_RANGE[:3]) / voxel_size).astype(int))
        if counts.get(voxel, 0) >= max_per_voxel:
            continue
        keep[idx] = True
        counts[voxel] = counts.get(voxel, 0) + 1
    return keep, confidence.astype(np.float32), uv


def lidar_recall(data, lidar_root, clouds, radius=2.0, support_radius=20.0):
    """LiDAR target coverage only for pixels near a projected original radar point."""
    frame = data["frame"]
    lidar_root = Path(lidar_root)
    xyz = np.fromfile(lidar_root / "training/velodyne" / f"{frame}.bin",
                      np.float32).reshape(-1, 4)[:, :3]
    l2c = read_calib(lidar_root / "training/calib" / f"{frame}.txt")
    target_uv, target_depth, valid = project(xyz, l2c, data["p2"])
    height, width = data["image_shape"]
    valid &= (target_uv[:, 0] >= 0) & (target_uv[:, 0] < width)
    valid &= (target_uv[:, 1] >= 0) & (target_uv[:, 1] < height)
    target_uv, target_depth = target_uv[valid], target_depth[valid]
    radar_uv, _, radar_ok = project(data["raw_radar"][:, :3],
                                    data["radar_to_camera"], data["p2"])
    radar_ok &= (radar_uv[:, 0] >= 0) & (radar_uv[:, 0] < width)
    radar_ok &= (radar_uv[:, 1] >= 0) & (radar_uv[:, 1] < height)
    radar_ok &= in_range(data["raw_radar"][:, :3])
    if not radar_ok.any():
        return {"radar_supported_lidar_targets": 0}
    near_radar, _ = cKDTree(radar_uv[radar_ok]).query(target_uv)
    supported = near_radar <= support_radius
    target_uv, target_depth = target_uv[supported], target_depth[supported]
    result = {"radar_supported_lidar_targets": len(target_uv)}
    for name, points in clouds.items():
        uv, depth, valid = project(points, data["radar_to_camera"], data["p2"])
        valid &= (uv[:, 0] >= 0) & (uv[:, 0] < width)
        valid &= (uv[:, 1] >= 0) & (uv[:, 1] < height)
        valid &= in_range(points)
        if not valid.any() or not len(target_uv):
            result[name] = {"matched": 0, "fraction": 0.0,
                            "depth_consistent_2m": 0}
            continue
        gap, nearest = cKDTree(uv[valid]).query(target_uv)
        matched = int(np.count_nonzero(gap <= radius))
        z_nearest = depth[valid][nearest]
        depth_consistent = int(np.count_nonzero(
            (gap <= radius) & (np.abs(z_nearest - target_depth) <= 2)))
        result[name] = {"matched": matched, "fraction": matched / len(target_uv),
                        "depth_consistent_2m": depth_consistent}
    return result


def plot_preview(path, image_path, data, base_xyz, diff_xyz, keep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    clouds = [("Original radar", data["raw_radar"][:, :3]),
              ("Spherical prior", data["prior_xyz"]),
              ("Base depth", base_xyz), ("Diffusion filtered", diff_xyz[keep])]
    fig, axes = plt.subplots(2, 2, figsize=(20, 12), constrained_layout=True)
    for ax, (title, xyz) in zip(axes.ravel(), clouds):
        uv, _, valid = project(xyz, data["radar_to_camera"], data["p2"])
        valid &= (uv[:, 0] >= 0) & (uv[:, 0] < image.shape[1])
        valid &= (uv[:, 1] >= 0) & (uv[:, 1] < image.shape[0])
        ax.imshow(image)
        ax.scatter(uv[valid, 0], uv[valid, 1], s=1.5, c="#08d9ff", alpha=0.55)
        ax.set_title(f"{title}: {int(valid.sum())} visible")
        ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--mask-file", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-anchors", type=int, default=0,
                        help="0 uses every visible raw radar return")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--blank-image-condition", action="store_true",
                        help="Stress test: zero RGB patches and mask score after candidate construction")
    args = parser.parse_args()
    if min(args.steps, args.draws, args.batch_size) <= 0 or args.max_anchors < 0:
        parser.error("steps, draws and batch size must be positive")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt.get("method") != "radar_prior_proxy_residual_diffusion_v1":
        parser.error("wrong checkpoint method")
    cfg = ckpt["config"]
    data = make_candidates(args.frame, args.radar_root, args.lidar_root,
                           args.mask_file, cfg["samples_per_anchor"],
                           cfg["sigma_range"], cfg["sigma_az_deg"],
                           cfg["sigma_el_deg"], cfg["patch_size"],
                           args.max_anchors, cfg["seed"])
    if args.blank_image_condition:
        data["patches"].fill(0)
        data["features"][:, 21:23] = 0
        data["mask_score"].fill(0)
        data["image_quality"].fill(0)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    base_xyz, diff_xyz, spread = inference(data, ckpt, device, args.steps,
                                           args.draws, args.batch_size, cfg["seed"])
    keep, confidence, diff_uv = export_filter(data, diff_xyz, spread)
    output = args.output_prefix
    output.parent.mkdir(parents=True, exist_ok=True)
    # No LiDAR targets or fabricated Doppler/RCS values enter this inference artifact.
    np.savez_compressed(output.with_suffix(".npz"),
                        raw_radar=data["raw_radar"], source_radar_index=data["source_index"],
                        prior_xyz=data["prior_xyz"], base_xyz=base_xyz,
                        diffusion_xyz=diff_xyz, diffusion_exported_xyz=diff_xyz[keep],
                        candidate_uv=data["uv"], diffusion_uv=diff_uv,
                        mask_score=data["mask_score"], image_quality=data["image_quality"],
                        confidence=confidence, export_keep=keep, sample_spread=spread)
    matched, target = match_lidar(data, args.lidar_root, cfg["pixel_radius"])
    camera_z = data["radar_to_camera"][2, :3]
    camera_tz = data["radar_to_camera"][2, 3]
    depths = {"prior": data["prior_depth"],
              "base": base_xyz @ camera_z + camera_tz,
              "diffusion": diff_xyz @ camera_z + camera_tz}
    valid = matched & np.isfinite(depths["diffusion"]) & (depths["diffusion"] > 0)
    def summarize(selected):
        return {name: metrics(value[selected], target[selected])
                for name, value in depths.items()}
    outside = data["mask_score"] == 0
    report = {"frame": args.frame, "train_frame": args.frame in ckpt["train_frames"],
              "method": ckpt["method"], "lidar_use": "evaluation only; not inference input",
              "blank_image_condition": args.blank_image_condition,
              "candidate_rule": "all detector-range radar anchors; Gaussian spherical offsets",
              "mask_rule": "score times binary mask is a soft proxy; never a gate",
              "pixel_radius": cfg["pixel_radius"], "draws": args.draws, "steps": args.steps,
              "valid_radar_anchors": data["valid_anchor_count"],
              "image_visible_radar_anchors": data["image_visible_anchor_count"],
              "candidate_points": len(data["uv"]),
              "image_visible_candidates": int(data["image_visible"].sum()),
              "outside_mask_candidates": int(outside.sum()),
              "exported_diffusion_points": int(keep.sum()),
              "matched_candidate_points": int(valid.sum()),
              "all_matched": summarize(valid),
              "outside_mask_matched": summarize(valid & outside),
              "inside_mask_matched": summarize(valid & ~outside),
              "lidar_target_coverage": lidar_recall(
                  data, args.lidar_root,
                  {"raw_radar": data["raw_radar"][:, :3],
                   "prior": data["prior_xyz"], "base": base_xyz,
                   "diffusion_all": diff_xyz,
                   "diffusion_exported": diff_xyz[keep],
                   "enhanced_prior": np.concatenate((data["raw_radar"][:, :3],
                                                     data["prior_xyz"])),
                   "enhanced_base": np.concatenate((data["raw_radar"][:, :3],
                                                    base_xyz)),
                   "enhanced_diffusion_all": np.concatenate((data["raw_radar"][:, :3],
                                                             diff_xyz)),
                   "enhanced_diffusion": np.concatenate((data["raw_radar"][:, :3],
                                                         diff_xyz[keep]))}),
              "note": "Candidate-centric LiDAR pairing; no depth gate. Lateral geometry and detector AP are not supervised or measured."}
    rows = []
    for idx in np.flatnonzero(valid):
        rows.append({"candidate_index": int(idx), "source_radar_index": int(data["source_index"][idx]),
                     "u": float(data["uv"][idx, 0]), "v": float(data["uv"][idx, 1]),
                     "mask_score": float(data["mask_score"][idx]),
                     "image_quality": float(data["image_quality"][idx]),
                     "exported": int(keep[idx]), "z_lidar": float(target[idx]),
                     **{f"z_{name}": float(depth[idx]) for name, depth in depths.items()},
                     **{f"ae_{name}_m": float(abs(depth[idx] - target[idx]))
                        for name, depth in depths.items()}})
    with output.with_suffix(".csv").open("w", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    if args.preview:
        plot_preview(output.with_suffix(".png"),
                     args.lidar_root / "training/image_2" / f"{args.frame}.jpg",
                     data, base_xyz, diff_xyz, keep)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
