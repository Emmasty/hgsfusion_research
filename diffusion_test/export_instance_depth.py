"""Export joint instance diffusion points, with all raw instance radar as condition."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from common import LIDAR_ROOT, POINT_RANGE, RADAR_ROOT, in_range
from depth_data import unproject
from instance_depth_data import collate_groups, load_instance_groups
from instance_depth_model import InstanceDepthDenoiser, InstanceDepthSchedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--mask-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--image-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--points-per-mask", type=int, default=0,
                        help="0 uses checkpoint value")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--fallback-uncertainty-scale", type=float, default=0,
                        help="Positive log-depth sample spread scale enables radar-anchor fallback")
    parser.add_argument("--fallback-max-log-correction", type=float, default=0,
                        help="Maximum absolute log-depth correction before confidence shrinkage")
    parser.add_argument("--max-camera-depth", type=float, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.draws, args.max_camera_depth) <= 0 or args.points_per_mask < 0:
        parser.error("steps, draws, and depth must be positive")
    fallback = bool(args.fallback_uncertainty_scale or args.fallback_max_log_correction)
    if fallback and (args.draws < 2 or args.fallback_uncertainty_scale <= 0
                     or args.fallback_max_log_correction <= 0
                     or not np.isfinite(args.fallback_uncertainty_scale)
                     or not np.isfinite(args.fallback_max_log_correction)):
        parser.error("fallback needs at least two draws and both positive fallback parameters")
    path = args.output_dir / f"{args.frame}.pkl.npy"
    if path.exists() and not args.overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if ckpt.get("method") not in ("instance_joint_raw_radar_diffusion_v1",
                                  "instance_joint_raw_radar_diffusion_v2"):
        parser.error("checkpoint is not an instance-joint raw-radar diffusion model")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    rng = np.random.default_rng(args.seed)
    groups, real, _ = load_instance_groups(
        args.frame, args.mask_file, args.radar_root, args.image_root,
        args.points_per_mask or ckpt["points_per_mask"], ckpt["patch_size"], rng)
    model = InstanceDepthDenoiser(mode=ckpt.get("model_variant", "radar_joint")).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    schedule = InstanceDepthSchedule().to(device)
    # Model variants have different parameter counts; reset after construction so
    # every variant starts each corresponding candidate group from the same noise.
    torch.manual_seed(args.seed)
    virtual_parts, uv_parts, anchor_parts, mask_parts = [], [], [], []
    all_uv, all_anchor, all_depth, all_mask, all_kept = [], [], [], [], []
    all_raw_depth, all_sample_std, all_fallback_alpha = [], [], []
    with torch.no_grad():
        for group in groups:
            for start in range(0, len(group["uv"]), ckpt["group_size"]):
                end = start + ckpt["group_size"]
                batch = {"radar": group["radar_features"],
                         "features": group["features"][start:end],
                         "patches": group["patches"][start:end]}
                radar, radar_mask, features, patches, candidate_mask = \
                    (tensor.to(device) for tensor in collate_groups([batch])[:5])
                samples = [schedule.sample(model, radar, radar_mask, features,
                                           patches, candidate_mask, args.steps)[0, :, 0]
                           for _ in range(args.draws)]
                # torch.median(dim=0) selects the lower middle value for an even
                # number of draws. With two draws that systematically favors the
                # smaller residual (and hence a shallower predicted depth).
                sample_stack = torch.stack(samples)
                raw_residual = torch.quantile(sample_stack, 0.5, dim=0).cpu().numpy()
                sample_std = sample_stack.std(dim=0, unbiased=False).cpu().numpy()
                if fallback:
                    spread_weight = np.exp(-sample_std / args.fallback_uncertainty_scale)
                    magnitude_weight = np.minimum(
                        1.0, args.fallback_max_log_correction /
                        np.maximum(np.abs(raw_residual), 1e-12))
                    fallback_alpha = spread_weight * magnitude_weight
                else:
                    fallback_alpha = np.ones_like(raw_residual)
                residual = raw_residual * fallback_alpha
                anchor = group["anchor_depth"][start:end]
                raw_depth = np.clip(anchor * np.exp(np.clip(raw_residual, -8, 8)),
                                    0.1, args.max_camera_depth)
                depth = np.clip(anchor * np.exp(np.clip(residual, -8, 8)),
                                0.1, args.max_camera_depth)
                uv = group["uv"][start:end]
                xyz = unproject(uv, depth, group["radar_to_camera"], group["p2"])
                virtual = np.concatenate((xyz, group["attributes"][start:end]),
                                         axis=1).astype(np.float32)
                keep = np.isfinite(virtual).all(axis=1) & in_range(virtual[:, :3])
                all_uv.append(uv)
                all_anchor.append(anchor)
                all_depth.append(depth)
                all_raw_depth.append(raw_depth)
                all_sample_std.append(sample_std)
                all_fallback_alpha.append(fallback_alpha)
                all_mask.append(np.full(len(uv), group["mask_index"], dtype=np.int32))
                all_kept.append(keep)
                virtual_parts.append(virtual[keep])
                uv_parts.append(uv[keep])
                anchor_parts.append(anchor[keep])
                mask_parts.append(np.full(int(np.count_nonzero(keep)),
                                          group["mask_index"], dtype=np.int32))
    virtual = (np.concatenate(virtual_parts) if virtual_parts else
               np.empty((0, 15), dtype=np.float32))
    candidate_uv = (np.concatenate(uv_parts) if uv_parts else
                    np.empty((0, 2), dtype=np.float64))
    anchor_depth = (np.concatenate(anchor_parts) if anchor_parts else
                    np.empty((0,), dtype=np.float64))
    mask_index = (np.concatenate(mask_parts) if mask_parts else
                  np.empty((0,), dtype=np.int32))
    all_candidate_uv = (np.concatenate(all_uv) if all_uv else
                        np.empty((0, 2), dtype=np.float64))
    all_anchor_depth = (np.concatenate(all_anchor) if all_anchor else
                        np.empty((0,), dtype=np.float64))
    all_predicted_depth = (np.concatenate(all_depth) if all_depth else
                           np.empty((0,), dtype=np.float64))
    all_raw_predicted_depth = (np.concatenate(all_raw_depth) if all_raw_depth else
                               np.empty((0,), dtype=np.float64))
    all_sample_log_std = (np.concatenate(all_sample_std) if all_sample_std else
                          np.empty((0,), dtype=np.float64))
    all_fallback_alpha_array = (np.concatenate(all_fallback_alpha) if all_fallback_alpha else
                                np.empty((0,), dtype=np.float64))
    all_mask_index = (np.concatenate(all_mask) if all_mask else
                      np.empty((0,), dtype=np.int32))
    all_in_range = (np.concatenate(all_kept) if all_kept else
                    np.empty((0,), dtype=bool))
    if len(real) and not len(virtual):
        virtual = np.zeros((1, 15), dtype=np.float32)
        virtual[0, 0] = POINT_RANGE[0] - 1000
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        np.save(handle, {"virtual_points": virtual, "real_points": real,
                         "candidate_uv": candidate_uv, "anchor_depth": anchor_depth,
                         "mask_index": mask_index,
                         "all_candidate_uv": all_candidate_uv,
                         "all_anchor_depth": all_anchor_depth,
                         "all_predicted_depth": all_predicted_depth,
                         "all_raw_predicted_depth": all_raw_predicted_depth,
                         "all_sample_log_std": all_sample_log_std,
                         "all_fallback_alpha": all_fallback_alpha_array,
                         "all_mask_index": all_mask_index,
                         "all_in_range": all_in_range,
                         "source": "raw_radar_instance_joint_diffusion",
                         "model_variant": ckpt.get("model_variant", "radar_joint"),
                         "training_objective": ckpt.get("supervision", "legacy_log_depth_only"),
                         "fallback_uncertainty_scale": args.fallback_uncertainty_scale,
                         "fallback_max_log_correction": args.fallback_max_log_correction,
                         "draws": args.draws, "steps": args.steps,
                         "checkpoint_training_frames": ckpt["train_frames"]})
    os.replace(temp, path)
    print(f"saved {path}: virtual={len(candidate_uv)} radar={len(real)} "
          f"instances={len(groups)}")


if __name__ == "__main__":
    main()
