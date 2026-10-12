"""Train a LiDAR-depth-only teacher and radar-prior proxy diffusion."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common import LIDAR_ROOT, RADAR_ROOT, frame_ids
from radar_prior_data import make_candidates, match_lidar
from radar_prior_model import BaseDepthModel, ResidualDenoiser, ResidualSchedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--mask-dir", type=Path, help="Optional mask score proxy; never a gate")
    parser.add_argument("--frames", nargs="*", help="Defaults to radar-root ImageSets/train.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-anchor", type=int, default=8)
    parser.add_argument("--max-train-anchors", type=int, default=0,
                        help="0 uses every visible radar return; cap for a quick pilot")
    parser.add_argument("--sigma-range", type=float, default=0.4)
    parser.add_argument("--sigma-az-deg", type=float, default=1.0)
    parser.add_argument("--sigma-el-deg", type=float, default=0.5)
    parser.add_argument("--patch-size", type=int, default=9)
    parser.add_argument("--pixel-radius", type=float, default=2.0)
    parser.add_argument("--base-epochs", type=int, default=4)
    parser.add_argument("--diffusion-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--image-dropout", type=float, default=0.15)
    parser.add_argument("--diffusion-depth-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if (min(args.samples_per_anchor, args.patch_size, args.pixel_radius,
            args.base_epochs, args.diffusion_epochs, args.batch_size, args.lr) <= 0
            or args.max_train_anchors < 0 or not 0 <= args.image_dropout < 1):
        parser.error("invalid counts, radii, learning rate or image dropout")
    if min(args.sigma_range, args.sigma_az_deg, args.sigma_el_deg) <= 0:
        parser.error("prior sigmas must be positive")
    frames = args.frames or frame_ids("train", args.radar_root)
    if not frames or len(set(frames)) != len(frames):
        parser.error("training frames must be nonempty and unique")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    arrays = {name: [] for name in ("features", "patches", "prior_depth", "ray",
                                    "lidar_depth", "camera_z_axis")}
    counts = {}
    for frame in frames:
        mask_file = args.mask_dir / f"{frame}.npz" if args.mask_dir else None
        if mask_file is not None and not mask_file.is_file():
            parser.error(f"missing {mask_file}")
        data = make_candidates(frame, args.radar_root, args.lidar_root, mask_file,
                               args.samples_per_anchor, args.sigma_range,
                               args.sigma_az_deg, args.sigma_el_deg, args.patch_size,
                               args.max_train_anchors, args.seed)
        matched, target_depth = match_lidar(data, args.lidar_root, args.pixel_radius)
        n = int(matched.sum())
        counts[frame] = {"valid_anchors_sampled": data["valid_anchor_count"],
                         "image_visible_anchors": data["image_visible_anchor_count"],
                         "candidates": len(data["uv"]), "matched_lidar": n,
                         "outside_mask_candidates": int(np.count_nonzero(data["mask_score"] == 0))}
        print(f"{frame}: {counts[frame]}", flush=True)
        if not n:
            continue
        arrays["features"].append(data["features"][matched])
        arrays["patches"].append(data["patches"][matched])
        arrays["prior_depth"].append(data["prior_depth"][matched])
        arrays["ray"].append(data["ray_radar"][matched])
        arrays["lidar_depth"].append(target_depth[matched])
        arrays["camera_z_axis"].append(np.broadcast_to(
            data["radar_to_camera"][2, :3].astype(np.float32), (n, 3)).copy())
    if not arrays["features"]:
        raise RuntimeError("no LiDAR matched candidates; enlarge pixel radius")
    tensors = {name: torch.from_numpy(np.concatenate(parts)) for name, parts in arrays.items()}
    n_total = len(tensors["features"])
    rng = np.random.default_rng(args.seed)
    base = BaseDepthModel().to(device)
    optimizer = torch.optim.AdamW(base.parameters(), lr=args.lr)
    for epoch in range(args.base_epochs):
        base.train()
        errors = []
        for ids in np.array_split(rng.permutation(n_total),
                                  max(1, int(np.ceil(n_total / args.batch_size)))):
            batch = {key: value[ids].to(device) for key, value in tensors.items()}
            _, depth, shift = base(batch["features"], batch["patches"],
                                   batch["prior_depth"],
                                   drop_image=rng.random() < args.image_dropout)
            metric = F.smooth_l1_loss(depth, batch["lidar_depth"], beta=1)
            loss = metric + 0.005 * shift.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            errors.append(float(metric.detach()))
        print(f"base epoch {epoch + 1}: depth_smooth_l1_m={np.mean(errors):.4f}", flush=True)
    base.eval()
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    denoiser = ResidualDenoiser().to(device)
    schedule = ResidualSchedule().to(device)
    optimizer = torch.optim.AdamW(denoiser.parameters(), lr=args.lr)
    for epoch in range(args.diffusion_epochs):
        denoiser.train()
        loss_sum = noise_sum = depth_sum = 0.0
        for ids in np.array_split(rng.permutation(n_total),
                                  max(1, int(np.ceil(n_total / args.batch_size)))):
            batch = {key: value[ids].to(device) for key, value in tensors.items()}
            with torch.no_grad():
                condition, _, base_shift = base(batch["features"], batch["patches"],
                                                batch["prior_depth"], drop_image=False)
                condition_shift = base_shift
                if rng.random() < args.image_dropout:
                    condition, _, condition_shift = base(
                        batch["features"], batch["patches"], batch["prior_depth"],
                        drop_image=True)
                proxy_xyz = batch["ray"] * base_shift[:, None]
                condition = torch.cat((condition, (condition_shift / 5)[:, None]), dim=1)
            loss, noise_loss, depth_loss = schedule.loss(
                denoiser, condition, proxy_xyz.detach(), batch["prior_depth"],
                batch["lidar_depth"], batch["camera_z_axis"],
                args.diffusion_depth_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ids)
            noise_sum += float(noise_loss) * len(ids)
            depth_sum += float(depth_loss) * len(ids)
        print(f"diffusion epoch {epoch + 1}: loss={loss_sum/n_total:.4f} "
              f"noise={noise_sum/n_total:.4f} depth_smooth_l1_m={depth_sum/n_total:.4f}",
              flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = {"samples_per_anchor": args.samples_per_anchor,
              "sigma_range": args.sigma_range, "sigma_az_deg": args.sigma_az_deg,
              "sigma_el_deg": args.sigma_el_deg, "patch_size": args.patch_size,
              "pixel_radius": args.pixel_radius, "seed": args.seed}
    torch.save({"method": "radar_prior_proxy_residual_diffusion_v1",
                "base": base.state_dict(), "denoiser": denoiser.state_dict(),
                "config": config, "train_frames": frames, "train_counts": counts,
                "supervision": "LiDAR_only_depth_losses; diffusion_x0_frozen_base_proxy"},
               args.output)
    print(json.dumps({"checkpoint": str(args.output), "train_matched_candidates": n_total,
                      "train_frames": frames, "device": device}, indent=2), flush=True)


if __name__ == "__main__":
    main()
