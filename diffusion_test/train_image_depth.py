"""One-frame image-conditioned depth diffusion smoke experiment."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common import LIDAR_ROOT, RADAR_ROOT
from depth_model import DepthSchedule
from image_depth_data import supervised_image_pairs
from image_depth_model import ImageDepthDenoiser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--mask-file", type=Path, required=True)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points-per-mask", type=int, default=256)
    parser.add_argument("--max-candidates", type=int, default=2048)
    parser.add_argument("--patch-size", type=int, default=11)
    parser.add_argument("--pixel-radius", type=float, default=3.0)
    parser.add_argument("--max-log-ratio", type=float, default=0.4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not args.mask_file.is_file():
        parser.error(f"missing {args.mask_file}; run segment_one.py first")
    if min(args.points_per_mask, args.max_candidates, args.patch_size,
           args.pixel_radius, args.max_log_ratio, args.epochs, args.batch_size) <= 0:
        parser.error("sample counts and matching thresholds must be positive")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    features, patches, target = supervised_image_pairs(
        args.frame, args.mask_file, args.radar_root, args.lidar_root,
        args.points_per_mask, args.max_candidates, args.patch_size,
        args.pixel_radius, args.max_log_ratio, rng)
    if len(target) < 10:
        raise RuntimeError(f"Only {len(target)} LiDAR depth labels; need at least 10")
    permutation = rng.permutation(len(target))
    held_out = max(1, len(target) // 5)
    train_idx, val_idx = permutation[held_out:], permutation[:held_out]
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(patches),
                            torch.from_numpy(target))
    train = torch.utils.data.Subset(dataset, train_idx)
    val = torch.utils.data.Subset(dataset, val_idx)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    model = ImageDepthDenoiser().to(device)
    schedule = DepthSchedule().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        pin_memory=device == "cuda")
    val_loader = DataLoader(val, batch_size=args.batch_size)
    best = float("inf")
    print(f"frame={args.frame} LiDAR-matched pixels={len(target)} "
          f"train={len(train)} held-out pixels={len(val)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_total = 0.0
        for condition, patch, depth in loader:
            condition, patch, depth = condition.to(device), patch.to(device), depth.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = schedule.loss(model, condition, depth, patch)
            loss.backward()
            optimizer.step()
            train_total += loss.item() * len(depth)
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for condition, patch, depth in val_loader:
                condition, patch, depth = condition.to(device), patch.to(device), depth.to(device)
                val_total += schedule.loss(model, condition, depth, patch).item() * len(depth)
        score = val_total / len(val)
        print(f"epoch {epoch:02d}: train={train_total / len(train):.5f} "
              f"held-out={score:.5f}", flush=True)
        if score < best:
            best = score
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "frame": args.frame,
                        "mask_file": str(args.mask_file),
                        "supervision": "single_frame_raw_radar_mask_lidar_depth_rgb_v2",
                        "patch_size": args.patch_size,
                        "points_per_mask": args.points_per_mask,
                        "max_log_ratio": args.max_log_ratio,
                        "best_held_out_noise_loss": best}, args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
