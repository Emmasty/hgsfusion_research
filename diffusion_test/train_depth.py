"""Train diffusion to predict candidate-pixel depth using sparse LiDAR supervision."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common import LIDAR_ROOT, RADAR_ROOT, RHGM_DIR, frame_ids
from depth_data import supervised_pairs
from depth_model import DepthDenoiser, DepthSchedule


def collect(ids, args, rng):
    conditions, targets = [], []
    for index, frame_id in enumerate(ids, 1):
        condition, depth = supervised_pairs(
            frame_id, args.source, args.radar_root, args.lidar_root,
            args.max_candidates, args.pixel_radius, args.max_log_ratio, rng)
        if len(condition):
            conditions.append(condition)
            targets.append(depth)
        if index % 50 == 0 or index == len(ids):
            print(f"paired {index}/{len(ids)} frames", flush=True)
    if not conditions:
        raise RuntimeError("No LiDAR depth matches; check calibration or increase --pixel-radius")
    return TensorDataset(torch.from_numpy(np.concatenate(conditions)),
                         torch.from_numpy(np.concatenate(targets)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RHGM_DIR)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-frames", type=int, default=300)
    parser.add_argument("--val-frames", type=int, default=30)
    parser.add_argument("--max-candidates", type=int, default=512)
    parser.add_argument("--pixel-radius", type=float, default=3.0)
    parser.add_argument("--max-log-ratio", type=float, default=0.4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.train_frames, args.val_frames, args.max_candidates,
           args.pixel_radius, args.max_log_ratio, args.epochs, args.batch_size) <= 0:
        parser.error("training counts and matching thresholds must be positive")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    ids = frame_ids("train", args.radar_root)
    rng.shuffle(ids)
    if args.train_frames + args.val_frames > len(ids):
        parser.error("requested more frames than the train split contains")
    train_ids = ids[:args.train_frames]
    val_ids = ids[args.train_frames:args.train_frames + args.val_frames]
    print("Loading training LiDAR depth matches", flush=True)
    train = collect(train_ids, args, rng)
    print("Loading held-out training-frame matches", flush=True)
    val = collect(val_ids, args, rng)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    model = DepthDenoiser().to(device)
    schedule = DepthSchedule().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        pin_memory=device == "cuda")
    val_loader = DataLoader(val, batch_size=args.batch_size)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for condition, depth in loader:
            condition, depth = condition.to(device), depth.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = schedule.loss(model, condition, depth)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(depth)
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for condition, depth in val_loader:
                condition, depth = condition.to(device), depth.to(device)
                val_total += schedule.loss(model, condition, depth).item() * len(depth)
        score = val_total / len(val)
        print(f"epoch {epoch:02d}: train={total / len(train):.5f} "
              f"val={score:.5f}", flush=True)
        if score < best:
            best = score
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "supervision": "lidar_camera_depth",
                        "max_log_ratio": args.max_log_ratio,
                        "pixel_radius": args.pixel_radius, "seed": args.seed,
                        "train_ids": train_ids, "val_ids": val_ids,
                        "best_val_loss": best}, args.output)
    print(f"saved {args.output}; depth matches: train={len(train)}, val={len(val)}")


if __name__ == "__main__":
    main()
