"""Train a tiny class conditioned offset MLP or DDPM on VoD training frames."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common import (LIDAR_ROOT, RADAR_ROOT, RHGM_DIR, OffsetNet, Schedule,
                    frame_ids, make_pairs)


def collect(ids, args, rng):
    features, targets = [], []
    for number, frame_id in enumerate(ids, 1):
        seeds, offsets = make_pairs(frame_id, args.source, args.radar_root,
                                    args.lidar_root, args.k, args.radius,
                                    args.max_seeds, rng)
        if len(seeds):
            features.append(seeds)
            targets.append(offsets / args.radius)
        if number % 50 == 0 or number == len(ids):
            print(f"paired {number}/{len(ids)} frames", flush=True)
    if not features:
        raise RuntimeError("No seed has k LiDAR neighbors within radius; check paths and calibration")
    return TensorDataset(torch.from_numpy(np.concatenate(features)),
                         torch.from_numpy(np.concatenate(targets)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("mlp", "diffusion"), required=True)
    parser.add_argument("--source", type=Path, default=RHGM_DIR)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-frames", type=int, default=300)
    parser.add_argument("--val-frames", type=int, default=30)
    parser.add_argument("--max-seeds", type=int, default=64)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--radius", type=float, default=2.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.k < 1 or args.radius <= 0 or args.train_frames < 1 or args.val_frames < 1:
        parser.error("k, radius, train-frames and val-frames must be positive")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    ids = frame_ids("train", args.radar_root)
    rng.shuffle(ids)
    if args.train_frames + args.val_frames > len(ids):
        parser.error("requested more frames than the train split contains")
    train_ids = ids[:args.train_frames]
    val_ids = ids[args.train_frames:args.train_frames + args.val_frames]
    print("Loading training pairs", flush=True)
    train = collect(train_ids, args, rng)
    print("Loading held-out training-frame pairs", flush=True)
    val = collect(val_ids, args, rng)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    model = OffsetNet(args.k, diffusion=args.method == "diffusion").to(device)
    schedule = Schedule().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, pin_memory=device == "cuda")
    val_loader = DataLoader(val, batch_size=args.batch_size)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sum = 0.0
        for seeds, target in loader:
            seeds, target = seeds.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            if args.method == "diffusion":
                loss = schedule.loss(model, seeds, target)
            else:
                loss = torch.nn.functional.smooth_l1_loss(model(seeds), target)
            loss.backward()
            optimizer.step()
            train_sum += loss.item() * len(seeds)
        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for seeds, target in val_loader:
                seeds, target = seeds.to(device), target.to(device)
                loss = (schedule.loss(model, seeds, target) if args.method == "diffusion"
                        else torch.nn.functional.smooth_l1_loss(model(seeds), target))
                val_sum += loss.item() * len(seeds)
        score = val_sum / len(val)
        print(f"epoch {epoch:02d}: train={train_sum / len(train):.5f} val={score:.5f}", flush=True)
        if score < best:
            best = score
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "method": args.method,
                        "k": args.k, "radius": args.radius, "seed": args.seed,
                        "train_ids": train_ids, "val_ids": val_ids,
                        "best_val_loss": best}, args.output)
    print(f"saved {args.output}; pairs: train={len(train)}, val={len(val)}")


if __name__ == "__main__":
    main()
