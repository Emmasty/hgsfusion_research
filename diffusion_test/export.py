"""Export Gaussian, MLP or diffusion virtual points in HGSFusion's .pkl.npy format."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from common import (POINT_RANGE, RADAR_ROOT, RHGM_DIR, OffsetNet, Schedule,
                    frame_ids, in_range, load_real)


def predict(seeds, method, model, schedule, radius, k, batch_size, steps, rng, device):
    if not len(seeds):
        return np.empty((0, k, 3), np.float32)
    if method == "gaussian":
        return rng.normal(0, 0.35, (len(seeds), k, 3)).astype(np.float32)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(seeds), batch_size):
            batch = torch.from_numpy(seeds[start:start + batch_size]).to(device)
            offset = schedule.sample(model, batch, steps) if method == "diffusion" else model(batch)
            chunks.append((offset * radius).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("gaussian", "mlp", "diffusion"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source", type=Path, default=RHGM_DIR)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means the complete split")
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument("--k", type=int, default=8, help="Gaussian points per seed")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_points < 1 or args.k < 1 or args.steps < 1:
        parser.error("max-points, k and steps must be positive")
    if args.method != "gaussian" and args.checkpoint is None:
        parser.error("--checkpoint is required for mlp and diffusion")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    model = None
    schedule = None
    radius = 2.0
    if args.method != "gaussian":
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        if ckpt["method"] != args.method:
            parser.error(f"checkpoint method is {ckpt['method']}, requested {args.method}")
        radius = ckpt["radius"]
        model = OffsetNet(ckpt["k"], diffusion=args.method == "diffusion").to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        if args.method == "diffusion":
            schedule = Schedule().to(device)
    ids = frame_ids(args.split, args.radar_root)
    if args.max_frames:
        ids = ids[:args.max_frames]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, frame_id in enumerate(ids, 1):
        path = args.output_dir / f"{frame_id}.pkl.npy"
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
        real = load_real(frame_id, args.source)
        eligible = real[in_range(real[:, :3]) & (real[:, 7:15].sum(axis=1) > 0)]
        k = model.k if model else args.k
        # Select seeds before generation; the same seed list and point budget
        # apply to Gaussian, MLP and diffusion when k and max-points match.
        eligible = eligible[:max(1, args.max_points // k)]
        offsets = predict(eligible, args.method, model, schedule, radius, k,
                          args.batch_size, args.steps, rng, device)
        lengths = np.linalg.norm(offsets, axis=2, keepdims=True)
        offsets *= np.minimum(1.0, radius / np.maximum(lengths, 1e-6))
        xyz = eligible[:, None, :3] + offsets
        # Keep the same point count for all three controls. Points crossing
        # the detector range boundary fall back to their real radar seed.
        xyz = np.where(in_range(xyz)[..., None], xyz, eligible[:, None, :3])
        attrs = np.broadcast_to(eligible[:, None, 3:15],
                                (len(eligible), k, 12))
        virtual = np.concatenate((xyz, attrs), axis=2).reshape(-1, 15)
        virtual = virtual[:args.max_points].astype(np.float32)
        if len(real) and not len(virtual):
            # vod_dataset.py marks points[-0:] as virtual when this array is
            # empty. One out-of-range sentinel avoids that indexing bug.
            virtual = np.zeros((1, 15), dtype=np.float32)
            virtual[0, 0] = POINT_RANGE[0] - 1000
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("wb") as handle:
            np.save(handle, {"virtual_points": virtual, "real_points": real})
        os.replace(temp, path)
        if index % 100 == 0 or index == len(ids):
            print(f"exported {index}/{len(ids)} frames to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
