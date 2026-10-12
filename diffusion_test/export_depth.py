"""Generate HGSFusion virtual radar points from diffusion-predicted camera depths."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from common import LIDAR_ROOT, POINT_RANGE, RADAR_ROOT, RHGM_DIR, frame_ids, in_range
from depth_data import make_candidates, unproject
from depth_model import DepthDenoiser, DepthSchedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=RHGM_DIR)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-points", type=int, default=0,
                        help="0 keeps all valid candidate pixels")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--samples-per-pixel", type=int, default=1,
                        help="Average this many diffusion depth residual draws")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.batch_size < 1 or args.steps < 1 or args.samples_per_pixel < 1
            or args.max_points < 0 or args.max_frames < 0):
        parser.error("invalid batch size, steps, draws, max-points or max-frames")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    torch.manual_seed(args.seed)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if ckpt.get("supervision") != "lidar_camera_depth":
        parser.error("checkpoint was not produced by train_depth.py")
    model = DepthDenoiser().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    schedule = DepthSchedule().to(device)
    ids = frame_ids(args.split, args.radar_root)
    if args.max_frames:
        ids = ids[:args.max_frames]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, frame_id in enumerate(ids, 1):
        path = args.output_dir / f"{frame_id}.pkl.npy"
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
        record, features, uv, anchor_depth, candidate, radar_to_camera, p2 = \
            make_candidates(frame_id, args.source, args.radar_root, args.lidar_root)
        if args.max_points:
            features, uv, anchor_depth, candidate = (array[:args.max_points]
                                                    for array in (features, uv, anchor_depth, candidate))
        samples = []
        with torch.no_grad():
            for start in range(0, len(features), args.batch_size):
                condition = torch.from_numpy(features[start:start + args.batch_size]).to(device)
                draws = [schedule.sample(model, condition, args.steps)
                         for _ in range(args.samples_per_pixel)]
                samples.append(torch.stack(draws).mean(dim=0).cpu().numpy())
        if samples:
            log_ratio = np.concatenate(samples).reshape(-1)
            log_ratio = np.clip(log_ratio, -ckpt["max_log_ratio"], ckpt["max_log_ratio"])
            depth = anchor_depth * np.exp(log_ratio)
            xyz = unproject(uv, depth, radar_to_camera, p2)
            virtual = np.concatenate((xyz, candidate[:, 3:15]), axis=1).astype(np.float32)
            virtual = virtual[in_range(virtual[:, :3])]
        else:
            virtual = np.empty((0, 15), dtype=np.float32)
        real = record["real_points"]
        if len(real) and not len(virtual):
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
