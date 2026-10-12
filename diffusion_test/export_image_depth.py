"""Export one frame of image-conditioned diffusion points for HGSFusion."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from common import LIDAR_ROOT, POINT_RANGE, RADAR_ROOT, in_range
from depth_data import unproject
from depth_model import DepthSchedule
from image_depth_data import make_image_candidates
from image_depth_model import ImageDepthDenoiser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--mask-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--points-per-mask", type=int)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--samples-per-pixel", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.steps, args.samples_per_pixel) <= 0:
        parser.error("batch size, steps and samples-per-pixel must be positive")
    path = args.output_dir / f"{args.frame}.pkl.npy"
    if path.exists() and not args.overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if ckpt.get("supervision") != "single_frame_raw_radar_mask_lidar_depth_rgb_v2":
        parser.error("checkpoint must be trained with the raw-radar mask pipeline")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    torch.manual_seed(args.seed)
    points_per_mask = args.points_per_mask or ckpt["points_per_mask"]
    rng = np.random.default_rng(args.seed)
    record, condition, uv, anchor_depth, attrs, patches, radar_to_camera, p2 = \
        make_image_candidates(args.frame, args.mask_file,
                              args.radar_root, args.lidar_root,
                              points_per_mask=points_per_mask,
                              patch_size=ckpt["patch_size"], rng=rng)
    model = ImageDepthDenoiser().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    schedule = DepthSchedule().to(device)
    samples = []
    with torch.no_grad():
        for start in range(0, len(condition), args.batch_size):
            batch = torch.from_numpy(condition[start:start + args.batch_size]).to(device)
            image_patch = torch.from_numpy(patches[start:start + args.batch_size]).to(device)
            draws = [schedule.sample(model, batch, args.steps, image_patch)
                     for _ in range(args.samples_per_pixel)]
            samples.append(torch.stack(draws).mean(dim=0).cpu().numpy())
    if samples:
        residual = np.clip(np.concatenate(samples).reshape(-1),
                           -ckpt["max_log_ratio"], ckpt["max_log_ratio"])
        depth = anchor_depth * np.exp(residual)
        xyz = unproject(uv, depth, radar_to_camera, p2)
        virtual = np.concatenate((xyz, attrs), axis=1).astype(np.float32)
        keep = in_range(virtual[:, :3])
        virtual = virtual[keep]
        candidate_uv = uv[keep]
        anchor_depth = anchor_depth[keep]
    else:
        virtual = np.empty((0, 15), np.float32)
        candidate_uv = np.empty((0, 2), np.float64)
        anchor_depth = np.empty((0,), np.float64)
    real = record["real_points"]
    if len(real) and not len(virtual):
        virtual = np.zeros((1, 15), dtype=np.float32)
        virtual[0, 0] = POINT_RANGE[0] - 1000
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        np.save(handle, {"virtual_points": virtual, "real_points": real,
                         "candidate_uv": candidate_uv,
                         "anchor_depth": anchor_depth,
                         "source": "raw_radar_and_instance_mask",
                         "checkpoint_training_frame": ckpt["frame"]})
    os.replace(temp, path)
    print(f"saved {path.resolve()} virtual={len(virtual)} radar={len(real)}")


if __name__ == "__main__":
    main()
