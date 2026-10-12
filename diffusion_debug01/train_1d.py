"""Train only scalar residual diffusion; keep the v3 teacher and candidates fixed."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "diffusion_test"))
from common import frame_ids  # noqa: E402
from radar_prior_data import make_candidates, match_lidar  # noqa: E402
from radar_prior_model import BaseDepthModel  # noqa: E402
from oned_model import DepthDenoiser, DepthSchedule  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--radar-root", type=Path, required=True)
    parser.add_argument("--lidar-root", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-train-anchors", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--depth-weight", type=float, default=0.1)
    parser.add_argument("--image-dropout", type=float, default=0.15)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.max_train_anchors, args.epochs, args.batch_size, args.lr) <= 0:
        parser.error("training counts and learning rate must be positive")
    if args.depth_weight < 0 or not 0 <= args.image_dropout < 1:
        parser.error("invalid depth weight or dropout")
    previous = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    if previous.get("method") != "radar_prior_proxy_residual_diffusion_v1":
        parser.error("base checkpoint must be radar-prior v3")
    cfg = previous["config"]
    frames = frame_ids("train", args.radar_root)
    if frames != previous["train_frames"]:
        parser.error("base checkpoint train frames differ from current train.txt")
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    base = BaseDepthModel().to(device)
    base.load_state_dict(previous["base"])
    base.eval()
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    arrays = {key: [] for key in ("features", "patches", "prior_depth", "lidar_depth")}
    counts = {}
    for frame in frames:
        data = make_candidates(frame, args.radar_root, args.lidar_root,
                               args.mask_dir / f"{frame}.npz",
                               cfg["samples_per_anchor"], cfg["sigma_range"],
                               cfg["sigma_az_deg"], cfg["sigma_el_deg"],
                               cfg["patch_size"], args.max_train_anchors, cfg["seed"])
        selected, target = match_lidar(data, args.lidar_root, cfg["pixel_radius"])
        counts[frame] = {"candidate_count": len(data["uv"]),
                         "matched_count": int(selected.sum())}
        print(frame, counts[frame], flush=True)
        if not selected.any():
            continue
        arrays["features"].append(data["features"][selected])
        arrays["patches"].append(data["patches"][selected])
        arrays["prior_depth"].append(data["prior_depth"][selected])
        arrays["lidar_depth"].append(target[selected])
    if not arrays["features"]:
        raise RuntimeError("no LiDAR-depth matched training candidates")
    tensors = {key: torch.from_numpy(np.concatenate(parts)) for key, parts in arrays.items()}
    n_total = len(tensors["features"])
    denoiser = DepthDenoiser().to(device)
    schedule = DepthSchedule().to(device)
    optimizer = torch.optim.AdamW(denoiser.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        denoiser.train()
        losses = np.zeros(3)
        for ids in np.array_split(rng.permutation(n_total),
                                  max(1, int(np.ceil(n_total / args.batch_size)))):
            batch = {name: tensor[ids].to(device) for name, tensor in tensors.items()}
            with torch.no_grad():
                condition, _, proxy_shift = base(batch["features"], batch["patches"],
                                                 batch["prior_depth"])
                conditioned_shift = proxy_shift
                if rng.random() < args.image_dropout:
                    condition, _, conditioned_shift = base(
                        batch["features"], batch["patches"], batch["prior_depth"],
                        drop_image=True)
                condition = torch.cat((condition, (conditioned_shift / 5)[:, None]), dim=1)
            loss, noise, depth = schedule.loss(
                denoiser, condition, proxy_shift, batch["prior_depth"],
                batch["lidar_depth"], args.depth_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses += np.array([float(loss.detach()), float(noise), float(depth)]) * len(ids)
        losses /= n_total
        print(f"epoch {epoch+1}: total={losses[0]:.4f} noise={losses[1]:.4f} "
              f"depth_smooth_l1_m={losses[2]:.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"method": "radar_prior_1d_proxy_diffusion_v1",
                "denoiser": denoiser.state_dict(),
                "base_checkpoint": str(args.base_checkpoint),
                "base_state": previous["base"],
                "candidate_config": cfg, "train_frames": frames,
                "train_counts": counts, "max_train_anchors": args.max_train_anchors,
                "epochs": args.epochs, "image_dropout": args.image_dropout,
                "depth_weight": args.depth_weight,
                "supervision": "frozen_base_proxy_noise; LiDAR_only_metric_depth_loss"},
               args.output)
    print(json.dumps({"output": str(args.output), "matched_train_candidates": n_total,
                      "train_frames": frames}, indent=2), flush=True)


if __name__ == "__main__":
    main()
