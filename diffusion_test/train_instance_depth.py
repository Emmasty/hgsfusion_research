"""Train joint instance-depth diffusion from raw radar, masks, RGB and LiDAR."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import LIDAR_ROOT, RADAR_ROOT
from instance_depth_data import collate_groups, supervised_groups
from instance_depth_model import MODES, InstanceDepthDenoiser, InstanceDepthSchedule
from segment_one import CLASS_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pair", nargs=2, action="append", required=True,
                        metavar=("FRAME", "MASK_NPZ"),
                        help="Repeat for each training frame and its segmentation mask")
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODES, required=True)
    parser.add_argument("--points-per-mask", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--patch-size", type=int, default=11)
    parser.add_argument("--pixel-radius", type=float, default=3.0)
    parser.add_argument("--class-pixel-radius", action="append", default=[],
                        metavar="CLASS=PIXELS",
                        help="Override LiDAR pairing radius for a foreground class; repeatable")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--metric-loss-weight", type=float, default=0.5)
    parser.add_argument("--clean-loss-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.points_per_mask, args.group_size, args.patch_size, args.pixel_radius,
           args.epochs, args.batch_size, args.lr) <= 0:
        parser.error("counts, radius and learning rate must be positive")
    if args.patch_size < 3 or args.patch_size % 2 != 1:
        parser.error("patch size must be odd and at least 3")
    if args.metric_loss_weight < 0 or args.clean_loss_weight < 0:
        parser.error("loss weights must be nonnegative")
    class_pixel_radii = {}
    for spec in args.class_pixel_radius:
        name, sep, value = spec.partition("=")
        if not sep or name not in CLASS_NAMES:
            parser.error(f"invalid class radius {spec!r}; use CLASS=PIXELS, CLASS in {CLASS_NAMES}")
        try:
            radius = float(value)
        except ValueError:
            parser.error(f"invalid pixel radius {value!r}")
        if not np.isfinite(radius) or radius <= 0:
            parser.error("class pixel radii must be finite and positive")
        if name in class_pixel_radii:
            parser.error(f"duplicate class radius for {name}")
        class_pixel_radii[name] = radius
    class_pixel_ids = {CLASS_NAMES.index(name): radius
                       for name, radius in class_pixel_radii.items()}
    frames = [pair[0] for pair in args.train_pair]
    if len(set(frames)) != len(frames):
        parser.error("each training frame should appear once")
    for _, path in args.train_pair:
        if not Path(path).is_file():
            parser.error(f"missing mask file {path}")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    examples = []
    for frame, mask_file in args.train_pair:
        groups, counts = supervised_groups(
            frame, mask_file, args.radar_root, args.lidar_root,
            args.points_per_mask, args.patch_size, args.pixel_radius,
            args.group_size, rng, class_pixel_ids)
        examples.extend(groups)
        print(f"frame={frame} instances={counts['instances']} "
              f"candidates={counts['candidates']} matched_lidar={counts['matched']} "
              f"groups={len(groups)} matched_by_class="
              f"{ {CLASS_NAMES[k]: v for k, v in counts['matched_by_class'].items()} }",
              flush=True)
    if not examples:
        raise RuntimeError("No same-instance LiDAR matches were found")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = InstanceDepthDenoiser(mode=args.model).to(device)
    schedule = InstanceDepthSchedule().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate_groups, pin_memory=device == "cuda")
    for epoch in range(1, args.epochs + 1):
        model.train()
        weighted_loss, weighted_terms, total_points = 0.0, np.zeros(3), 0
        for batch in loader:
            radar, radar_mask, features, patches, candidate_mask, target, anchor_depth, lidar_depth = \
                (tensor.to(device) for tensor in batch)
            optimizer.zero_grad(set_to_none=True)
            loss, terms = schedule.loss(model, radar, radar_mask, features, patches,
                                        candidate_mask, target, anchor_depth, lidar_depth,
                                        clean_weight=args.clean_loss_weight,
                                        metric_weight=args.metric_loss_weight,
                                        return_terms=True)
            loss.backward()
            optimizer.step()
            n = int(candidate_mask.sum())
            weighted_loss += loss.item() * n
            weighted_terms += np.array([term.item() for term in terms]) * n
            total_points += n
        noise, log_depth, lidar_meters = weighted_terms / total_points
        print(f"epoch {epoch:02d} loss={weighted_loss / total_points:.5f} "
              f"noise={noise:.5f} log_depth={log_depth:.5f} "
              f"lidar_metric={lidar_meters:.5f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(),
                "method": "instance_joint_raw_radar_diffusion_v2",
                "supervision": "same_instance_lidar_camera_depth_log_and_meters",
                "metric_loss_weight": args.metric_loss_weight,
                "clean_loss_weight": args.clean_loss_weight,
                "model_variant": args.model,
                "train_frames": frames,
                "patch_size": args.patch_size,
                "group_size": args.group_size,
                "points_per_mask": args.points_per_mask,
                "pixel_radius": args.pixel_radius,
                "class_pixel_radii": class_pixel_radii,
                "epochs": args.epochs,
                "seed": args.seed}, args.output)
    print(f"saved {args.output}; supervised groups={len(examples)} points={total_points}")


if __name__ == "__main__":
    main()
