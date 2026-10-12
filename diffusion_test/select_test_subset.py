"""Copy a reproducible small VoD train subset for independent diffusion checks."""

import argparse
import json
import random
import shutil
from pathlib import Path

from common import LIDAR_ROOT, RADAR_ROOT, frame_ids


RADAR_FILES = (("image_2", ".jpg"), ("calib", ".txt"),
               ("velodyne", ".bin"), ("label_2", ".txt"),
               ("pose", ".json"),
               ("mask_maskformer_with_label_k_1_gauss_k_4_uniform", ".pkl.npy"))
LIDAR_FILES = (("image_2", ".jpg"), ("calib", ".txt"),
               ("velodyne", ".bin"), ("label_2", ".txt"),
               ("pose", ".json"))


def source_files(frame, radar_root, lidar_root):
    return [(radar_root / "training" / folder / (frame + suffix),
             Path("radar_5frames/training") / folder / (frame + suffix))
            for folder, suffix in RADAR_FILES] + [
                (lidar_root / "training" / folder / (frame + suffix),
                 Path("lidar/training") / folder / (frame + suffix))
                for folder, suffix in LIDAR_FILES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("test_data_dif"))
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--train-count", type=int, default=8)
    parser.add_argument("--holdout-count", type=int, default=4)
    parser.add_argument("--min-frame-gap", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.train_count < 1 or args.holdout_count < 1 or args.min_frame_gap < 0:
        parser.error("train/holdout counts must be positive; frame gap nonnegative")
    output = args.output_root
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        parser.error(f"{manifest_path} exists; use a new output directory to keep this split stable")
    ids = frame_ids("train", args.radar_root)
    candidates = list(ids)
    random.Random(args.seed).shuffle(candidates)
    chosen = []
    total = args.train_count + args.holdout_count
    for frame in candidates:
        if not frame.isdecimal():
            continue
        if any(abs(int(frame) - int(previous)) < args.min_frame_gap
               for previous in chosen):
            continue
        files = source_files(frame, args.radar_root, args.lidar_root)
        if all(source.is_file() for source, _ in files):
            chosen.append(frame)
        if len(chosen) == total:
            break
    if len(chosen) != total:
        raise RuntimeError(f"found only {len(chosen)} complete separated frames, need {total}")
    # Both partitions are drawn from the official train split. The holdout is
    # local to this experiment and must not be called the official VoD val set.
    training = sorted(chosen[:args.train_count])
    holdout = sorted(chosen[args.train_count:])
    copied_bytes = 0
    for frame in training + holdout:
        for source, relative in source_files(frame, args.radar_root, args.lidar_root):
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if target.stat().st_size != source.stat().st_size:
                raise IOError(f"copy size differs: {source} -> {target}")
            copied_bytes += target.stat().st_size
    for sensor in ("radar_5frames", "lidar"):
        image_sets = output / sensor / "ImageSets"
        image_sets.mkdir(parents=True, exist_ok=True)
        (image_sets / "train.txt").write_text("\n".join(training) + "\n")
        (image_sets / "val.txt").write_text("\n".join(holdout) + "\n")
        (image_sets / "train_val.txt").write_text("\n".join(sorted(chosen)) + "\n")
    for name in ("masks", "checkpoints", "exports", "plots"):
        (output / name).mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": args.seed,
        "source_split": "VoD official train",
        "holdout_is_official_val": False,
        "min_numeric_frame_gap": args.min_frame_gap,
        "train_frames": training,
        "holdout_frames": holdout,
        "radar_root": str(args.radar_root.resolve()),
        "lidar_root": str(args.lidar_root.resolve()),
        "rhgm_baseline_root": str((args.radar_root / "training" /
                                   "mask_maskformer_with_label_k_1_gauss_k_4_uniform").resolve()),
        "copied_bytes": copied_bytes,
        "copied_files_per_frame": len(RADAR_FILES) + len(LIDAR_FILES),
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"saved {manifest_path}: train={training} holdout={holdout} "
          f"files={total * manifest['copied_files_per_frame']} "
          f"MiB={copied_bytes / 2**20:.1f}")


if __name__ == "__main__":
    main()
