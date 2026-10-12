"""Audit each mask with projected radar/LiDAR support and camera-depth spread.

This is a diagnostic report, not an automatic accept/reject decision. LiDAR
features must only be used to prepare training labels or inspect an evaluation;
they are unavailable to a radar-camera inference pipeline.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import LIDAR_ROOT, RADAR_ROOT, read_calib
from depth_data import calibration, project
from segment_one import CLASS_NAMES


def project_sensor(path, columns, transform, p2, height, width):
    data = np.fromfile(path, dtype=np.float32)
    if data.size % columns:
        raise ValueError(f"{path}: expected {columns} float32 columns")
    xyz = data.reshape(-1, columns)[:, :3]
    uv, depth, valid = project(xyz, transform, p2)
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] < width)
    valid &= (uv[:, 1] >= 0) & (uv[:, 1] < height)
    px = np.rint(uv[valid]).astype(np.int64)
    px[:, 0] = np.clip(px[:, 0], 0, width - 1)
    px[:, 1] = np.clip(px[:, 1], 0, height - 1)
    return px, depth[valid]


def depth_stats(depth):
    if not len(depth):
        return {"p10_m": None, "p50_m": None, "p90_m": None,
                "p90_over_p10": None}
    p10, p50, p90 = (float(x) for x in np.percentile(depth, [10, 50, 90]))
    return {"p10_m": p10, "p50_m": p50, "p90_m": p90,
            "p90_over_p10": p90 / p10 if p10 > 0 else None}


def collect(frame, mask_file, radar_root, lidar_root, omit_lidar):
    data = np.load(mask_file)
    masks = np.asarray(data["masks"], dtype=bool)
    classes = np.asarray(data["classes"], dtype=np.int64)
    scores = np.asarray(data["scores"], dtype=np.float64)
    if masks.ndim != 3 or not (len(masks) == len(classes) == len(scores)):
        raise ValueError(f"{mask_file}: misaligned masks/classes/scores")
    height, width = masks.shape[1:]
    owner = np.full((height, width), -1, dtype=np.int32)
    for index in np.argsort(scores, kind="stable"):
        if 0 <= classes[index] < len(CLASS_NAMES):
            owner[masks[index]] = index
    r2c, p2 = calibration(radar_root / "training/calib" / f"{frame}.txt")
    radar_px, radar_depth = project_sensor(
        radar_root / "training/velodyne" / f"{frame}.bin", 7,
        r2c, p2, height, width)
    if omit_lidar:
        lidar_px, lidar_depth = None, None
    else:
        l2c = read_calib(lidar_root / "training/calib" / f"{frame}.txt")
        lidar_px, lidar_depth = project_sensor(
            lidar_root / "training/velodyne" / f"{frame}.bin", 4,
            l2c, p2, height, width)
    rows = []
    for index, mask in enumerate(masks):
        area = int(mask.sum())
        if area == 0:
            continue
        ys, xs = np.nonzero(mask)
        area_fraction = area / (height * width)
        radar_hit = mask[radar_px[:, 1], radar_px[:, 0]]
        radar_owned = owner[radar_px[:, 1], radar_px[:, 0]] == index
        row = {"frame": frame, "mask_index": index,
               "class_id": int(classes[index]),
               "class_name": (CLASS_NAMES[classes[index]] if 0 <= classes[index] < len(CLASS_NAMES)
                              else "invalid"),
               "score": float(scores[index]), "mask_pixels": area,
               "area_fraction": area_fraction,
               "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
               "radar_hits": int(radar_hit.sum()),
               "radar_owned": int(radar_owned.sum()),
               "radar_density_per_10k_px": 10000 * radar_hit.sum() / area,
               "radar_enrichment_vs_frame": (radar_hit.sum() /
                                              max(area_fraction * len(radar_px), 1e-12)),
               "radar_visible_frame": len(radar_px)}
        row.update({"radar_" + key: value for key, value in
                    depth_stats(radar_depth[radar_hit]).items()})
        if lidar_px is not None:
            lidar_hit = mask[lidar_px[:, 1], lidar_px[:, 0]]
            lidar_owned = owner[lidar_px[:, 1], lidar_px[:, 0]] == index
            row.update({"lidar_hits": int(lidar_hit.sum()),
                        "lidar_owned": int(lidar_owned.sum()),
                        "lidar_density_per_10k_px": 10000 * lidar_hit.sum() / area,
                        "lidar_enrichment_vs_frame": (lidar_hit.sum() /
                                                      max(area_fraction * len(lidar_px), 1e-12)),
                        "lidar_visible_frame": len(lidar_px)})
            row.update({"lidar_" + key: value for key, value in
                        depth_stats(lidar_depth[lidar_hit]).items()})
            radar_median, lidar_median = row["radar_p50_m"], row["lidar_p50_m"]
            row["radar_lidar_median_log_gap"] = (
                abs(float(np.log(radar_median / lidar_median)))
                if radar_median and lidar_median else None)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True,
                        metavar=("FRAME", "MASK_NPZ"))
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--omit-lidar", action="store_true",
                        help="Use only radar features available at inference")
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for frame, path in args.pair:
        rows.extend(collect(frame, Path(path), args.radar_root, args.lidar_root,
                            args.omit_lidar))
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    report = {"frames": [pair[0] for pair in args.pair],
              "mask_count": len(rows),
              "lidar_used_for_diagnostic_only": not args.omit_lidar,
              "rows": rows}
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    fields = list(rows[0]) if rows else []
    with args.output_prefix.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value
                             for key, value in row.items()})
    print(f"saved {len(rows)} masks to {args.output_prefix}.csv/.json")


if __name__ == "__main__":
    main()
