"""Compare RHGM's source radar index with diffusion's nearest-class anchor."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common import LIDAR_ROOT, RADAR_ROOT, RHGM_DIR
from depth_data import make_candidates, project


def row_key(values):
    return np.asarray(values, dtype=np.float32).tobytes()


def lookup_indices(values):
    result = defaultdict(list)
    for index, value in enumerate(values):
        result[row_key(value)].append(index)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-csv", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=RHGM_DIR)
    parser.add_argument("--radar-root", type=Path, default=RADAR_ROOT)
    parser.add_argument("--lidar-root", type=Path, default=LIDAR_ROOT)
    args = parser.parse_args()
    by_frame = defaultdict(list)
    with args.paired_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            by_frame[row["frame"]].append(row)
    output = []
    for number, (frame, rows) in enumerate(by_frame.items(), 1):
        record, _, _, _, candidates, r2c, p2, selected, anchors = make_candidates(
            frame, args.source, args.radar_root, args.lidar_root, return_indices=True)
        virtual, real = record["virtual_points"], record["real_points"]
        raw = np.fromfile(args.radar_root / "training/velodyne" / f"{frame}.bin",
                          dtype=np.float32).reshape(-1, 7)
        _, raw_depth, _ = project(raw[:, :3], r2c, p2)
        attr_lookup = lookup_indices(raw[:, 3:7])
        real_lookup = lookup_indices(raw[:, :7])
        direct_source = record.get("source_radar_index")
        direct_foreground = record.get("foreground_raw_radar_index")
        if direct_source is not None and len(direct_source) != len(virtual):
            raise ValueError(f"{frame}: source index count differs from virtual points")
        if direct_foreground is not None and len(direct_foreground) != len(real):
            raise ValueError(f"{frame}: foreground index count differs from real points")
        for row in rows:
            candidate_idx = int(row["candidate_index"])
            if candidate_idx >= len(candidates):
                raise ValueError(f"{frame}: candidate index out of range")
            virtual_idx, real_idx = int(selected[candidate_idx]), int(anchors[candidate_idx])
            if direct_source is not None:
                possible_source = [int(direct_source[virtual_idx])]
                source_method = "saved_index"
            else:
                possible_source = attr_lookup[row_key(virtual[virtual_idx, 3:7])]
                source_method = "attributes"
            source_status = ("unique" if len(possible_source) == 1 else
                             "missing" if not possible_source else "ambiguous")
            if len(possible_source) > 1:
                depth_matched = [idx for idx in possible_source
                                 if abs(raw_depth[idx] - float(row["z_rhgm"])) <= 1e-3]
                if len(depth_matched) == 1:
                    possible_source = depth_matched
                    source_status = "unique_after_depth"
            if direct_foreground is not None:
                possible_anchor = [int(direct_foreground[real_idx])]
                anchor_method = "saved_index"
            else:
                possible_anchor = real_lookup[row_key(real[real_idx, :7])]
                anchor_method = "full_radar_point"
            anchor_status = ("unique" if len(possible_anchor) == 1 else
                             "missing" if not possible_anchor else "ambiguous")
            source_idx = possible_source[0] if len(possible_source) == 1 else None
            anchor_idx = possible_anchor[0] if len(possible_anchor) == 1 else None
            source_gap = (abs(raw_depth[source_idx] - float(row["z_rhgm"]))
                          if source_idx is not None else None)
            confirmed = (source_idx is not None and anchor_idx is not None
                         and source_gap <= 1e-3)
            output.append({"frame": frame, "candidate_index": candidate_idx,
                           "virtual_index": virtual_idx, "real_anchor_index": real_idx,
                           "r0_group": "near_zero" if abs(float(row["r0"])) <= 1e-4 else "nonzero",
                           "source_method": source_method, "source_status": source_status,
                           "source_radar_index": source_idx,
                           "source_depth_gap_m": source_gap,
                           "anchor_method": anchor_method, "anchor_status": anchor_status,
                           "anchor_radar_index": anchor_idx,
                           "confirmed_source_and_anchor": int(confirmed),
                           "indices_equal": int(source_idx == anchor_idx) if confirmed else ""})
        if number % 50 == 0 or number == len(by_frame):
            print(f"traced {number}/{len(by_frame)} frames", flush=True)
    confirmed_rows = [row for row in output if row["confirmed_source_and_anchor"]]
    counts = Counter(row["source_status"] for row in output)
    by_r0 = {}
    for group in ("near_zero", "nonzero"):
        selected_rows = [row for row in output if row["r0_group"] == group]
        confirmed_group = [row for row in selected_rows if row["confirmed_source_and_anchor"]]
        by_r0[group] = {"points": len(selected_rows),
                        "confirmed": len(confirmed_group),
                        "same_source_and_anchor": sum(row["indices_equal"] for row in confirmed_group),
                        "different_source_and_anchor": sum(1 - row["indices_equal"] for row in confirmed_group)}
    report = {"frames": len(by_frame), "paired_points": len(output),
              "by_r0_group": by_r0,
              "source_status": dict(counts),
              "anchor_status": dict(Counter(row["anchor_status"] for row in output)),
              "confirmed_source_and_anchor": len(confirmed_rows),
              "same_source_and_anchor": sum(row["indices_equal"] for row in confirmed_rows),
              "different_source_and_anchor": sum(1 - row["indices_equal"] for row in confirmed_rows),
              "confirmed_fraction": len(confirmed_rows) / len(output) if output else 0,
              "same_fraction_among_confirmed":
                  sum(row["indices_equal"] for row in confirmed_rows) / len(confirmed_rows)
                  if confirmed_rows else None,
              "source_depth_gap_max_m": max((row["source_depth_gap_m"] for row in output
                                              if row["source_depth_gap_m"] is not None),
                                             default=None)}
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with args.output_prefix.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
