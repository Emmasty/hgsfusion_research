"""Pool disjoint frame reports by evaluated candidate count."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in args.report]
    frames = [item["frame"] for item in reports]
    if len(set(frames)) != len(frames):
        parser.error("reports must have distinct frames")
    if any(item["train_frame"] for item in reports):
        parser.error("summary requires holdout frames only")
    results = {"frames": frames, "candidate_points": sum(x["candidate_points"] for x in reports),
               "outside_mask_candidates": sum(x["outside_mask_candidates"] for x in reports),
               "matched_candidate_points": sum(x["matched_candidate_points"] for x in reports),
               "exported_diffusion_points": sum(x["exported_diffusion_points"] for x in reports),
               "camera_depth_mae_m": {}, "outside_mask_mae_m": {},
               "lidar_coverage": {}}
    for group, key in (("all_matched", "camera_depth_mae_m"),
                       ("outside_mask_matched", "outside_mask_mae_m")):
        for method in ("prior", "base", "diffusion"):
            n = sum(item[group][method]["count"] for item in reports)
            results[key][method] = sum(item[group][method]["count"] *
                                        item[group][method]["mae_m"]
                                        for item in reports) / n if n else None
    names = ("raw_radar", "enhanced_prior", "enhanced_base",
             "enhanced_diffusion_all", "enhanced_diffusion")
    results["lidar_coverage"]["radar_supported_lidar_targets"] = sum(
        x["lidar_target_coverage"]["radar_supported_lidar_targets"] for x in reports)
    for name in names:
        results["lidar_coverage"][name] = {
            field: sum(x["lidar_target_coverage"][name][field] for x in reports)
            for field in ("matched", "depth_consistent_2m")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
