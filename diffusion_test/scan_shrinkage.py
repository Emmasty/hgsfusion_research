"""Scan RHGM-to-diffusion log-depth interpolation on a fixed paired CSV."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ZERO_TOL = 1e-4


def scan(rows):
    values = {name: np.asarray([float(row[name]) for row in rows], dtype=np.float64)
              for name in ("z_anchor", "z_rhgm", "z_lidar", "r0", "rhat")}
    if not len(rows):
        raise ValueError("No paired points")
    anchor, rhgm, lidar, r0, rhat = (values[name] for name in values)
    if not np.all(np.isfinite(np.column_stack(tuple(values.values())))):
        raise ValueError("Nonfinite depth or residual")
    if np.any(anchor <= 0) or np.any(rhgm <= 0) or np.any(lidar <= 0):
        raise ValueError("Depths must be positive")
    if not np.allclose(r0, np.log(rhgm / anchor), atol=1e-10, rtol=1e-10):
        raise AssertionError("CSV r0 is not log(z_rhgm/z_anchor)")
    predictions = {alpha: anchor * np.exp(r0 + alpha * (rhat - r0))
                   for alpha in ALPHAS}
    alpha0_gap = np.abs(predictions[0.0] - rhgm)
    if np.max(alpha0_gap) > 1e-9:
        raise AssertionError(f"alpha=0 fails RHGM depth reproduction: {np.max(alpha0_gap)} m")
    zero = np.abs(r0) <= ZERO_TOL
    groups = {"all": np.ones(len(rows), dtype=bool),
              "r0_near_zero": zero, "r0_nonzero": ~zero}
    report = {"points": len(rows), "zero_tolerance": ZERO_TOL,
              "alpha0_max_depth_gap_m": float(np.max(alpha0_gap)), "groups": {}}
    for name, mask in groups.items():
        if not np.any(mask):
            report["groups"][name] = {"count": 0, "scan": []}
            continue
        baseline_error = np.abs(rhgm[mask] - lidar[mask])
        results = []
        for alpha, depth in predictions.items():
            error = np.abs(depth[mask] - lidar[mask])
            results.append({"alpha": alpha,
                            "mae_m": float(np.mean(error)),
                            "median_ae_m": float(np.median(error)),
                            "rmse_m": float(np.sqrt(np.mean((depth[mask] - lidar[mask]) ** 2))),
                            "win_vs_rhgm_fraction": float(np.mean(error < baseline_error - 1e-9))})
        report["groups"][name] = {"count": int(np.count_nonzero(mask)),
                                  "best_alpha_by_mae": min(results, key=lambda x: x["mae_m"])["alpha"],
                                  "scan": results}
    return predictions, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    predictions, report = scan(rows)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with args.output_prefix.with_suffix(".csv").open("w", newline="") as handle:
        fields = list(rows[0]) + [f"z_alpha_{alpha:g}" for alpha in ALPHAS]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({**row, **{f"z_alpha_{alpha:g}": float(depth[i])
                                      for alpha, depth in predictions.items()}})
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
