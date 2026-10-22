#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pilot_python="${PILOT_PYTHON:-/home/zhangyan/.conda/envs/hgsfusion/bin/python}"
CUDA_VISIBLE_DEVICES="${PILOT_GPUS:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}" \
  "$pilot_python" tools/research/tangent_surface_pilot.py "${1:-all}" "${@:2}"
if [[ "${1:-all}" == "all" || "${1:-all}" == "evaluate" ]]; then
  pilot_output="output/test/1021/tangent_surface_pilot"
  pilot_args=("${@:2}")
  for ((pilot_i=0; pilot_i<${#pilot_args[@]}; pilot_i++)); do
    if [[ "${pilot_args[$pilot_i]}" == "--output" ]]; then
      pilot_output="${pilot_args[$((pilot_i+1))]}"
    fi
  done
  "$pilot_python" tools/research/summarize_tangent_pilot.py --root "$pilot_output"
fi
