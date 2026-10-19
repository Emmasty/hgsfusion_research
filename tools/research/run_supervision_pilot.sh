#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pilot_stage="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
pilot_python="${PILOT_PYTHON:-python}"
pilot_root="${PILOT_OUTPUT:-output/test/1018/gaussian_depth_pilot/experiments}"
pilot_manifest="$pilot_root/manifest.json"
pilot_entry="tools/research/supervision_pilot.py"

case "$pilot_stage" in
  prepare)
    "$pilot_python" "$pilot_entry" prepare --output "$pilot_root" "$@"
    ;;
  audit)
    "$pilot_python" tools/research/audit_gaussian_teacher.py \
      --frames_json output/test/1018/gaussian_depth_pilot/confirm48/results.json \
      --output_dir "$pilot_root/teacher_confirmation" "$@"
    ;;
  generator)
    "$pilot_python" "$pilot_entry" prepare --output "$pilot_root"
    for pilot_arm in S0 S1 S2; do
      CUDA_VISIBLE_DEVICES="${PILOT_GPUS:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
        "$pilot_python" "$pilot_entry" train --stage generator --arm "$pilot_arm" \
        --manifest "$pilot_manifest" --output "$pilot_root/generator_$pilot_arm" "$@"
    done
    "$pilot_python" tools/research/summarize_supervision_pilot.py --root "$pilot_root" --stage generator
    ;;
  joint)
    "$pilot_python" "$pilot_entry" prepare --output "$pilot_root"
    pilot_gpus="${PILOT_GPUS:-0,1,2,3,4}"
    IFS=',' read -r -a pilot_gpu_array <<< "$pilot_gpus"
    pilot_world="${#pilot_gpu_array[@]}"
    for pilot_arm in S0 S1 S2; do
      CUDA_VISIBLE_DEVICES="$pilot_gpus" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
        "$pilot_python" -m torch.distributed.run --standalone --nproc_per_node="$pilot_world" \
        "$pilot_entry" train --stage joint --arm "$pilot_arm" --effective_batch "$pilot_world" \
        --manifest "$pilot_manifest" --output "$pilot_root/joint_$pilot_arm" "$@"
    done
    "$pilot_python" tools/research/summarize_supervision_pilot.py --root "$pilot_root" --stage joint
    ;;
  *)
    echo "Usage: bash $0 {prepare|audit|generator|joint} [entry arguments]" >&2
    exit 2
    ;;
esac
