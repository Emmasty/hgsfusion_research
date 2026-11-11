#!/usr/bin/env bash
# Same local XYZ teacher/backend; low-noise camera K/V follow predicted clean XYZ.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_state_point_set_diffusion.yaml
export TRAIN_PREFIX=state_xyz_full
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
