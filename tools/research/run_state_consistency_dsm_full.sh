#!/usr/bin/env bash
# Recorded state_xyz baseline plus scheme E, with the same full training setup.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml
export TRAIN_PREFIX=state_consistency_dsm_full
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
