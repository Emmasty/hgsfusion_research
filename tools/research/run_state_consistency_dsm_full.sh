#!/usr/bin/env bash
# RHGM-off local XYZ diffusion with RSC Gate and shared 4-step DDIM sampling.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml
export TRAIN_PREFIX=radar_supported_consensus_full
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
