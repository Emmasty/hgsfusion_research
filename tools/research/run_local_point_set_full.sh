#!/usr/bin/env bash
# Joint local XYZ diffusion; preserve the existing shared Reader/F2V/DSM/SE/head.
set -euo pipefail
# Leave large F2V checkpoint workspaces intact on the 11 GiB training cards.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_local_point_set_diffusion.yaml
export TRAIN_PREFIX=local_point_set_xyz_scratch_full
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
