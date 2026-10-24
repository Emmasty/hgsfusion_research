#!/usr/bin/env bash
# Current diffusion frontend; original HGSFusion Reader, occupancy DSM, and SE.
set -euo pipefail
export TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_diffusion_hgsfusion_backend.yaml
export TRAIN_PREFIX=diffusion_hgsfusion_backend_full
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
