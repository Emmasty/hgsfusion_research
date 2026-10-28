#!/usr/bin/env bash
# Random-init diffusion + LiDAR reference/Reader supervision; original image F2V/DSM/SE.
set -euo pipefail
export TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend.yaml
export TRAIN_PREFIX=diffusion_shared_reader_scratch_no_image_depth_ref_full
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
