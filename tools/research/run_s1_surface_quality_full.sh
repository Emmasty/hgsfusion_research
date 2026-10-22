#!/usr/bin/env bash
# Fresh four-GPU full training; surface targets exist only during training.
set -euo pipefail
export TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_quality.yaml
export TRAIN_PREFIX=s1_surface_quality_full
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
