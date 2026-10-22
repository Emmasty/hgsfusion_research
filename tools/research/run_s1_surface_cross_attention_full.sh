#!/usr/bin/env bash
# Fresh four-GPU run: radar/noisy-state Q, local multi-scale image K/V.
set -euo pipefail
export TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_cross_attention.yaml
export TRAIN_PREFIX=s1_surface_cross_attention_full
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
