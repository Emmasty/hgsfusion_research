#!/usr/bin/env bash
# Shared MLP + LayerNorm + foreground semantics + weighted max; original DSM/SE.
set -euo pipefail
export TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend.yaml
export TRAIN_PREFIX=diffusion_shared_reader_full
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
