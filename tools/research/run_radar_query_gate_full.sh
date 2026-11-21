#!/usr/bin/env bash
# Full training entry; does not resume another experiment automatically.
set -euo pipefail
export TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_radar_query_gate.yaml
export TRAIN_PREFIX=radar_query_gate_full
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
