#!/usr/bin/env bash
# Independent OSPE point encoders with the same RHGM-off/RSC/four-step diffusion.
set -euo pipefail
ospe_mode="${TRAIN_OSPE_MODE:-direct}"
ospe_sweeps="${TRAIN_OSPE_SWEEPS:-current}"
export TRAIN_ACCUM_STEPS="${TRAIN_ACCUM_STEPS:-2}"
case "$ospe_mode" in
    direct) ospe_config=tools/cfgs/hgsfusion/hgsfusion_vod_ospe.yaml ;;
    learned) ospe_config=tools/cfgs/hgsfusion/hgsfusion_vod_ospe_learned.yaml ;;
    *) echo 'TRAIN_OSPE_MODE must be direct or learned.' >&2; exit 2 ;;
esac
case "$ospe_sweeps" in
    current|all) ;;
    *) echo 'TRAIN_OSPE_SWEEPS must be current or all (all available sweeps, up to five).' >&2; exit 2 ;;
esac
export TRAIN_CFG="${TRAIN_CFG:-$ospe_config}"
export TRAIN_OSPE_SWEEPS="$ospe_sweeps"
export TRAIN_PREFIX="ospe_split_fg_${ospe_mode}_${ospe_sweeps}_acc${TRAIN_ACCUM_STEPS}_full"
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_s1_quality_full.sh"
