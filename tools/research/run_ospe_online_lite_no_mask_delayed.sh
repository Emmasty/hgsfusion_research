#!/usr/bin/env bash
# Run with nohup to keep the countdown alive after disconnecting.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH="$HOME/.conda/envs/hgsfusion/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0,1
export PYTHONUNBUFFERED=1

cfg=tools/cfgs/hgsfusion/hgsfusion_vod_ospe_online_lite_no_mask.yaml
delay=$((4 * 3600 + 15 * 60))
tag="ospe_online_lite_no_mask_2gpu_bs2_acc2_$(date +%Y%m%d-%H%M%S)_$$"
mkdir -p output/train_logs
log="output/train_logs/$tag.log"
echo "PID=$$ LOG=$log"
exec >>"$log" 2>&1

check_setup() {
    if [[ "$(git branch --show-current)" != research/OSPE_Online_Lite ]]; then
        echo "当前分支不是 research/OSPE_Online_Lite，已停止启动。" >&2
        exit 1
    fi
    python - "$cfg" <<'PY'
import sys
from pcdet.config import cfg, cfg_from_yaml_file
cfg_from_yaml_file(sys.argv[1], cfg)
fusion = cfg.MODEL.FusionVFE
diff = fusion.OnlineDiffusion
if not (cfg.DATA_CONFIG.USE_OFFLINE_MASKS is False and diff.USE_OFFLINE_MASKS is False
        and diff.RAY_PROPOSAL_FACTOR == 1 and diff.RAY_IMAGE_WEIGHT == 0
        and fusion.RadarOccupancy.PRED_OCCUPANCY_FP32 is True):
    sys.exit("No-Mask 或 FP32 配置不符合预期，已停止启动。")
PY
}

echo "[$(date -Is)] PID=$$ TAG=$tag GPU=$CUDA_VISIBLE_DEVICES"
command -v torchrun
check_setup
echo "预计启动时间 $(date -d "+$delay seconds" -Is)"
sleep "$delay"
check_setup
echo "[$(date -Is)] 开始训练"
exec torchrun --standalone --nproc_per_node=2 tools/train.py \
    --launcher pytorch --cfg_file "$cfg" --extra_tag "$tag" \
    --batch_size 2 --accumulation_steps 2 --workers 4 --epochs 25 \
    --sync_bn --use_amp --fix_random_seed \
    --eval_start_epoch 15 --eval_interval 1
