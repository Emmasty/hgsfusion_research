#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
CFG_FILE=tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion.yaml

"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable: check NVIDIA driver before training"'
test -f diffusion_debug01/checkpoints/depth_1d_proxy_4ep.pt

export OMP_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/mpl-online-diffusion-vod

"$PY" diffusion_online/prepare_masks.py check --cfg-file "$CFG_FILE"
"$PY" diffusion_online/smoke_gpu.py --cfg-file "$CFG_FILE"

"$PY" tools/train.py \
  --cfg_file "$CFG_FILE" \
  --batch_size 1 --epochs 5 --workers 2 --use_amp \
  --ckpt_save_interval 1 --ckpt_save_time_interval 300 \
  --extra_tag online_diffusion_swinL_512x5 --wo_gpu_stat
