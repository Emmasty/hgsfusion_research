#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
TORCHRUN=/home/zhangyan/.conda/envs/hgsfusion/bin/torchrun
CFG_FILE=tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion.yaml
NUM_GPUS=${NUM_GPUS:-2}
export NUM_GPUS

"$PY" -c 'import torch; assert torch.cuda.device_count() >= int(__import__("os").environ.get("NUM_GPUS", "2")), "insufficient visible CUDA GPUs"'
"$PY" diffusion_online/prepare_masks.py check --cfg-file "$CFG_FILE"

export OMP_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/mpl-online-diffusion-vod

"$PY" diffusion_online/smoke_gpu.py --cfg-file "$CFG_FILE"

"$TORCHRUN" --standalone --nproc_per_node "$NUM_GPUS" tools/train.py \
  --launcher pytorch --cfg_file "$CFG_FILE" \
  --batch_size "$NUM_GPUS" --epochs 5 --workers 2 --use_amp \
  --ckpt_save_interval 1 --ckpt_save_time_interval 300 \
  --extra_tag "online_diffusion_swinL_512x5_ddp${NUM_GPUS}" --wo_gpu_stat
