#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=${PY:-/home/zhangyan/.conda/envs/hgsfusion/bin/python}
NUM_GPUS=${NUM_GPUS:-5}
if ! [[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_GPUS must be a positive integer" >&2
    exit 2
fi

mkdir -p diffusion_online/logs
pids=()
for ((gpu=0; gpu<NUM_GPUS; gpu++)); do
    log="diffusion_online/logs/swinl_train_gpu${gpu}.log"
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 "$PY" \
        diffusion_online/prepare_masks.py generate --scope train \
        --num-shards "$NUM_GPUS" --shard-index "$gpu" > "$log" 2>&1 &
    pid=$!
    pids+=("$pid")
    echo "GPU $gpu PID $pid: $log"
done

failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        failed=1
    fi
done
if ((failed)); then
    echo "At least one shard failed; inspect diffusion_online/logs/swinl_train_gpu*.log" >&2
    exit 1
fi
"$PY" diffusion_online/prepare_masks.py check --scope train
