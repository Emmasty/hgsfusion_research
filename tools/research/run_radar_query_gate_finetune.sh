#!/usr/bin/env bash
# Set TRAIN_CFG to the RHGM-off base for the matched reader_head control.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
train_python="${TRAIN_PYTHON:-/home/zhangyan/.conda/envs/hgsfusion/bin/python}"
train_gpus="${TRAIN_GPUS:-1,2,3,4}"
train_cfg="${TRAIN_CFG:-tools/cfgs/hgsfusion/hgsfusion_vod_radar_query_gate.yaml}"
train_stage="${TRAIN_STAGE:-adapter}"
train_epochs="${TRAIN_EPOCHS:-3}"
train_tag="${TRAIN_TAG:-radar_query_${train_stage}_$(date +%Y%m%d-%H%M%S)}"
: "${TRAIN_PRETRAINED_MODEL:?Set TRAIN_PRETRAINED_MODEL to an existing RHGM-off checkpoint}"
IFS=',' read -r -a train_gpu_array <<< "$train_gpus"
train_command=("$train_python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${#train_gpu_array[@]}"
    tools/train.py --launcher pytorch --cfg_file "$train_cfg" --extra_tag "$train_tag"
    --pretrained_model "$TRAIN_PRETRAINED_MODEL" --finetune_mode "$train_stage" --keep_rsc_gate_state
    --batch_size "${TRAIN_BATCH_SIZE:-${#train_gpu_array[@]}}" --epochs "$train_epochs"
    --workers "${TRAIN_WORKERS:-4}" --sync_bn --fix_random_seed --use_amp --wo_gpu_stat
    --eval_start_epoch 1 --eval_interval 1 --ckpt_save_interval 1
    --set OPTIMIZATION.LR "${TRAIN_LR:-0.0001}")
if [[ "${TRAIN_DRY_RUN:-0}" == 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q OMP_NUM_THREADS=2 ' "$train_gpus"
    printf '%q ' "${train_command[@]}"
    printf '\n'
    exit 0
fi
if [[ ! -f "$TRAIN_PRETRAINED_MODEL" || "$train_tag" == *'/'* || "$train_tag" == '.' || "$train_tag" == '..' ]]; then
    echo 'Checkpoint must exist and TRAIN_TAG must be a single directory name.' >&2
    exit 2
fi
train_output="output/cfgs/hgsfusion/$(basename "$train_cfg" .yaml)/$train_tag"
"$train_python" - "$train_cfg" "$train_output" "$TRAIN_PRETRAINED_MODEL" "$train_stage" "$train_epochs" "${TRAIN_LR:-0.0001}" "$train_gpus" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
cfg = cfg_from_yaml_file(sys.argv[1], EasyDict())
online = cfg.MODEL.FusionVFE.OnlineDiffusion
assert not cfg.DATA_CONFIG.ONLINE_FOREGROUND_FROM_RHGM
visual = cfg.MODEL.FusionVFE.RadarBackbone.READER.get('RADAR_QUERY_VISUAL_RESIDUAL', {})
assert sys.argv[4] in ('adapter', 'reader_head')
assert sys.argv[4] != 'adapter' or visual.get('ENABLED', False)
assert int(sys.argv[5]) > 0 and float(sys.argv[6]) > 0
output = Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=False)
paths = [Path(sys.argv[1]), Path('tools/train.py'), Path('tools/train_utils/train_utils.py'),
         Path('tools/train_utils/radar_query_finetune.py'),
         Path('tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml'),
         Path('pcdet/models/detectors/caddn.py'),
         Path('pcdet/models/backbones_3d/vfe/fusion_vfe.py'),
         Path('pcdet/models/backbones_3d/vfe/online_radar_diffusion.py'),
         Path('pcdet/models/backbones_3d/vfe/radar_occupancy_2d_v2.py'),
         Path('pcdet/models/backbones_3d/vfe/radar_supported_consensus_gate.py'),
         Path('pcdet/models/backbones_3d/vfe/consistency_dsm.py'),
         Path('pcdet/models/backbones_3d/vfe/pillarnet.py'),
         Path('pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py'),
         Path('pcdet/models/backbones_3d/vfe/pillarnet_modules/radar_query_visual_residual.py'),
         Path('tools/research/run_radar_query_gate_finetune.sh')]
for path in paths:
    target = output / 'source_snapshot' / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(path.read_bytes())
manifest = dict(config=sys.argv[1], checkpoint=sys.argv[3], finetune_mode=sys.argv[4],
                epochs=int(sys.argv[5]), lr=float(sys.argv[6]), gpus=sys.argv[7],
                keep_rsc_gate_state=True, radar_query_visual_residual=dict(visual),
                diffusion_sampling_steps=dict(train=online.get('STEPS', online.get('STEPS_TRAIN', 4)),
                                              eval=online.get('STEPS', online.get('STEPS_EVAL', 8))),
                commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
(output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
PY
export CUDA_VISIBLE_DEVICES="$train_gpus"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "${train_command[@]}"
