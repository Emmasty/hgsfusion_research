#!/usr/bin/env bash
# Two-GPU, full-data training. Run from any directory; never auto-resume an old run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
train_python="${TRAIN_PYTHON:-/home/zhangyan/.conda/envs/hgsfusion/bin/python}"
train_gpus="${TRAIN_GPUS:-0,1}"
train_tag="${TRAIN_TAG:-${TRAIN_PREFIX:-s1_beta05_quality_full}_$(date +%Y%m%d-%H%M%S)}"
train_cfg="${TRAIN_CFG:-tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_quality.yaml}"
train_config_name="$(basename "$train_cfg" .yaml)"
train_output="output/cfgs/hgsfusion/$train_config_name/$train_tag"
train_resume_ckpt="${TRAIN_RESUME_CKPT:-}"
train_accum_steps="${TRAIN_ACCUM_STEPS:-1}"
if [[ ! "$train_accum_steps" =~ ^[1-9][0-9]*$ ]]; then
    echo 'TRAIN_ACCUM_STEPS must be a positive integer (1 disables accumulation).' >&2
    exit 2
fi
IFS=',' read -r -a train_gpu_array <<< "$train_gpus"
if [[ "${#train_gpu_array[@]}" -ne 2 ]]; then
    echo 'TRAIN_GPUS must contain exactly two GPUs (default: 0,1).' >&2
    exit 2
fi
if [[ "$train_tag" == *'/'* || "$train_tag" == '.' || "$train_tag" == '..' ]]; then
    echo 'TRAIN_TAG must be a single directory name.' >&2
    exit 2
fi
# Validate immediately after epochs 15,16,...,25, before training the next epoch.
train_command=("$train_python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2
    tools/train.py --launcher pytorch --cfg_file "$train_cfg" --extra_tag "$train_tag"
    --batch_size 2 --epochs 25 --workers "${TRAIN_WORKERS:-4}" --sync_bn --fix_random_seed
    --accumulation_steps "$train_accum_steps"
    --use_amp --wo_gpu_stat --ckpt_save_interval 1 --max_ckpt_save_num 30
    --ckpt_save_time_interval 600 --eval_start_epoch 15 --eval_interval 1)
if [[ -n "$train_resume_ckpt" ]]; then
    if [[ ! -f "$train_resume_ckpt" ]]; then
        echo "TRAIN_RESUME_CKPT does not exist: $train_resume_ckpt" >&2
        exit 2
    fi
    train_command+=(--ckpt "$train_resume_ckpt")
fi
# Keep --set last: train.py consumes all remaining arguments as config pairs.
train_ospe_sweeps="${TRAIN_OSPE_SWEEPS:-}"
if [[ -n "$train_ospe_sweeps" ]]; then
    case "$train_ospe_sweeps" in
        current|all) ;;
        *) echo 'TRAIN_OSPE_SWEEPS must be current or all.' >&2; exit 2 ;;
    esac
    train_command+=(--set MODEL.FusionVFE.RadarBackbone.READER.OSPE.SWEEP_MODE "$train_ospe_sweeps")
fi
if [[ "${TRAIN_DRY_RUN:-0}" == 1 ]]; then
    if [[ -n "${PYTORCH_CUDA_ALLOC_CONF:-}" ]]; then
        printf 'PYTORCH_CUDA_ALLOC_CONF=%q ' "$PYTORCH_CUDA_ALLOC_CONF"
    fi
    printf 'CUDA_VISIBLE_DEVICES=%q OMP_NUM_THREADS=2 ' "$train_gpus"
    printf '%q ' "${train_command[@]}"
    printf '\nOutput: %s\n' "$train_output"
    exit 0
fi
if [[ -n "$train_resume_ckpt" ]]; then
    if [[ ! -d "$train_output" ]]; then
        echo "Resume output directory does not exist: $train_output" >&2
        exit 2
    fi
    echo "Resuming existing run: $train_output" >&2
    export CUDA_VISIBLE_DEVICES="$train_gpus"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
    exec "${train_command[@]}"
fi
if [[ -e "$train_output" ]]; then
    echo "Output already exists: $train_output. Set a new TRAIN_TAG for a fresh run." >&2
    exit 2
fi
# Validate full-data configuration and preserve the exact sources used by this run.
"$train_python" - "$train_cfg" "$train_output" "$train_gpus" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import yaml
from pcdet.config import cfg, cfg_from_yaml_file
cfg_from_yaml_file(sys.argv[1], cfg)
accumulation_steps = int(os.environ.get('TRAIN_ACCUM_STEPS', '1'))
assert accumulation_steps >= 1
config_overrides = {}
ospe_sweeps = os.environ.get('TRAIN_OSPE_SWEEPS')
if ospe_sweeps:
    ospe_cfg = cfg.MODEL.FusionVFE.RadarBackbone.READER.get('OSPE', {})
    assert ospe_cfg.get('ENABLED', False), 'OSPE sweep override requires an enabled OSPE config'
    assert ospe_sweeps in ('current', 'all')
    ospe_cfg.SWEEP_MODE = ospe_sweeps
    config_overrides['MODEL.FusionVFE.RadarBackbone.READER.OSPE.SWEEP_MODE'] = ospe_sweeps
assert cfg.DATA_CONFIG.PILOT_TRAIN_FRAMES == cfg.DATA_CONFIG.PILOT_VAL_FRAMES == 0
point_set = cfg.MODEL.FusionVFE.OnlineDiffusion.X0_TARGET == 'lidar_local_xyz_set'
assert cfg.MODEL.FusionVFE.OnlineDiffusion.WEAK_TEACHER == ('none' if point_set else 'reachable6')
if point_set:
    assert cfg.DATA_CONFIG.LIDAR_POINT_SET_SUPERVISION
    assert not cfg.MODEL.FusionVFE.ImageVFE.USE_DEPTH
assert cfg.MODEL.FusionVFE.OnlineDiffusion.DEPTH_LOSS_BETA == .5
backend_contract = None
visual = cfg.MODEL.FusionVFE.RadarBackbone.READER.get('RADAR_QUERY_VISUAL_RESIDUAL', {})
ospe = cfg.MODEL.FusionVFE.RadarBackbone.READER.get('OSPE', {})
if cfg.DATA_CONFIG.get('ONLINE_FOREGROUND_FROM_RHGM', False):
    sys.path.insert(0, str(Path('tools/research').resolve()))
    from check_diffusion_hgsfusion_backend import assert_backend_matches, check_foreground_files
    backend_contract = assert_backend_matches(cfg)
    backend_contract['foreground_cache_counts'] = check_foreground_files(cfg)
else:
    assert cfg.MODEL.FusionVFE.RadarBackbone.READER.GEOMETRY_QUALITY.ENABLED
    if visual.get('ENABLED', False) or ospe.get('ENABLED', False):
        sys.path.insert(0, str(Path('tools/research').resolve()))
        from check_diffusion_hgsfusion_backend import assert_backend_matches
        backend_contract = assert_backend_matches(cfg)
surface = cfg.MODEL.FusionVFE.OnlineDiffusion.get('SURFACE_SUPERVISION', {})
attention = cfg.MODEL.FusionVFE.OnlineDiffusion.get('IMAGE_CROSS_ATTENTION', {})
if attention.get('ENABLED', False):
    image = cfg.MODEL.FusionVFE.ImageVFE
    if image.USE_DEPTH:
        assert image.FFN.DEPTH_TARGET_SOURCE == 'diffusion_depth_map'
        assert image.FFN.LOSS.ARGS.sparse_valid_only
        assert image.FFN.DEFER_FRUSTUM and image.F2V.FACTORIZED_DEPTH and image.F2V.IMAGE_FLIP_AWARE
    channels = cfg.MODEL.FusionVFE.ImageVFE.FFN.CHANNEL_REDUCE.out_channels
    levels = cfg.MODEL.FusionVFE.ImageVFE.F2V.FEATURE_NUM
    assert attention.IMAGE_CHANNELS == [channels] * levels
if surface.get('ENABLED', False):
    assert cfg.DATA_CONFIG.get('LIDAR_SURFACE_SUPERVISION', False)
    assert surface.WEIGHT > 0 and surface.MIN_SUPPORT >= 3
online = cfg.MODEL.FusionVFE.OnlineDiffusion
reference = online.get('REFERENCE_DEPTH_SUPERVISION', {})
if reference.get('ENABLED', False):
    assert online.TRAIN_CONDITION_ENCODER and online.X0_TARGET == 'lidar_depth_residual'
    assert reference.WEIGHT > 0 and reference.BETA > 0
diffusion_initialization = online.get('INITIALIZATION', 'checkpoint')
image_initial = Path(cfg.MODEL.FusionVFE.ImageVFE.FFN.DDN.ARGS.pretrained_path)
initial_paths = [image_initial]
if diffusion_initialization == 'random':
    assert not online.get('CHECKPOINT'), 'Random diffusion must not load a pilot checkpoint'
    assert online.TRAIN_CONDITION_ENCODER and online.X0_TARGET in ('lidar_depth_residual', 'lidar_local_xyz_set')
    assert 'CANDIDATE_CONFIG' in online
else:
    assert diffusion_initialization == 'checkpoint'
    initial_paths.append(Path(online.CHECKPOINT))
assert all(path.is_file() for path in initial_paths), 'Missing initialization checkpoint'
assert Path(cfg.DATA_CONFIG.ONLINE_MASK_DIR).is_dir(), 'Missing image masks'
assert Path(cfg.DATA_CONFIG.DATA_LIDAR_PATH).is_dir(), 'Missing training LiDAR'
counts = {}
for split in ('train', 'test'):
    count = 0
    for filename in cfg.DATA_CONFIG.INFO_PATH[split]:
        with (Path(cfg.DATA_CONFIG.DATA_PATH) / filename).open('rb') as stream:
            count += len(pickle.load(stream))
    counts[split] = count
assert counts['train'] > 1024 and counts['test'] > 256, counts
output = Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=False)
files = [Path(sys.argv[1]), Path('tools/research/run_s1_quality_full.sh'),
    Path('pcdet/models/backbones_3d/vfe/online_radar_diffusion.py'),
    Path('pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py'),
    Path('pcdet/models/backbones_3d/vfe/pillarnet.py'),
    Path('pcdet/models/backbones_3d/vfe/fusion_vfe.py'),
    Path('pcdet/models/detectors/caddn.py'), Path('pcdet/models/detectors/detector3d_template.py'),
    Path('pcdet/models/fusion/fusion_after_bev_anchor_groups.py'),
    Path('diffusion_online/geometry.py'), Path('diffusion_online/lidar_teacher.py'),
    Path('diffusion_online/image_cross_attention.py'),
    Path('diffusion_online/point_set_diffusion.py'), Path('diffusion_online/point_set_teacher.py'),
    Path('diffusion_debug01/oned_model.py'), Path('diffusion_test/radar_prior_model.py'),
    Path('diffusion_online/surface_teacher.py'), Path('pcdet/datasets/kitti/vod_dataset.py'),
    Path('pcdet/datasets/dataset.py'),
    Path('tools/train.py'), Path('tools/train_utils/train_utils.py'),
    Path('tools/train_utils/epoch_eval.py'), Path('tools/eval_utils/eval_utils.py'), Path('tools/test.py'),
    Path('tools/train_utils/optimization/__init__.py'),
    Path('tools/train_utils/optimization/fastai_optim.py'),
    Path('tools/train_utils/optimization/learning_schedules_fastai.py'),
    Path('tools/cfgs/dataset_configs/vod_fusion.yaml')]
if point_set:
    files.extend(Path(path) for path in [
        'tools/research/run_local_point_set_full.sh',
        'tools/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend.yaml'])
    if attention.get('STATE_SAMPLING', {}).get('ENABLED', False):
        files.extend(Path(path) for path in [
            'diffusion_online/state_image_sampling.py',
            'tools/research/run_state_point_set_full.sh',
            'tools/cfgs/hgsfusion/hgsfusion_vod_state_point_set_diffusion.yaml'])
occupancy = cfg.MODEL.FusionVFE.RadarOccupancy
assert not ('RSC_GATE' in occupancy and 'CONSISTENCY_DSM' in occupancy), 'Use one gate config name'
rsc_gate = occupancy.get('RSC_GATE', occupancy.get('CONSISTENCY_DSM', {}))
if rsc_gate.get('ENABLED', False):
    files.extend(Path(path) for path in [
        'pcdet/models/backbones_3d/vfe/radar_supported_consensus_gate.py',
        'pcdet/models/backbones_3d/vfe/consistency_dsm.py',
        'tools/research/run_state_consistency_dsm_full.sh'])
if visual.get('ENABLED', False):
    files.extend(Path(path) for path in [
        'pcdet/models/backbones_3d/vfe/pillarnet_modules/radar_query_visual_residual.py',
        'tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml',
        'tools/research/run_radar_query_gate_full.sh'])
if ospe.get('ENABLED', False):
    files.extend(Path(path) for path in [
        'pcdet/models/backbones_3d/vfe/pillarnet_modules/online_semantic_point_encoding.py',
        'tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml',
        'tools/research/run_ospe_full.sh'])
files.append(Path('tools/train_utils/radar_query_finetune.py'))
# Preserve the equivalent compute changes as well as the method changes.
files.extend(Path(path) for path in [
    'pcdet/utils/metric_utils.py',
    'pcdet/models/backbones_3d/vfe/pillarnet_modules/pcnres18.py',
    'pcdet/models/backbones_3d/vfe/pillarnet_modules/lss_fpn.py',
    'pcdet/models/model_utils/basic_block_2d.py'])
if surface.get('ENABLED', False):
    files.append(Path('tools/research/run_s1_surface_quality_full.sh'))
if attention.get('ENABLED', False):
    files.append(Path('tools/research/run_s1_surface_cross_attention_full.sh'))
# These modules also implement the image path when depth supervision is off.
files.extend(Path(path) for path in [
    'diffusion_online/image_depth_supervision.py',
    'pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/depth_ffn.py',
    'pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/ddn/ddn_template.py',
    'pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/ddn_loss/ddn_loss.py',
    'pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/ddn_loss/balancer.py',
    'pcdet/models/backbones_3d/vfe/image_vfe_modules/f2v/frustum_to_voxel_multi_scale.py',
    'pcdet/models/backbones_3d/vfe/image_vfe_modules/f2v/frustum_grid_generator.py',
    'pcdet/models/backbones_3d/vfe/image_vfe_modules/f2v/sampler.py',
    'pcdet/utils/transform_utils.py'])
if backend_contract is not None:
    files.extend(Path(path) for path in [
        'tools/research/run_diffusion_hgsfusion_backend_full.sh',
        'tools/research/run_diffusion_shared_reader_full.sh',
        'tools/research/check_diffusion_hgsfusion_backend.py',
        'tools/cfgs/hgsfusion/hgsfusion_vod.yaml',
        'tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_cross_attention.yaml',
        'pcdet/models/backbones_3d/vfe/pillarnet_modules/dynamic_pillar_encoder.py',
        'pcdet/models/backbones_3d/vfe/radar_occupancy_2d_v2.py',
        'pcdet/models/fusion/fusion_after_bev_se_direct.py',
        'pcdet/ops/pillar_ops/pillar_utils.py',
        'pcdet/ops/pillar_ops/pillar_modules.py',
        'pcdet/ops/pillar_ops/group_utils.py',
        'pcdet/ops/pillar_ops/scatter_utils.py'])
hashes = {}
for source in files:
    target = output / 'source_snapshot' / source
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
metadata = dict(config=sys.argv[1], gpus=sys.argv[3], total_batch=2, epochs=25,
    gradient_accumulation_steps=accumulation_steps, effective_batch_size=2 * accumulation_steps,
    optimizer_updates_per_epoch=(((counts['train'] + 1) // 2 + accumulation_steps - 1) // accumulation_steps),
    cuda_allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
    evaluation_start_epoch=15, evaluation_end_epoch=25,
    evaluation_mode='after_each_training_epoch', evaluation_interval=1,
    initialization=f'fresh detector; image pretrained; diffusion {diffusion_initialization}; fresh optimizer',
    diffusion_initialization=diffusion_initialization,
    diffusion_candidate_config=dict(online.get('CANDIDATE_CONFIG', {})),
    diffusion_x0_target=online.X0_TARGET,
    local_point_set=dict(online.get('LOCAL_POINT_SET', {})),
    state_image_sampling=dict(attention.get('STATE_SAMPLING', {})),
    rsc_gate=dict(rsc_gate),
    radar_query_visual_residual=dict(visual),
    ospe=dict(ospe),
    config_overrides=config_overrides,
    gate_type='RadarSupportedConsensusGate' if rsc_gate.get('ENABLED', False) else 'HGSFusion DSM',
    diffusion_sampling_steps=dict(
        train=online.get('STEPS', online.get('STEPS_TRAIN', 4)),
        eval=online.get('STEPS', online.get('STEPS_EVAL', 8))),
    image_depth_supervision=bool(cfg.MODEL.FusionVFE.ImageVFE.USE_DEPTH),
    reference_depth_supervision=dict(reference),
    full_info_counts=counts, source_sha256=hashes,
    initial_weights={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in initial_paths})
if backend_contract is not None:
    metadata['backend_contract'] = backend_contract
(output / 'run_manifest.json').write_text(json.dumps(metadata, indent=2))
if ospe.get('ENABLED', False):
    # Original source snapshots stay byte-exact; save runtime overrides separately.
    effective = json.loads(json.dumps(cfg, default=str))
    (output / 'effective_config.yaml').write_text(yaml.safe_dump(effective, sort_keys=False))
print(f'Full-data training prepared: {counts}; output: {output}', flush=True)
PY
export CUDA_VISIBLE_DEVICES="$train_gpus"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "${train_command[@]}"
