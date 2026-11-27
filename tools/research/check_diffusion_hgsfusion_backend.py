"""Validate the original HGSFusion backend and the retained diffusion frontend."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file

BASELINE = ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod.yaml'
FRONTEND = ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_cross_attention.yaml'
CONFIG = ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_diffusion_hgsfusion_backend.yaml'
SHARED_CONFIG = ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend.yaml'
STATE_CONFIG = ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_state_point_set_diffusion.yaml'
STATE_CONFIG_SHA256 = 'a7b79de6e66d6d75ee8643280fcb8816eb6d6ade03a8b0adce8a913bac105140'


def assert_backend_matches(cfg):
    ospe = cfg.MODEL.FusionVFE.RadarBackbone.READER.get('OSPE')
    if ospe is not None:
        normalized = copy.deepcopy(cfg)
        reader = normalized.MODEL.FusionVFE.RadarBackbone.READER
        reader.pop('OSPE')
        assert not cfg.DATA_CONFIG.ONLINE_FOREGROUND_FROM_RHGM
        assert isinstance(reader.SHARED_POINT_ENCODER, bool), 'OSPE SHARED_POINT_ENCODER must be boolean'
        assert not reader.get('RADAR_QUERY_VISUAL_RESIDUAL', {}).get('ENABLED', False)
        assert ospe.EMBEDDING_MODE in ('direct', 'learned')
        assert ospe.get('SWEEP_MODE', 'current') in ('current', 'all'), 'OSPE SWEEP_MODE must be current or all'
        assert ospe.IMAGE_CHANNELS == [cfg.MODEL.FusionVFE.ImageVFE.FFN.CHANNEL_REDUCE.out_channels] * 4
        assert ospe.DETACH_IMAGE_FEATURES and ospe.CURRENT_TIME_EPS > 0
        assert isinstance(ospe.get('FOREGROUND_ONLY', False), bool)
        weights = ospe.get('CLASS_WEIGHTS', [ospe.get('BACKGROUND_WEIGHT', .1), 1., 1., 1.])
        assert isinstance(weights, (list, tuple)) and len(weights) == 4
        assert all(isinstance(w, (int, float)) and not isinstance(w, bool) and
                   math.isfinite(w) and w > 0 for w in weights), 'Invalid OSPE CLASS_WEIGHTS'
        reference = cfg_from_yaml_file(str(ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml'), EasyDict())
        reader_changes = {}
        reference_reader = reference.MODEL.FusionVFE.RadarBackbone.READER
        if reader.SHARED_POINT_ENCODER != reference_reader.SHARED_POINT_ENCODER:
            reader_changes['MODEL.FusionVFE.RadarBackbone.READER.SHARED_POINT_ENCODER'] = dict(
                recorded=reference_reader.SHARED_POINT_ENCODER, current=reader.SHARED_POINT_ENCODER)
            reader.SHARED_POINT_ENCODER = reference_reader.SHARED_POINT_ENCODER
        for key in ('ROOT_DIR', 'LOCAL_RANK', 'TAG', 'EXP_GROUP_PATH'):
            normalized.pop(key, None)
        # Batch-size experiments may tune peak LR. Normalize this field only in
        # the comparison copy; training still uses cfg's LR, recorded below.
        current_lr, reference_lr = normalized.OPTIMIZATION.LR, reference.OPTIMIZATION.LR
        assert (isinstance(current_lr, (int, float)) and not isinstance(current_lr, bool)
                and math.isfinite(current_lr) and current_lr > 0), 'OSPE LR must be finite and positive'
        optimization_changes = {}
        if current_lr != reference_lr:
            optimization_changes['OPTIMIZATION.LR'] = dict(recorded=reference_lr, current=current_lr)
            normalized.OPTIMIZATION.LR = reference_lr
        assert normalized == reference, 'OSPE recipe changes more than declared point encoding and semantic conditioning'
        contract = assert_backend_matches(normalized)
        contract.update(ospe=dict(ospe), ospe_base_config_equal=not optimization_changes and not reader_changes,
                        ospe_base_except_declared_optimization_equal=not reader_changes,
                        ospe_base_except_declared_changes_equal=True,
                        ospe_declared_optimization_changes=optimization_changes,
                        ospe_declared_reader_changes=reader_changes,
                        ospe_separate_point_encoders=not cfg.MODEL.FusionVFE.RadarBackbone.READER.SHARED_POINT_ENCODER,
                        ospe_foreground_only=ospe.get('FOREGROUND_ONLY', False),
                        ospe_measured_validity_slot=28 if ospe.get('FOREGROUND_ONLY', False) else None,
                        ospe_point_encoder_input_dims=dict(measured=31, generated=31, quality=29),
                        ospe_current_sweep_only=ospe.get('SWEEP_MODE', 'current') == 'current',
                        ospe_supervise_current_sweep_only=True, ospe_preserve_raw_count=True,
                        state_experiment_except_declared_changes_equal=False)
        return contract
    visual = cfg.MODEL.FusionVFE.RadarBackbone.READER.get('RADAR_QUERY_VISUAL_RESIDUAL')
    if visual is not None:
        normalized = copy.deepcopy(cfg)
        normalized.MODEL.FusionVFE.RadarBackbone.READER.pop('RADAR_QUERY_VISUAL_RESIDUAL')
        assert not cfg.DATA_CONFIG.ONLINE_FOREGROUND_FROM_RHGM
        assert cfg.MODEL.FusionVFE.RadarBackbone.READER.SHARED_POINT_ENCODER
        reference = cfg_from_yaml_file(str(ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml'), EasyDict())
        for key in ('ROOT_DIR', 'LOCAL_RANK', 'TAG', 'EXP_GROUP_PATH'):
            normalized.pop(key, None)
        assert normalized == reference, 'Radar-query recipe changes more than the measured-point adapter'
        contract = assert_backend_matches(normalized)
        contract.update(radar_query_visual_residual=dict(visual),
                        radar_query_base_config_equal=True,
                        state_experiment_except_declared_changes_equal=False)
        return contract
    occupancy = cfg.MODEL.FusionVFE.RadarOccupancy
    assert not ('RSC_GATE' in occupancy and 'CONSISTENCY_DSM' in occupancy), 'Use one gate config name'
    gate_key = 'RSC_GATE' if 'RSC_GATE' in occupancy else 'CONSISTENCY_DSM'
    gate_config = occupancy.get(gate_key)
    if gate_config is not None:
        # Historical state recipe remains immutable. New recipes may explicitly
        # change only raw-input routing and use a shared DDIM sampling schedule.
        assert hashlib.sha256(STATE_CONFIG.read_bytes()).hexdigest() == STATE_CONFIG_SHA256
        normalized = copy.deepcopy(cfg)
        normalized.MODEL.FusionVFE.RadarOccupancy.pop(gate_key)
        for key in ('ROOT_DIR', 'LOCAL_RANK', 'TAG', 'EXP_GROUP_PATH'):
            normalized.pop(key, None)
        reference = cfg_from_yaml_file(str(STATE_CONFIG), EasyDict())
        recorded_equal = normalized == reference
        changes = {}
        if gate_key == 'RSC_GATE':
            for key in ('USE_VIRTUAL_POINTS', 'ONLINE_FOREGROUND_FROM_RHGM'):
                value = normalized.DATA_CONFIG[key]
                assert isinstance(value, bool)
                expected = reference.DATA_CONFIG[key]
                if value != expected:
                    changes['DATA_CONFIG.' + key] = dict(recorded=expected, current=value)
                normalized.DATA_CONFIG[key] = expected
            online = normalized.MODEL.FusionVFE.OnlineDiffusion
            if 'STEPS' in online:
                assert 'STEPS_TRAIN' not in online and 'STEPS_EVAL' not in online
                steps = online.pop('STEPS')
                assert isinstance(steps, int) and not isinstance(steps, bool) and 2 <= steps <= 100
                recorded = reference.MODEL.FusionVFE.OnlineDiffusion
                changes['diffusion_sampling_steps'] = dict(
                    recorded=dict(train=recorded.STEPS_TRAIN, eval=recorded.STEPS_EVAL),
                    current=dict(train=steps, eval=steps))
                online.STEPS_TRAIN, online.STEPS_EVAL = recorded.STEPS_TRAIN, recorded.STEPS_EVAL
        assert normalized == reference, (
            'RSC Gate must preserve every non-DSM state experiment setting except declared input flags and shared steps')
        assert isinstance(gate_config.ENABLED, bool)
        assert set(gate_config) <= {
            'ENABLED', 'ALPHA', 'SUPPORT_FLOOR', 'SUPPORT_KERNEL',
            'IMAGE_LOSS_WEIGHT', 'WARMUP_EPOCHS', 'TRANSITION_EPOCHS', 'LOG_INTERVAL'}
        contract = assert_backend_matches(normalized)
        contract.update(rsc_gate=dict(gate_config),
                        gate_type='RadarSupportedConsensusGate',
                        state_experiment_except_dsm_config_equal=recorded_equal,
                        state_experiment_except_declared_changes_equal=True,
                        declared_state_changes=changes,
                        original_model_config_equal=False,
                        original_backend_except_reader_config_equal=False,
                        original_backend_except_reader_and_image_depth_config_equal=False)
        if gate_config.ENABLED:
            contract['occupancy'] = 'RadarOccupancy2DV2/ASPP/focal + RadarSupportedConsensusGate'
        return contract
    if cfg.MODEL.FusionVFE.OnlineDiffusion.get('X0_TARGET') == 'lidar_local_xyz_set':
        # The XYZ experiment changes the frontend and its label source only.
        # Normalize those explicit changes before reusing the strict backend
        # contract; do not accidentally claim the old frontend was preserved.
        normalized = copy.deepcopy(cfg)
        shared_cfg = cfg_from_yaml_file(str(SHARED_CONFIG), EasyDict())
        online = normalized.MODEL.FusionVFE.OnlineDiffusion
        assert online.INITIALIZATION == 'random' and not online.get('CHECKPOINT')
        assert online.TRAIN_CONDITION_ENCODER and online.IMAGE_CROSS_ATTENTION.ENABLED
        assert not online.RAY_CONSTRAINTS and online.WEAK_TEACHER == 'none'
        assert not online.SURFACE_SUPERVISION.ENABLED and not online.REFERENCE_DEPTH_SUPERVISION.ENABLED
        assert online.DEPTH_WEIGHT == 0 and online.LOCAL_POINT_SET.SET_WEIGHT > 0
        assert online.LOCAL_POINT_SET.SCALE_M > 0 and 2 <= online.SAMPLES_PER_ANCHOR <= 6
        state_sampling = online.IMAGE_CROSS_ATTENTION.pop('STATE_SAMPLING', {})
        if state_sampling:
            assert set(state_sampling) == {'ENABLED', 'MAX_NORMALIZED_TIME'}
            assert isinstance(state_sampling.ENABLED, bool)
            assert 0 <= state_sampling.MAX_NORMALIZED_TIME <= 1
        assert normalized.DATA_CONFIG.pop('LIDAR_POINT_SET_SUPERVISION') is True
        assert normalized.DATA_CONFIG.LIDAR_SURFACE_SUPERVISION is False
        normalized.DATA_CONFIG.LIDAR_SURFACE_SUPERVISION = True
        expected = copy.deepcopy(shared_cfg.MODEL.FusionVFE.OnlineDiffusion)
        changed = ('X0_TARGET', 'RAY_CONSTRAINTS', 'WEAK_TEACHER', 'DEPTH_WEIGHT',
                   'SURFACE_SUPERVISION', 'REFERENCE_DEPTH_SUPERVISION', 'LOCAL_POINT_SET')
        for key in changed:
            online.pop(key, None)
            expected.pop(key, None)
        assert online == expected, 'Unexpected frontend change beyond the local point-set experiment'
        normalized.MODEL.FusionVFE.OnlineDiffusion = shared_cfg.MODEL.FusionVFE.OnlineDiffusion
        contract = assert_backend_matches(normalized)
        contract.update(diffusion_frontend_preserved=False, diffusion_state='source-local XYZ point set',
                        lidar_teacher='raw measured camera XYZ, train only', reference_depth_supervision=False,
                        state_image_sampling=dict(state_sampling))
        return contract
    baseline = cfg_from_yaml_file(str(BASELINE), EasyDict())
    previous = cfg_from_yaml_file(str(FRONTEND), EasyDict())
    backend = copy.deepcopy(cfg.MODEL)
    online = backend.FusionVFE.pop('OnlineDiffusion')
    reader = backend.FusionVFE.RadarBackbone.READER
    shared = reader.get('SHARED_POINT_ENCODER', False)
    image_depth = bool(backend.FusionVFE.ImageVFE.USE_DEPTH)
    if shared:
        assert reader.ENCODING_TYPE == 'source_aware' and reader.INCLUDE_FOREGROUND
        assert reader.GENERATED_POOLING == 'weighted_max'
        assert reader.GEOMETRY_QUALITY.ENABLED and online.EXPORT_QUALITY_TARGETS
        assert backend.FusionVFE.RadarBackbone.pop('REAL_POINTS_ONLY') is False
        backend.FusionVFE.RadarBackbone.READER = copy.deepcopy(baseline.MODEL.FusionVFE.RadarBackbone.READER)
    if image_depth:
        image = backend.FusionVFE.ImageVFE
        assert image.FFN.pop('DEPTH_TARGET_SOURCE') == 'diffusion_depth_map'
        assert image.FFN.pop('DEFER_FRUSTUM')
        assert image.FFN.LOSS.ARGS.pop('sparse_valid_only')
        assert image.F2V.pop('FACTORIZED_DEPTH') and image.F2V.pop('IMAGE_FLIP_AWARE')
        assert image.F2V.pop('DEPTH_CHANNEL_CHUNK') == 16
        assert not image.FFN.get('USE_LIDAR_DEPTH', False)
        image.USE_DEPTH = False
    assert backend == baseline.MODEL, 'Detector config differs from original HGSFusion'
    assert cfg.CLASS_NAMES == baseline.CLASS_NAMES
    data = copy.deepcopy(cfg.DATA_CONFIG)
    frontend_keys = ['ONLINE_DIFFUSION', 'ONLINE_FOREGROUND_FROM_RHGM',
                     'LIDAR_SURFACE_SUPERVISION', 'ONLINE_MASK_DIR',
                     'PILOT_TRAIN_FRAMES', 'PILOT_VAL_FRAMES']
    for key in frontend_keys:
        data.pop(key)
    assert data == baseline.DATA_CONFIG, 'Non-diffusion dataset settings differ'
    assert cfg.DATA_CONFIG.ONLINE_DIFFUSION and cfg.DATA_CONFIG.ONLINE_FOREGROUND_FROM_RHGM
    assert not cfg.DATA_CONFIG.get('NO_DUP', False)
    assert online.EXPORT_QUALITY_TARGETS == bool(shared) and online.PRESERVE_DETECTOR_RNG
    retained = copy.deepcopy(online)
    retained.pop('PRESERVE_DETECTOR_RNG')
    retained.EXPORT_QUALITY_TARGETS = True
    reference = retained.pop('REFERENCE_DEPTH_SUPERVISION', {})
    if reference:
        assert reference == dict(ENABLED=True, WEIGHT=.1, BETA=.5)
        assert retained.TRAIN_CONDITION_ENCODER and retained.X0_TARGET == 'lidar_depth_residual'
    initialization = retained.pop('INITIALIZATION', 'checkpoint')
    assert initialization in ('random', 'checkpoint')
    if initialization == 'random':
        assert not retained.get('CHECKPOINT')
        assert retained.TRAIN_CONDITION_ENCODER and retained.X0_TARGET == 'lidar_depth_residual'
        # Explicitly preserve the five sampling settings consumed by the old
        # frontend, without opening or depending on the pilot checkpoint.
        assert retained.pop('CANDIDATE_CONFIG') == dict(
            SEED=42, SIGMA_RANGE_M=.4, SIGMA_AZ_DEG=1., SIGMA_EL_DEG=.5, PATCH_SIZE=9)
        retained.CHECKPOINT = previous.MODEL.FusionVFE.OnlineDiffusion.CHECKPOINT
    assert retained == previous.MODEL.FusionVFE.OnlineDiffusion, 'Diffusion frontend changed'
    optim = copy.deepcopy(cfg.OPTIMIZATION)
    assert optim.pop('USE_AMP') and optim.pop('LOSS_SCALE_FP16') == 128.
    assert optim == baseline.OPTIMIZATION, 'Optimizer/schedule differs from baseline'
    return dict(original_model_config_equal=not shared and not image_depth,
        original_backend_except_reader_config_equal=not image_depth,
        original_backend_except_reader_and_image_depth_config_equal=True,
        image_depth_supervision=image_depth,
        reference_depth_supervision=bool(reference.get('ENABLED', False)),
        original_non_diffusion_data_config_equal=True,
        diffusion_initialization=initialization,
        diffusion_pilot_weights_loaded=initialization == 'checkpoint',
        candidate_sampling_preserved=True,
        diffusion_frontend_preserved=True, foreground='original cached measured real_points only',
        reader='shared MLP/LayerNorm/weighted_max' if shared else 'DynamicPillarFeatureNet/split',
        occupancy='RadarOccupancy2DV2/ASPP/focal',
        fusion='FusionAfterBEVSEDirect', reader_quality_loss=bool(shared),
        source_group_fusion=False, cached_rhgm_virtual_points_used=False,
        preserve_rng_around_diffusion_initialization=True,
        engineering_overrides=dict(USE_AMP=True, LOSS_SCALE_FP16=128.))


def check_foreground_files(cfg):
    import pickle
    counts = {}
    for mode in ['train', 'test']:
        infos = []
        for filename in cfg.DATA_CONFIG.INFO_PATH[mode]:
            with (ROOT / cfg.DATA_CONFIG.DATA_PATH / filename).open('rb') as stream:
                infos.extend(pickle.load(stream))
        split = cfg.DATA_CONFIG.DATA_SPLIT[mode]
        folder = 'testing' if split == 'test' else 'training'
        directory = ROOT / cfg.DATA_CONFIG.DATA_PATH / folder / cfg.DATA_CONFIG.VIRTUAL_POINT_PREFIX
        missing = [str(info['point_cloud']['lidar_idx']) for info in infos
                   if not (directory / f"{info['point_cloud']['lidar_idx']}.pkl.npy").is_file()]
        if missing:
            raise FileNotFoundError(f'Missing original foreground cache: {directory}/{missing[0]}.pkl.npy')
        counts[mode] = len(infos)
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', default=str(CONFIG))
    parser.add_argument('--check_files', action='store_true')
    args = parser.parse_args()
    cfg = cfg_from_yaml_file(args.cfg_file, EasyDict())
    result = assert_backend_matches(cfg)
    if args.check_files:
        result['foreground_cache_counts'] = check_foreground_files(cfg)
    print(json.dumps(result, indent=2))
