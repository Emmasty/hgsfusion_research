"""Validate the original HGSFusion backend and the retained diffusion frontend."""
import argparse
import copy
import json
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


def assert_backend_matches(cfg):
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
