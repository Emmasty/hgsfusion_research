"""Prepare compact Swin-L instance maps for VoD training and validation frames."""

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion.yaml'
MODEL_CONFIG = ROOT / 'segmentation_model/mask2former_swinL/maskformer2_swin_large_IN21k_384_bs16_90k.yaml'
MODEL_WEIGHTS = ROOT / 'segmentation_model/mask2former_swinL/model_final_dfa862.pkl'


def dataset_frames(config, scope):
    import sys
    sys.path.insert(0, str(ROOT))
    from pcdet.config import cfg, cfg_from_yaml_file

    cfg_from_yaml_file(str(config), cfg)
    ds = cfg.DATA_CONFIG
    root = (ROOT / ds.DATA_PATH).resolve()
    result = {}
    for mode, limit_key in (('train', 'PILOT_TRAIN_FRAMES'), ('test', 'PILOT_VAL_FRAMES')):
        infos = []
        for info_path in ds.INFO_PATH[mode]:
            with (root / info_path).open('rb') as handle:
                infos.extend(pickle.load(handle))
        limit = int(ds.get(limit_key, 0)) if scope == 'pilot' else 0
        if limit and len(infos) > limit:
            rng = np.random.default_rng(int(ds.get('PILOT_SEED', 2026)))
            selected = np.sort(rng.choice(len(infos), limit, replace=False))
            infos = [infos[int(i)] for i in selected]
        result[mode] = [info['point_cloud']['lidar_idx'] for info in infos]
    if scope == 'train':
        result['test'] = []
    elif scope == 'val':
        result['train'] = []
    return result, root / 'training/image_2', ROOT / ds.ONLINE_MASK_DIR


def maps_from_instances(masks, classes, scores, image_shape, threshold):
    height, width = image_shape
    if masks.ndim != 3 or masks.shape[1:] != (height, width):
        raise ValueError(f'instance masks {masks.shape} do not match image {(height, width)}')
    if len(masks) != len(classes) or len(masks) != len(scores):
        raise ValueError('mask/class/score counts differ')
    score_map = np.zeros((height, width), dtype=np.uint8)
    class_map = np.zeros_like(score_map)
    for mask, class_id, score in zip(masks, classes, scores):
        if not (0 <= class_id < 8 and score >= threshold):
            continue
        quantized = int(np.clip(np.rint(float(score) * 255), 1, 255))
        update = np.asarray(mask, dtype=bool) & (quantized > score_map)
        score_map[update] = quantized
        class_map[update] = int(class_id) + 1
    return score_map, class_map


def save_maps(path, score_map, class_map, threshold):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, soft_score=score_map, class_id=class_map,
                        model=np.array('mask2former_swinL'),
                        threshold=np.float32(threshold))


def compatible(path, threshold):
    if not path.is_file():
        return False
    try:
        with np.load(path) as record:
            return (str(record['model']) == 'mask2former_swinL' and
                    float(record['threshold']) == float(np.float32(threshold)) and
                    record['soft_score'].shape == record['class_id'].shape)
    except (ValueError, KeyError, OSError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('generate', 'check', 'convert'))
    parser.add_argument('--cfg-file', type=Path, default=DEFAULT_CFG)
    parser.add_argument('--scope', choices=('pilot', 'train', 'val', 'trainval'), default='pilot',
                        help='pilot subset, full official train, full official val, or both')
    parser.add_argument('--output-dir', type=Path, help='override ONLINE_MASK_DIR from the config')
    parser.add_argument('--num-shards', type=int, default=1,
                        help='number of independent frame shards for parallel GPU jobs')
    parser.add_argument('--shard-index', type=int, default=0,
                        help='zero-based shard assigned to this process')
    parser.add_argument('--threshold', type=float, default=0.3)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--min-size', type=int, default=1024)
    parser.add_argument('--max-size', type=int, default=2048)
    parser.add_argument('--source', type=Path, help='existing instance NPZ, for convert')
    parser.add_argument('--output', type=Path, help='compact output NPZ, for convert')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--limit', type=int, default=0,
                        help='process only this many missing frames, for a memory smoke test')
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error('--threshold must be in (0, 1]')
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error('require --num-shards >= 1 and 0 <= --shard-index < --num-shards')
    if args.action == 'convert':
        if args.source is None or args.output is None:
            parser.error('convert requires --source and --output')
        with np.load(args.source) as data:
            masks, classes, scores = data['masks'], data['classes'], data['scores']
        image_shape = masks.shape[1:]
        score_map, class_map = maps_from_instances(masks, classes, scores, image_shape,
                                                   args.threshold)
        save_maps(args.output, score_map, class_map, args.threshold)
        print(f'{args.output}: {int((score_map > 0).sum())} foreground pixels')
        return

    frames, image_dir, output_dir = dataset_frames(args.cfg_file, args.scope)
    if args.output_dir is not None:
        output_dir = args.output_dir
    all_ids = list(dict.fromkeys(frames['train'] + frames['test']))
    ids = all_ids[args.shard_index::args.num_shards]
    missing = [frame for frame in ids if not compatible(output_dir / f'{frame}.npz', args.threshold)]
    print(f'train={len(frames["train"])} val={len(frames["test"])} unique={len(ids)} '
          f'shard={args.shard_index}/{args.num_shards} '
          f'missing_or_incompatible={len(missing)}', flush=True)
    if args.action == 'check':
        if missing:
            raise SystemExit(f'missing Swin-L mask: {output_dir / (missing[0] + ".npz")}; '
                             'run prepare_masks.py generate')
        return
    if not missing and not args.force:
        return

    import sys
    sys.path.insert(0, str(ROOT))
    import torch
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from detectron2.projects.deeplab import add_deeplab_config
    from mask2former import add_maskformer2_config

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable for Swin-L segmentation')
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(str(MODEL_CONFIG))
    cfg.MODEL.WEIGHTS = str(MODEL_WEIGHTS)
    cfg.MODEL.DEVICE = args.device
    cfg.INPUT.MIN_SIZE_TEST = args.min_size
    cfg.INPUT.MAX_SIZE_TEST = args.max_size
    if cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES != 8 or not cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
        raise ValueError('expected Cityscapes eight-class instance segmentation config')
    cfg.freeze()
    predictor = DefaultPredictor(cfg)
    todo = ids if args.force else missing
    if args.limit:
        todo = todo[:args.limit]
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for index, frame in enumerate(todo, 1):
        image = cv2.imread(str(image_dir / f'{frame}.jpg'))
        if image is None:
            raise FileNotFoundError(image_dir / f'{frame}.jpg')
        with torch.inference_mode():
            result = predictor(image)['instances'].to('cpu')
        score_map, class_map = maps_from_instances(
            result.pred_masks.numpy(), result.pred_classes.numpy(), result.scores.numpy(),
            image.shape[:2], args.threshold)
        save_maps(output_dir / f'{frame}.npz', score_map, class_map, args.threshold)
        if index % 10 == 0 or index == len(todo):
            print(f'{index}/{len(todo)} {frame}: {(score_map > 0).sum()} foreground pixels',
                  flush=True)
    if args.device == 'cuda':
        print(f'Swin-L CUDA peak allocated={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB '
              f'reserved={torch.cuda.max_memory_reserved() / 2**30:.2f} GiB', flush=True)


if __name__ == '__main__':
    main()
