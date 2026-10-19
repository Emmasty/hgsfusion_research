"""Fixed-update S0/S1/S2 LiDAR supervision pilots (prepare/train/evaluate).

Run directly from the repository root; no tools.research package is required.
This entry never auto-resumes, compresses OneCycle, or starts full training.
"""
import argparse
from contextlib import nullcontext
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

DEFAULT_CONFIG = 'tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_source_pillars.yaml'
DEFAULT_CHECKPOINT = ('output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_source_pillars/'
                      'source_pillars_swinL_full/ckpt/checkpoint_epoch_19.pth')
ARMS = {'S0': 'none', 'S1': 'reachable6', 'S2': 'gaussian'}


def read_config(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    return cfg_from_yaml_file(str(path), EasyDict())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def prepare(args):
    config = read_config(args.cfg_file)
    root = Path(config.DATA_CONFIG.DATA_PATH)
    pools = {}
    for mode, split in [('train', 'train'), ('test', 'val')]:
        infos = []
        for path in config.DATA_CONFIG.INFO_PATH[mode]:
            with (root / path).open('rb') as stream:
                infos.extend(pickle.load(stream))
        official = set((root / 'ImageSets' / f'{split}.txt').read_text().split())
        pools[split] = sorted(set(str(x['point_cloud']['lidar_idx']) for x in infos) & official)
    if set(pools['train']) & set(pools['val']):
        raise ValueError('Official train/val overlap')
    rng = np.random.default_rng(args.seed)
    selected = {}
    for split, count in [('train', args.joint_train), ('val', args.joint_val)]:
        if not 0 < count <= len(pools[split]):
            raise ValueError(f'{split}: requested {count}, available {len(pools[split])}')
        selected[split] = rng.choice(pools[split], count, replace=False).tolist()
    if not (0 < args.generator_train <= args.joint_train and 0 < args.generator_val <= args.joint_val):
        raise ValueError('Generator subsets must be positive and no larger than joint subsets')
    manifest = dict(version=1, seed=args.seed, cfg_file=args.cfg_file,
        cfg_sha256=sha256(args.cfg_file), stages={
            'generator': dict(train_ids=sorted(selected['train'][:args.generator_train]),
                              val_ids=sorted(selected['val'][:args.generator_val])),
            'joint': dict(train_ids=sorted(selected['train']), val_ids=sorted(selected['val']))})
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise FileExistsError(f'Refusing to replace a different sample manifest: {path}')
    else:
        dump(path, manifest)
    print(json.dumps(dict(manifest=str(path), stages={name:{k:len(v) for k,v in row.items()}
                                                     for name,row in manifest['stages'].items()}), indent=2))


class SeededDataset(Dataset):
    """Augmentation depends on sample/epoch, independent of model RNG use."""
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        index, epoch = key
        seed = (self.seed + epoch * 100003 + index * 1009) % (2 ** 23)
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            with torch.random.fork_rng(devices=[]):
                np.random.seed(seed)
                random.seed(seed)
                # Only CPU RNG: workers must never initialize CUDA.
                torch.random.default_generator.manual_seed(seed)
                result = self.dataset[index]
                result['pilot_rng_seed'] = np.int64(seed)
                return result
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)


class EpochSampler(Sampler):
    def __init__(self, size, seed, rank, world, training):
        self.size, self.seed, self.rank, self.world = size, seed, rank, world
        self.training, self.epoch = training, 0

    def __iter__(self):
        if self.training:
            g = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = torch.randperm(self.size, generator=g).tolist()
            padded = ((len(indices) + self.world - 1) // self.world) * self.world
            indices = (indices * ((padded + len(indices) - 1) // len(indices)))[:padded]
            return iter((i, self.epoch) for i in indices[self.rank::self.world])
        return iter(range(self.rank, self.size, self.world))

    def __len__(self):
        return ((self.size + self.world - 1) // self.world if self.training else
                len(range(self.rank, self.size, self.world)))


def make_dataset(config, ids, training, logger):
    from pcdet.datasets.kitti.vod_dataset import VODDataset
    data_cfg = copy.deepcopy(config.DATA_CONFIG)
    data_cfg.PILOT_TRAIN_FRAMES = data_cfg.PILOT_VAL_FRAMES = 0
    dataset = VODDataset(data_cfg, config.CLASS_NAMES, training=training, logger=logger)
    by_id = {str(row['point_cloud']['lidar_idx']):row for row in dataset.kitti_infos}
    if len(set(ids)) != len(ids) or set(ids) - set(by_id):
        raise ValueError('Manifest contains duplicate or unavailable frame IDs')
    dataset.kitti_infos = [by_id[frame] for frame in ids]
    dataset.sample_id_list = list(ids)
    return dataset


def make_loader(dataset, seed, rank, world, workers, training):
    sampler = EpochSampler(len(dataset), seed, rank, world, training)
    wrapped = SeededDataset(dataset, seed) if training else dataset
    loader = DataLoader(wrapped, batch_size=1, sampler=sampler, num_workers=workers,
        pin_memory=True, collate_fn=dataset.collate_batch,
        generator=torch.Generator().manual_seed(seed + rank))
    return loader, sampler


def load_generator_class():
    path = ROOT / 'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py'
    spec = importlib.util.spec_from_file_location('supervision_pilot_generator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OnlineRadarDiffusion


class GeneratorTask(torch.nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.generator = generator

    def forward(self, batch):
        self.generator(batch)
        return self.generator.loss, self.generator.metrics


def init_model(args, config, dataset, checkpoint, world, logger):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    weights = state['model_state']
    prefix = 'fusion_vfe.online_diffusion.'
    if args.stage == 'generator':
        generator = load_generator_class()(config.MODEL.FusionVFE.OnlineDiffusion,
                                            config.DATA_CONFIG.POINT_CLOUD_RANGE)
        generator.load_state_dict({k[len(prefix):]:v for k,v in weights.items() if k.startswith(prefix)},
                                  strict=True)
        model = GeneratorTask(generator)
    else:
        from pcdet.models import build_network
        model = build_network(config.MODEL, len(config.CLASS_NAMES), dataset)
        model.load_state_dict(weights, strict=True)
        if world > 1:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        generator = model.fusion_vfe.online_diffusion
    logger.info('Strict checkpoint load passed; fresh optimizer/scheduler state: %s', checkpoint)
    model.cuda()
    return model, generator


def cpu_state(state):
    if torch.is_tensor(state):
        return state.detach().cpu()
    if isinstance(state, dict):
        return {k:cpu_state(v) for k,v in state.items()}
    if isinstance(state, (tuple, list)):
        return type(state)(cpu_state(v) for v in state)
    return state


def save_checkpoint(path, model, args, step, optimizer, scaler, metadata):
    if args.stage == 'generator':
        state = {'fusion_vfe.online_diffusion.' + k:v for k,v in model.generator.state_dict().items()}
    else:
        state = model.state_dict()
    checkpoint = dict(model_state=cpu_state(state), optimizer_state=cpu_state(optimizer.state_dict()),
                      scaler_state=scaler.state_dict(), pilot=dict(stage=args.stage, arm=args.arm,
                      step=step, metadata=metadata), it=step, epoch=0)
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def error_metrics(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return dict(count=len(x), mae_m=float(x.mean()) if len(x) else None,
                p95_m=float(np.quantile(x, .95)) if len(x) else None,
                over_1m_fraction=float((x > 1).mean()) if len(x) else None)


def source_classes(xyz, boxes):
    result = torch.zeros(len(xyz), device=xyz.device, dtype=torch.long)
    for box in boxes:
        if box[3:6].min() <= 0:
            continue
        delta = xyz - box[:3]
        c, s = box[6].cos(), box[6].sin()
        local = torch.stack((c * delta[:, 0] + s * delta[:, 1],
                             -s * delta[:, 0] + c * delta[:, 1], delta[:, 2]), 1)
        inside = (local.abs() <= box[3:6] / 2).all(1)
        result[(result == 0) & inside] = box[-1].long()
    return result


@torch.no_grad()
def detection_counts(prediction, ground_truth):
    """Greedy 3D-IoU diagnostics, separate from official ignored-region AP."""
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    output = {}
    for class_id, name, threshold in [(1, 'Car', .5), (2, 'Pedestrian', .25), (3, 'Cyclist', .25)]:
        mask = prediction['pred_labels'] == class_id
        boxes = prediction['pred_boxes'][mask, :7]
        scores = prediction['pred_scores'][mask]
        truth = ground_truth[(ground_truth[:, -1] == class_id) & (ground_truth[:, 3:6].min(1).values > 0), :7]
        matched, used = 0, set()
        if len(boxes) and len(truth):
            overlap = iou3d_nms_utils.boxes_iou3d_gpu(boxes.contiguous(), truth.contiguous()).cpu().numpy()
            for index in scores.argsort(descending=True).cpu().tolist():
                eligible = np.argsort(-overlap[index])
                for target in eligible:
                    if overlap[index, target] < threshold:
                        break
                    if int(target) not in used:
                        used.add(int(target)); matched += 1
                        break
        output[name] = dict(predictions=len(boxes), ground_truth=len(truth), matched=matched,
            unmatched_predictions=len(boxes) - matched, unmatched_ground_truth=len(truth) - matched)
    return output


@torch.no_grad()
def geometry_rows(generator, batch, dataset):
    from diffusion_online.geometry import lidar_depth_targets
    if not generator.pilot_frames:
        return np.empty((0, 17), np.float64)
    record = generator.pilot_frames[0]
    # Reference LiDAR is loaded only after generation; never added to batch.
    frame = str(batch['frame_id'][0])
    shape = tuple(int(x) for x in batch['image_shape'][0])
    depth = torch.from_numpy(dataset.get_diffusion_depth_map(frame, shape)).to(record['uv'].device)
    n = len(record['uv'])
    errors, masks, prior_errors = [], [], []
    for radius in (2, 6):
        target, _, consistent, _, _ = lidar_depth_targets(depth, record['uv'], radius, 2.)
        delta = target - record['prior_depth']
        valid = (consistent & record['ray_valid'] & (delta >= record['lower']) & (delta <= record['upper']))
        # Validity is independent of the model's generated displacement/inside.
        error = (record['prior_depth'] + record['shift'] - target).abs()
        errors.append(torch.where(valid, error, torch.full_like(error, float('nan'))))
        prior_errors.append(torch.where(valid, delta.abs(), torch.full_like(delta, float('nan'))))
        masks.append(valid)
    classes = source_classes(record['source_xyz'], batch['gt_boxes'][0])
    saturated = ((record['shift'] - record['lower']).abs() < 1e-3) | (
        (record['shift'] - record['upper']).abs() < 1e-3)
    rows = [torch.full((n,), int(frame), device=depth.device), torch.arange(n, device=depth.device),
        record['uv'][:, 0], record['uv'][:, 1], errors[0], errors[1], prior_errors[0], prior_errors[1],
        classes, record['source_xyz'].norm(dim=1), record['source_scan'], record['inside'],
        saturated, record['shift'], record['raw_shift'], record['lower'], record['upper']]
    return torch.stack([x.double() for x in rows], 1).cpu().numpy()


GEOMETRY_COLUMNS = ['frame', 'candidate', 'u', 'v', 'error_2px', 'error_6px', 'prior_error_2px',
    'prior_error_6px', 'source_class', 'source_range', 'source_scan', 'inside', 'bound_saturated',
    'shift', 'raw_shift', 'lower', 'upper']


def summarize_geometry(rows):
    summary = dict(candidates=len(rows), columns=GEOMETRY_COLUMNS,
                   inside_fraction=float(rows[:, 11].mean()) if len(rows) else None,
                   bound_saturated_fraction=float(rows[:, 12].mean()) if len(rows) else None)
    for radius, col in [(2, 4), (6, 5)]:
        valid = np.isfinite(rows[:, col])
        groups = {'all':np.ones(len(rows), bool), 'Car':rows[:, 8] == 1,
                  'Pedestrian':rows[:, 8] == 2, 'Cyclist':rows[:, 8] == 3,
                  'current':np.abs(rows[:, 10]) < .5, 'historical':np.abs(rows[:, 10]) >= .5,
                  'range_0_20':rows[:, 9] < 20, 'range_20_40':(rows[:, 9] >= 20) & (rows[:, 9] < 40),
                  'range_40_plus':rows[:, 9] >= 40}
        summary[f'reference_{radius}px'] = dict(acceptance_fraction=float(valid.mean()) if len(rows) else 0.,
            generated={key:error_metrics(rows[mask & valid, col]) for key,mask in groups.items()},
            prior=error_metrics(rows[valid, col + 2]))
    return summary


def barrier(world):
    if world > 1:
        torch.distributed.barrier()


@torch.no_grad()
def evaluate(model, generator, loader, dataset, config, args, path, rank, world, logger):
    from pcdet.models import load_data_to_gpu
    path.mkdir(parents=True, exist_ok=True)
    model.eval()
    generator.collect_pilot_diagnostics = True
    modes = [False, True] if args.stage == 'generator' and not args.no_image_ablation else [False]
    for ablate in modes:
        name = 'image_condition_off' if ablate else 'normal'
        generator.pilot_disable_image_condition = ablate
        records, predictions, frame_ids = [], [], []
        recall, detection_diagnostics = {}, {}
        for batch in loader:
            if 'diffusion_depth_map' in batch:
                raise AssertionError('Validation inputs contain privileged LiDAR targets')
            load_data_to_gpu(batch)
            if args.stage == 'joint':
                # FP32 matches the existing detector validation convention.
                pred, current_recall = model(batch)
                predictions.extend(dataset.generate_prediction_dicts(batch, pred, config.CLASS_NAMES))
                counts = detection_counts(pred[0], batch['gt_boxes'][0])
                for class_name, values in counts.items():
                    totals = detection_diagnostics.setdefault(class_name, {})
                    for key,value in values.items():
                        totals[key] = totals.get(key, 0) + value
                for key,value in current_recall.items():
                    recall[key] = recall.get(key, 0) + int(value)
            else:
                model(batch)
            records.append(geometry_rows(generator, batch, dataset))
            frame_ids.extend(str(x) for x in batch['frame_id'])
        rows = np.concatenate(records) if records else np.empty((0, len(GEOMETRY_COLUMNS)))
        np.savez_compressed(path / f'{name}_geometry_rank{rank}.npz', rows=rows,
                            columns=np.asarray(GEOMETRY_COLUMNS))
        with (path / f'{name}_predictions_rank{rank}.pkl').open('wb') as stream:
            pickle.dump(dict(predictions=predictions, frames=frame_ids, recall=recall,
                             detection_diagnostics=detection_diagnostics), stream)
        barrier(world)
        if rank == 0:
            all_rows, all_predictions, all_frames, total_recall, total_diagnostics = [], [], [], {}, {}
            for worker in range(world):
                with np.load(path / f'{name}_geometry_rank{worker}.npz') as data:
                    all_rows.append(data['rows'])
                with (path / f'{name}_predictions_rank{worker}.pkl').open('rb') as stream:
                    data = pickle.load(stream)
                all_frames.extend(data['frames'])
                all_predictions.extend(data['predictions'])
                for key,value in data['recall'].items():
                    total_recall[key] = total_recall.get(key, 0) + value
                for class_name,values in data.get('detection_diagnostics', {}).items():
                    totals = total_diagnostics.setdefault(class_name, {})
                    for key,value in values.items():
                        totals[key] = totals.get(key, 0) + value
            if set(all_frames) != set(dataset.sample_id_list) or len(all_frames) != len(dataset):
                raise AssertionError('Missing or duplicate validation frames')
            merged = np.concatenate(all_rows)
            if len(merged):
                merged = merged[np.lexsort((merged[:, 1], merged[:, 0]))]
            np.savez_compressed(path / f'{name}_geometry.npz', rows=merged,
                                columns=np.asarray(GEOMETRY_COLUMNS))
            summary = summarize_geometry(merged)
            summary.update(frames=len(dataset), image_condition_disabled=ablate,
                           recall_counts=total_recall)
            if args.stage == 'joint':
                summary['detection_diagnostics'] = dict(counts=total_diagnostics,
                    protocol='Score-sorted greedy 3D IoU, Car .5/Pedestrian .25/Cyclist .25; '
                             'no official ignored-region handling; not official AP FP counts')
                by_id = {str(row['frame_id']):row for row in all_predictions}
                if len(by_id) != len(dataset):
                    raise AssertionError('Detector prediction IDs differ from validation manifest')
                ordered = [by_id[frame] for frame in dataset.sample_id_list]
                with (path / 'result.pkl').open('wb') as stream:
                    pickle.dump(ordered, stream)
                counts = {cls:int(sum(np.sum(row['annos']['name'] == cls) for row in dataset.kitti_infos))
                          for cls in config.CLASS_NAMES}
                summary['annotation_counts'] = counts
                if not args.skip_ap:
                    result_text, _ = dataset.evaluation(ordered, config.CLASS_NAMES,
                        eval_metric=config.MODEL.POST_PROCESSING.EVAL_METRIC, output_path=path)
                    (path / 'metrics.txt').write_text(result_text)
                    from eval_pillar_ab import parse_metrics
                    summary['ap'] = parse_metrics(result_text)
            dump(path / f'{name}_summary.json', summary)
            logger.info('Validation %s: %s', name, json.dumps(summary['reference_2px']))
        barrier(world)
    generator.pilot_disable_image_condition = False
    generator.collect_pilot_diagnostics = False


def grad_summary(module):
    parameters = [p for p in module.parameters() if p.requires_grad]
    gradients = [p.grad.float().norm() for p in parameters if p.grad is not None]
    return dict(norm=float(torch.stack(gradients).norm()) if gradients else 0.,
                missing=len(parameters) - len(gradients), tensors=len(parameters))


def run(args):
    from pcdet.models import load_data_to_gpu
    from pcdet.utils import common_utils
    if not torch.cuda.is_available():
        raise RuntimeError('The real-data pilot requires CUDA; prepare and CPU tests do not')
    world, rank = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    if world > 1:
        torch.distributed.init_process_group(backend='nccl')
    torch.set_num_threads(2)
    manifest = json.loads(args.manifest.read_text())
    config = read_config(args.cfg_file)
    if manifest['cfg_sha256'] != sha256(args.cfg_file):
        raise ValueError('Configuration differs from the one used to prepare the manifest')
    seed = manifest['seed']
    common_utils.set_random_seed(seed + rank)
    online_cfg = config.MODEL.FusionVFE.OnlineDiffusion
    online_cfg.update(WEAK_TEACHER=ARMS[args.arm], WEAK_WEIGHT=.25, WEAK_WARMUP_STEPS=100,
                      PILOT_RNG_ISOLATION=True, PILOT_SEED=seed)
    if not online_cfg.TRAIN_CONDITION_ENCODER:
        raise ValueError('Pilot requires trainable condition encoder')
    occupied = torch.tensor(int(rank == 0 and args.command == 'train' and args.output.exists()
                               and any(args.output.iterdir())), device='cuda')
    if world > 1:
        torch.distributed.broadcast(occupied, src=0)
    if occupied.item():
        raise FileExistsError(f'Use a fresh output directory (no implicit resume): {args.output}')
    args.output.mkdir(parents=True, exist_ok=True)
    barrier(world)
    logger = common_utils.create_logger(args.output / f'pilot_rank{rank}.log', rank=rank)
    selected = manifest['stages'][args.stage]
    train_set = make_dataset(config, selected['train_ids'], True, logger)
    val_set = make_dataset(config, selected['val_ids'], False, logger)
    val_loader, _ = make_loader(val_set, seed, rank, world, args.workers, False)
    checkpoint = args.init_ckpt if args.command == 'train' else args.checkpoint
    if args.command == 'evaluate':
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False).get('pilot')
        if saved and (saved['stage'] != args.stage or saved['arm'] != args.arm):
            raise ValueError('Checkpoint pilot stage/arm does not match requested evaluation')
    model, generator = init_model(args, config, train_set, checkpoint, world, logger)
    if args.command == 'evaluate':
        evaluate(model, generator, val_loader, val_set, config, args, args.output, rank, world, logger)
        if world > 1:
            torch.distributed.destroy_process_group()
        return
    accumulate = args.accumulate if args.accumulate is not None else (5 if args.stage == 'generator' else 1)
    if min(args.steps, accumulate) < 1 or world * accumulate != args.effective_batch:
        raise ValueError('Require steps>0 and world_size*accumulate==effective_batch (per-rank batch=1)')
    use_amp = args.stage == 'joint' and not args.no_amp
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=args.lr, betas=(.9, .99),
                                 weight_decay=0. if args.stage == 'generator' else .01)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp, init_scale=args.amp_scale)
    metadata = dict(stage=args.stage, arm=args.arm, teacher=ARMS[args.arm], config=config,
        manifest=str(args.manifest.resolve()), manifest_sha256=sha256(args.manifest),
        initial_checkpoint=str(checkpoint.resolve()), initial_checkpoint_sha256=sha256(checkpoint),
        seed=seed, world_size=world, effective_batch=world * accumulate, accumulate=accumulate,
        steps=args.steps, lr=args.lr, betas=[.9, .99], weight_decay=optimizer.param_groups[0]['weight_decay'],
        amp=use_amp, amp_initial_scale=args.amp_scale, torch=torch.__version__,
        trainable_parameter_names=[name for name,p in model.named_parameters() if p.requires_grad],
        trainable_parameter_count=sum(p.numel() for p in parameters),
        source_hashes={str(p):sha256(ROOT / p) for p in [
            'tools/research/supervision_pilot.py', 'diffusion_online/lidar_teacher.py',
            'diffusion_online/geometry.py',
            'pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py',
            'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py']})
    if rank == 0:
        dump(args.output / 'metadata.json', metadata)
        dump(args.output / 'manifest.json', manifest)
        dump(args.output / 'resolved_config.json', config)
        for relative in metadata['source_hashes']:
            snapshot = args.output / 'source_snapshot' / relative
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_text((ROOT / relative).read_text())
    train_loader, sampler = make_loader(train_set, seed, rank, world, args.workers, True)
    iterator, epoch = iter(train_loader), 0
    model.train()
    wrapped = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank],
        find_unused_parameters=True) if world > 1 else model
    evaluation_steps = {int(x) for x in args.eval_steps.split(',') if x}
    evaluation_steps.add(args.steps)
    if min(evaluation_steps) < 0 or max(evaluation_steps) > args.steps:
        raise ValueError('eval_steps must lie between zero and steps')
    log = (args.output / f'train_rank{rank}.jsonl').open('w')
    started, skipped, attempts = time.time(), 0, 0
    for step in range(args.steps + 1):
        if step in evaluation_steps:
            if rank == 0:
                (args.output / 'ckpt').mkdir(exist_ok=True)
                save_checkpoint(args.output / 'ckpt' / f'step_{step:04d}.pth', model,
                                args, step, optimizer, scaler, metadata)
            barrier(world)
            evaluate(model, generator, val_loader, val_set, config, args,
                     args.output / 'eval' / f'step_{step:04d}', rank, world, logger)
            model.train()
        if step == args.steps:
            break
        cached = []
        for _ in range(accumulate):
            try:
                cached.append(next(iterator))
            except StopIteration:
                epoch += 1
                sampler.epoch = epoch
                iterator = iter(train_loader)
                cached.append(next(iterator))
        # Retry the same data/random draws after AMP overflow; successful
        # update number and the warmup do not advance on a skipped attempt.
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        for retry in range(50):
            attempts += 1
            optimizer.zero_grad(set_to_none=True)
            generator.supervision_step = step
            metrics, frames, total_loss = {}, [], 0.
            for micro, raw in enumerate(cached):
                batch = copy.deepcopy(raw)
                frames.extend(str(x) for x in batch['frame_id'])
                load_data_to_gpu(batch)
                sync = wrapped.no_sync() if world > 1 and micro + 1 < accumulate else nullcontext()
                with sync:
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        output = wrapped(batch)
                        if args.stage == 'generator':
                            loss, tb = output
                        else:
                            loss, tb = output[0]['loss'].mean(), output[1]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Nonfinite loss at update {step}, rank {rank}')
                    scaler.scale(loss / accumulate).backward()
                total_loss += float(loss.detach()) / accumulate
                for key,value in tb.items():
                    if isinstance(value, (int, float)):
                        metrics[key] = metrics.get(key, 0.) + float(value) / accumulate
                del batch, output, loss
            scaler.unscale_(optimizer)
            finite = torch.tensor(int(all(torch.isfinite(p.grad).all() for p in parameters
                                          if p.grad is not None)), device='cuda')
            if world > 1:
                torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
            if not finite.item():
                if not use_amp:
                    raise FloatingPointError('Nonfinite FP32 gradients')
                skipped += 1
                scaler.update(new_scale=scaler.get_scale() / 2)
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng)
                logger.info('AMP overflow: retrying update %d with scale %g', step + 1, scaler.get_scale())
                continue
            gradients = dict(condition=grad_summary(generator.base), denoiser=grad_summary(generator.denoiser))
            norm = torch.nn.utils.clip_grad_norm_(parameters, 10., error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            row = dict(update=step + 1, attempts=attempts, epoch=epoch, frames=frames,
                loss=total_loss, metrics=metrics, gradients=gradients, grad_norm_preclip=float(norm),
                amp_scale=scaler.get_scale(), skipped_attempts=skipped, lr=args.lr,
                peak_memory_gib=torch.cuda.max_memory_allocated() / 1024 ** 3,
                elapsed_seconds=time.time() - started)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            if step == 0 or (step + 1) % args.log_interval == 0:
                logger.info('Pilot update %d/%d loss %.5f weak labels/frame %.1f effective mass/frame %.3f',
                    step + 1, args.steps, total_loss, metrics.get('diffusion_weak_matched', 0),
                    metrics.get('diffusion_weak_effective_mass', 0))
            break
        else:
            raise FloatingPointError('50 AMP retries without a successful optimizer update')
    log.close()
    if rank == 0:
        dump(args.output / 'complete.json', dict(successful_updates=args.steps, attempts=attempts,
             skipped_attempts=skipped, elapsed_seconds=time.time() - started))
    barrier(world)
    if world > 1:
        torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Write fixed train/val manifests; CPU only')
    prep.add_argument('--cfg_file', default=DEFAULT_CONFIG)
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--seed', type=int, default=20261018)
    prep.add_argument('--generator_train', type=int, default=512)
    prep.add_argument('--generator_val', type=int, default=128)
    prep.add_argument('--joint_train', type=int, default=1024)
    prep.add_argument('--joint_val', type=int, default=256)
    for command in ['train', 'evaluate']:
        child = sub.add_parser(command)
        child.add_argument('--cfg_file', default=DEFAULT_CONFIG)
        child.add_argument('--stage', choices=['generator', 'joint'], required=True)
        child.add_argument('--arm', choices=ARMS, required=True)
        child.add_argument('--manifest', type=Path, required=True)
        child.add_argument('--output', type=Path, required=True)
        child.add_argument('--workers', type=int, default=2)
        child.add_argument('--no_image_ablation', action='store_true')
        child.add_argument('--skip_ap', action='store_true', help='Smoke checks only; still saves predictions')
        child.add_argument('--local_rank', '--local-rank', type=int, default=0)
        if command == 'train':
            child.add_argument('--init_ckpt', type=Path, default=Path(DEFAULT_CHECKPOINT))
            child.add_argument('--steps', type=int, default=500)
            child.add_argument('--eval_steps', default='0,100,300,500')
            child.add_argument('--accumulate', type=int)
            child.add_argument('--effective_batch', type=int, default=5)
            child.add_argument('--lr', type=float, default=1e-4)
            child.add_argument('--no_amp', action='store_true')
            child.add_argument('--amp_scale', type=float, default=128.)
            child.add_argument('--log_interval', type=int, default=10)
        else:
            child.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'train' and (min(args.lr, args.amp_scale, args.log_interval) <= 0 or args.workers < 0):
        parser.error('lr, amp_scale and log_interval must be positive; workers must be nonnegative')
    if Path.cwd().resolve() != ROOT:
        parser.error(f'Run from repository root: {ROOT}')
    if args.command == 'prepare':
        prepare(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
