"""Fixed-query raw-LiDAR supervision pilot; geometry only, not detection AP.

Stages: preflight, prepare, train, evaluate, all. Encoders come from a specified
checkpoint; new equal-shape geometry heads are independently trained. Privileged
targets live outside inputs. Production configs/checkpoints are never modified.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools/research')]
import numpy as np
import torch
from torch.nn import functional as F
from xyz_pilot_core import (GeometryDenoiser, alpha_schedule, box_contains, camera_points,
    local_teacher, measured_split, predict, project, ray_basis, select_queries)

DEFAULT_RUN = ('output/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend/'
               'diffusion_shared_reader_scratch_no_image_depth_ref_full_20261027-202003')
ARMS = ('ray_diffusion', 'xyz_diffusion', 'xyz_regression')


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def move(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, list):
        return [move(x, device) for x in value]
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    return value


def paths_and_config(args):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    metadata = json.loads((args.run / 'run_manifest.json').read_text())
    path = args.run / Path(metadata['config']).name
    config = cfg_from_yaml_file(str(path), EasyDict())
    checkpoint = args.run / f'ckpt/checkpoint_epoch_{args.epoch}.pth'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if config.MODEL.FusionVFE.ImageVFE.USE_DEPTH:
        raise ValueError('This pilot expects the current USE_DEPTH=false model')
    for rel in ('pcdet/models/backbones_3d/vfe/online_radar_diffusion.py',
                'diffusion_online/image_cross_attention.py',
                'pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/depth_ffn.py'):
        if digest(ROOT / rel) != metadata['source_sha256'][rel]:
            raise ValueError(f'Current encoder differs from checkpoint snapshot: {rel}')
    return config, path, checkpoint


def frame_ids(config, split, count):
    ids = []
    for name in config.DATA_CONFIG.INFO_PATH[split]:
        with (ROOT / config.DATA_CONFIG.DATA_PATH / name).open('rb') as stream:
            ids.extend(str(x['point_cloud']['lidar_idx']) for x in pickle.load(stream))
    ids = sorted(set(ids))
    return [ids[int(i)] for i in np.linspace(0, len(ids) - 1, min(count, len(ids))).round()]


def protocol(args):
    config, path, checkpoint = paths_and_config(args)
    train, val = frame_ids(config, 'train', args.train_frames), frame_ids(config, 'test', args.val_frames)
    if set(train) & set(val):
        raise ValueError('Training and validation frames overlap')
    manifest = dict(protocol='raw_xyz_geometry_v1', config=str(path), config_sha256=digest(path),
        checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint), train_ids=train, val_ids=val,
        seed=args.seed, split_seed=args.split_seed, teacher_radius=args.teacher_radius, patch_radius=args.patch_radius,
        image_feature_scale=args.image_feature_scale,
        support=args.support, min_support=args.min_support, max_displacement=3., range_tolerance=2.,
        holdout_fraction=.2, holdout_voxel_m=.1,
        source_sha256={name: digest(ROOT / name) for name in
            ('tools/research/xyz_supervision_pilot.py', 'tools/research/xyz_pilot_core.py',
             'tools/research/audit_surface_supervision.py', 'tools/research/audit_diffusion_supervision.py')},
        encoder_state='frozen current checkpoint radar/image encoders; new trainable Q/K/V and geometry heads',
        teacher='raw un-rasterized keyframe XYZ; local measured patches; GT object IDs used only for association',
        inference_inputs='radar/image only; fixed initial candidates and source; no teacher/object IDs',
        evaluation='fixed query IDs; withheld measured XYZ; three sampling draws are not training seeds')
    return config, checkpoint, manifest


def checked_manifest(args):
    manifest = json.loads((args.output / 'manifest.json').read_text())
    for name, expected in manifest['source_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Pilot source changed after caching: {name}; use a new output directory')
    return manifest


def load_encoders(config, checkpoint, device):
    from pcdet.models.backbones_3d.vfe.image_vfe_modules.ffn.depth_ffn import DepthFFN
    spec = importlib.util.spec_from_file_location('xyz_pilot_generator',
        ROOT / 'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generator = module.OnlineRadarDiffusion(config.MODEL.FusionVFE.OnlineDiffusion,
                                           config.DATA_CONFIG.POINT_CLOUD_RANGE)
    # All image weights load strictly from the actual run; no download/init file.
    image_cfg = deepcopy(config.MODEL.FusionVFE.ImageVFE.FFN)
    image_cfg.DDN.ARGS.pretrained_path = None
    ffn = DepthFFN(image_cfg, downsample_factor=4, use_lidar_depth=False, use_depth=False)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model_state']
    for model, prefix in ((generator, 'fusion_vfe.online_diffusion.'), (ffn, 'fusion_vfe.ImageVFE.ffn.')):
        model.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
        model.to(device).eval().requires_grad_(False)
    generator.collect_pilot_diagnostics = True
    return generator, ffn


def legacy_coverage(camera, shape, inputs, uv, prior_depth, lower, upper, model):
    from diffusion_online.surface_teacher import rasterize_depth_and_surface, local_surface_teacher
    from diffusion_online.geometry import lidar_depth_targets, normalized_match_weights
    from diffusion_online.lidar_teacher import local_depth_teacher, cap_support_mass
    h, w = shape
    p2 = inputs['p2'].cpu()
    projected = np.column_stack((camera, np.ones(len(camera)))) @ p2.numpy().T
    luv = projected[:, :2] / projected[:, 2:3]
    depth, records = rasterize_depth_and_surface(luv, camera, (h, w))
    depth, records = torch.from_numpy(depth), torch.from_numpy(records)
    uv, prior_depth, lower, upper = [v.cpu() for v in (uv, prior_depth, lower, upper)]
    target, _, consistent, pw, ids = lidar_depth_targets(depth, uv, 2, 2.)
    direct = consistent & (target - prior_depth >= lower) & (target - prior_depth <= upper)
    dw = normalized_match_weights(pw, ids, direct)
    weak = local_depth_teacher(depth, uv, prior_depth, lower, upper, 'reachable6')
    weak_valid = weak['valid'] & ~direct
    ww, _ = cap_support_mass(weak['quality'], weak['support_ids'], weak['support_weights'], weak_valid, ids[direct], dw[direct])
    eligible = ~direct & ~weak_valid
    cfg = {k.lower(): v for k, v in model.surface_cfg.items() if k not in ('ENABLED', 'WEIGHT', 'WARMUP_STEPS')}
    surface = local_surface_teacher(records, shape, uv[eligible], prior_depth[eligible], lower[eligible], upper[eligible], p2, **cfg)
    used = (weak['support_weights'] * ww[:, None]) > 0
    reserve = torch.cat((ids[direct], weak['support_ids'][used]))
    reserve_weight = torch.cat((dw[direct], (weak['support_weights'] * ww[:, None])[used]))
    sw, _ = cap_support_mass(surface['quality'], surface['support_ids'], surface['support_weights'], surface['valid'], reserve, reserve_weight)
    counts = dict(direct=int(direct.sum()), weak_positive=int((ww > 0).sum()), surface_positive=int((sw > 0).sum()))
    counts['union_positive'] = sum(counts.values())
    return counts


def prepare(args):
    from audit_surface_supervision import load_frame
    from audit_diffusion_supervision import object_ids
    from pcdet.utils.calibration_kitti import Calibration
    from pcdet.utils.object3d_kitti import get_objects_from_label
    config, checkpoint, manifest = protocol(args)
    path = args.output / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Output contains another protocol; choose a new --output')
    dump(path, manifest)
    generator, ffn = load_encoders(config, checkpoint, args.device)
    rows = []
    for split, frames in (('train', manifest['train_ids']), ('val', manifest['val_ids'])):
        for number, frame in enumerate(frames):
            cache = args.output / f'cache/{split}_{frame}.pt'
            if cache.exists():
                row = torch.load(cache, map_location='cpu', weights_only=False)
                if row['manifest_sha256'] != digest(path):
                    raise ValueError('Cache manifest mismatch')
                rows.append(row['summary'])
                continue
            batch, lidar_root, shape = load_frame(config, frame)
            batch = move(batch, args.device)
            captured = []
            sample = generator._sample
            def capture(condition, *values, **kwargs):
                captured.append(condition.detach())
                return sample(condition, *values, **kwargs)
            generator._sample = capture
            try:
                with torch.no_grad():
                    original_image = batch['images']
                    if args.image_feature_scale != 1.:
                        batch['images'] = F.interpolate(original_image, scale_factor=args.image_feature_scale,
                                                        mode='bilinear', align_corners=True)
                    batch = ffn(batch)
                    batch['images'] = original_image
                    generator(batch)
            finally:
                generator._sample = sample
            rec, meta = generator.pilot_frames[0], batch['diffusion_groups'][0]
            inside = rec['inside']
            # Metadata is filtered by inside; diagnostics retain original identity.
            ray = meta['ray_direction']
            baseline = rec['generated_xyz_original'][inside]
            prior = baseline - ray * rec['shift'][inside, None]
            pc = prior.new_tensor(config.DATA_CONFIG.POINT_CLOUD_RANGE)
            keep = ((prior >= pc[:3]) & (prior < pc[3:])).all(1)
            features = torch.cat((captured[0][inside], prior / 50,
                meta['anchor_attributes'][meta['source_index']] / prior.new_tensor([20, 10, 10, 4]),
                (prior - rec['source_xyz'][inside]) / 3,
                meta['mask_score'][:, None], meta['image_quality'][:, None]), 1)
            inputs = dict(condition=features[keep], prior=prior[keep], baseline=baseline[keep],
                source=rec['source_xyz'][inside][keep], basis=ray_basis(ray[keep]),
                ray_limits=torch.stack((rec['lower'][inside], rec['upper'][inside]), -1)[keep] * ray[keep].norm(dim=1, keepdim=True),
                query_id=inside.nonzero().flatten()[keep], source_index=meta['source_index'][keep],
                r2c=batch['trans_lidar_to_cam'][0], p2=batch['trans_cam_to_img'][0],
                image_shape=prior.new_tensor(shape), pc_range=pc,
                image_features=[f[0].half() for f in batch['features']])
            inputs = move(inputs, 'cpu')
            if not len(inputs['prior']):
                raise ValueError(f'No valid initial candidates: {frame}')
            # Privileged data starts here, after generation and all model inputs.
            lidar_calibration = Calibration(lidar_root / 'calib' / f'{frame}.txt')
            raw = np.fromfile(lidar_root / 'velodyne' / f'{frame}.bin', np.float32).reshape(-1, 4)[:, :3]
            camera = lidar_calibration.lidar_to_rect(raw)
            luv, depth = lidar_calibration.lidar_to_img(raw)
            r2c = inputs['r2c'].numpy()
            cloud = (camera - r2c[:3, 3]) @ r2c[:3, :3]
            h, w = shape
            visible = (np.isfinite(cloud).all(1) & np.isfinite(luv).all(1) & (depth > .1) &
                (luv[:, 0] >= 0) & (luv[:, 0] < w) & (luv[:, 1] >= 0) & (luv[:, 1] < h) &
                (cloud >= pc.cpu().numpy()[:3]).all(1) & (cloud < pc.cpu().numpy()[3:]).all(1))
            cloud, camera = cloud[visible], camera[visible]
            objects = [o for o in get_objects_from_label(ROOT / config.DATA_CONFIG.DATA_PATH / 'training/label_2' / f'{frame}.txt')
                       if o.cls_type in ('Car', 'Pedestrian', 'Cyclist')]
            source_object = object_ids(camera_points(inputs['source'], inputs).numpy(), objects)
            prior_object = object_ids(camera_points(inputs['prior'], inputs).numpy(), objects)
            query_object = np.where(source_object >= 0, source_object, prior_object)
            conflict = (source_object >= 0) & (prior_object >= 0) & (source_object != prior_object)
            query_object[conflict] = -2  # Ambiguous association, not background.
            cloud_object = object_ids(camera, objects)
            held = measured_split(cloud, args.split_seed + int(frame))
            kwargs = dict(radius=args.teacher_radius, patch_radius=args.patch_radius, support_count=args.support)
            teacher = local_teacher(inputs['prior'].numpy(), inputs['source'].numpy(), cloud[~held],
                                    query_object, cloud_object[~held], min_support=args.min_support, **kwargs)
            reference = local_teacher(inputs['prior'].numpy(), inputs['source'].numpy(), cloud[held],
                                      query_object, cloud_object[held], min_support=1, **kwargs)
            classes = np.array([{'Car': 1, 'Pedestrian': 2, 'Cyclist': 3}[objects[obj].cls_type]
                                if obj >= 0 else 0 for obj in query_object], np.int64)
            boxes = np.zeros((len(query_object), 7), np.float32)
            for obj_index, obj in enumerate(objects):
                boxes[query_object == obj_index] = np.r_[obj.loc, obj.l, obj.w, obj.h, obj.ry]
            legacy = legacy_coverage(camera[~held], shape, inputs, rec['uv'][inside][keep],
                rec['prior_depth'][inside][keep], rec['lower'][inside][keep], rec['upper'][inside][keep], generator)
            summary = dict(split=split, frame=frame, queries=len(prior[keep]), original_generated=int(inside.sum()),
                raw_lidar=len(cloud), support_lidar=int((~held).sum()), reference_lidar=int(held.sum()),
                xyz_positive=int((teacher['valid'] & (teacher['weight'] > 0)).sum()),
                reference_queries=int(reference['valid'].sum()), ambiguous_queries=int(conflict.sum()), legacy=legacy)
            delta = reference['support'] - inputs['prior'][:, None]
            perpendicular = delta - (delta * inputs['basis'][:, None, :, 0]).sum(-1, keepdim=True) * inputs['basis'][:, None, :, 0]
            floor = perpendicular.norm(dim=-1).masked_fill(reference['mixture'] <= 0, float('inf')).min(1).values
            summary['unbounded_ray_nn_lower_bound_m'] = float(floor[reference['valid']].mean()) if reference['valid'].any() else None
            payload = dict(inputs=inputs, teacher=teacher, reference=reference,
                labels=dict(association_class=torch.from_numpy(classes), query_object=torch.from_numpy(query_object),
                            association_box=torch.from_numpy(boxes)),
                summary=summary, manifest_sha256=digest(path))
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, cache)
            rows.append(summary)
            if number == 0 or (number + 1) % 16 == 0 or number + 1 == len(frames):
                print('prepare', split, number + 1, '/', len(frames), summary, flush=True)
    dump(args.output / 'coverage.json', dict(frames=rows, cohort='fixed before any new model prediction',
        note='Legacy and XYZ teachers use the same 80% measured support; XYZ also uses training-only object associations.'))


def train(args):
    manifest = checked_manifest(args)
    first = torch.load(args.output / f"cache/train_{manifest['train_ids'][0]}.pt", map_location='cpu', weights_only=False)
    channels = first['inputs']['condition'].shape[1]
    image_channels = tuple(f.shape[0] for f in first['inputs']['image_features'])
    training = dict(steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed, scale=args.scale,
                    channels=channels, image_channels=image_channels, manifest_sha256=digest(args.output / 'manifest.json'))
    if (args.output / 'training.json').exists() and json.loads((args.output / 'training.json').read_text()) != json.loads(json.dumps(training)):
        raise ValueError('Training settings changed; choose a new output directory')
    dump(args.output / 'training.json', training)
    states, logs = {}, []
    # Small caches stay on CPU; at most one frame pyramid is on the accelerator.
    rows = [torch.load(args.output / f'cache/train_{f}.pt', map_location='cpu', weights_only=False) for f in manifest['train_ids']]
    usable = [row for row in rows if bool((row['teacher']['valid'] & (row['teacher']['weight'] > 0)).any())]
    if not usable:
        raise ValueError('No positive XYZ training support')
    for arm in ARMS:
        torch.manual_seed(args.seed)
        model = GeometryDenoiser(channels, image_channels).to(args.device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        rng = torch.Generator(device=args.device).manual_seed(args.seed + 17)
        frame_rng = np.random.default_rng(args.seed + 19)
        alpha = alpha_schedule(args.device)
        for step in range(1, args.steps + 1):
            row = move(usable[int(frame_rng.integers(len(usable)))], args.device)
            labels = row['teacher']
            valid = (labels['valid'] & (labels['weight'] > 0)).nonzero().flatten()
            index = valid[torch.randint(len(valid), (args.batch,), generator=rng, device=args.device)]
            inputs = select_queries(row['inputs'], index)
            mixture = labels['mixture'][index]
            chosen = torch.multinomial(mixture, 1, generator=rng).squeeze(1)
            target = labels['support'][index, chosen]
            delta = target - inputs['prior']
            clean = torch.bmm(inputs['basis'].transpose(1, 2), delta[:, :, None]).squeeze(-1) / args.scale
            if arm == 'ray_diffusion':
                clean[:, 1:] = 0
                # Closest feasible ray projection of the SAME measured XYZ target.
                clean[:, 0] = torch.maximum(torch.minimum(clean[:, 0], inputs['ray_limits'][:, 1] / args.scale),
                                            inputs['ray_limits'][:, 0] / args.scale)
            time = torch.randint(100, (len(index),), generator=rng, device=args.device)
            noise = torch.randn(clean.shape, generator=rng, device=args.device)
            if arm == 'ray_diffusion':
                noise[:, 1:] = 0
            a = alpha[time, None]
            state = a.sqrt() * clean + (1 - a).sqrt() * noise
            if arm == 'xyz_regression':
                estimate = model(torch.zeros_like(state), time.new_zeros(len(time)).float(), inputs, scale=args.scale)
                raw = F.smooth_l1_loss(estimate, clean, beta=.25, reduction='none').mean(1)
            else:
                epsilon = model(state, time.float() / 99, inputs, scale=args.scale)
                dimensions = 1 if arm == 'ray_diffusion' else 3
                noise_loss = (epsilon[:, :dimensions] - noise[:, :dimensions]).square().mean(1)
                reconstruction = (state - (1 - a).sqrt() * epsilon) / a.sqrt()
                geometry = F.smooth_l1_loss(reconstruction[:, :dimensions], clean[:, :dimensions], beta=.25, reduction='none').mean(1)
                raw = noise_loss + .1 * a[:, 0] * geometry
            weight = labels['weight'][index]
            loss = (raw * weight).sum() / weight.sum().clamp_min(1e-8)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{arm}: nonfinite loss at {step}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            if not torch.isfinite(grad):
                raise FloatingPointError(f'{arm}: nonfinite gradients at {step}')
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == args.steps:
                log = dict(arm=arm, step=step, loss=float(loss.detach()), grad=float(grad))
                logs.append(log)
                print(log, flush=True)
        states[arm] = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(dict(training=training, states=states), args.output / 'pilot_models.pt')
    dump(args.output / 'train_log.json', logs)


def stats(values):
    values = np.asarray(values, float)
    return dict(count=len(values), mean=float(values.mean()) if len(values) else None,
                median=float(np.median(values)) if len(values) else None,
                p95=float(np.quantile(values, .95)) if len(values) else None)


def evaluate(args):
    manifest = checked_manifest(args)
    checkpoint = torch.load(args.output / 'pilot_models.pt', map_location='cpu', weights_only=False)
    training = checkpoint['training']
    if training['manifest_sha256'] != digest(args.output / 'manifest.json'):
        raise ValueError('Pilot checkpoint/cache mismatch')
    if set(checkpoint['states']) != set(ARMS):
        raise ValueError('Some pilot arms have not finished training')
    models = {}
    for arm in ARMS:
        model = GeometryDenoiser(training['channels'], training['image_channels']).to(args.device).eval()
        model.load_state_dict(checkpoint['states'][arm], strict=True)
        models[arm] = model
    reports, predictions, frame_lengths = {}, {}, []
    for arm in ('baseline', *ARMS):
        draws = range(args.draws) if 'diffusion' in arm else range(1)
        for draw in draws:
            packed, points, frame_rows, coverage_distances = [], [], [], []
            for frame in manifest['val_ids']:
                row = move(torch.load(args.output / f'cache/val_{frame}.pt', map_location='cpu', weights_only=False), args.device)
                inputs, reference = row['inputs'], row['reference']
                output, fraction = predict(models.get(arm), inputs, arm,
                    seed=training['seed'] + 1009 * int(frame) + draw,
                    steps=args.sample_steps, scale=training['scale'])
                if not torch.isfinite(output).all() or len(output) != len(inputs['prior']):
                    raise FloatingPointError('Prediction lost or corrupted fixed queries')
                distances = (output[:, None] - reference['support']).norm(dim=-1)
                nearest = distances.masked_fill(reference['mixture'] <= 0, float('inf')).min(1).values
                plane = ((output - reference['center']) * reference['normal']).sum(1).abs()
                delta = output - inputs['prior']
                local = torch.bmm(inputs['basis'].transpose(1, 2), delta[:, :, None]).squeeze(-1)
                associated_class = row['labels']['association_class']
                uv, _ = project(output, inputs)
                original_uv, _ = project(inputs['prior'], inputs)
                inside_box = box_contains(camera_points(output, inputs), row['labels']['association_box'])
                values = torch.stack((reference['valid'].float(), nearest,
                    reference['plane_valid'].float(), plane, local[:, 0].abs(),
                    local[:, 1:].norm(dim=1), fraction, associated_class.float(),
                    (uv - original_uv).norm(dim=1), inside_box.float(), delta.norm(dim=1)), -1).cpu().numpy()
                # Unknown labels use zero placeholders, with explicit validity masks.
                values[~values[:, 0].astype(bool), 1] = 0
                values[~values[:, 2].astype(bool), 3] = 0
                packed.append(values)
                output_numpy = output.cpu().numpy()
                points.append(output_numpy)
                group = np.column_stack((inputs['source_index'].cpu().numpy(), row['labels']['query_object'].cpu().numpy()))
                support, mixture = reference['support'].cpu().numpy(), reference['mixture'].cpu().numpy()
                for source, obj in np.unique(group[values[:, 0] > 0], axis=0):
                    use = (group[:, 0] == source) & (group[:, 1] == obj)
                    cloud = np.unique(support[use][mixture[use] > 0], axis=0)
                    coverage_distances.append(float(np.linalg.norm(cloud[:, None] - output_numpy[use][None], axis=-1).min(1).mean()))
                mask = values[:, 0] > 0
                car = mask & (values[:, 7] == 1)
                frame_rows.append(dict(frame=frame, queries=len(output),
                    nearest_m=float(values[mask, 1].mean()) if mask.any() else None,
                    car_nearest_m=float(values[car, 1].mean()) if car.any() else None,
                    full_step_fraction=float((fraction == 1).float().mean())))
                if arm == 'baseline':
                    frame_lengths.append(len(output))
            values = np.concatenate(packed)
            key = f'{arm}_draw{draw}'
            valid = values[:, 0] > 0
            reports[key] = dict(queries=len(values), fixed_reference_queries=int(valid.sum()),
                nearest_measured_m=stats(values[valid, 1]),
                plane_distance_m=stats(values[values[:, 2] > 0, 3]),
                radial_movement_m=stats(values[:, 4]), lateral_movement_m=stats(values[:, 5]),
                full_step_fraction=float((values[:, 6] == 1).mean()),
                fallback_fraction=float((values[:, 6] == 0).mean()),
                by_association_class={str(c): stats(values[valid & (values[:, 7] == c), 1]) for c in range(4)},
                support_to_generated_m=stats(coverage_distances),
                uv_drift_px=stats(values[:, 8]),
                associated_foreground_outside_box_fraction=float((values[values[:, 7] > 0, 9] < .5).mean()) if (values[:, 7] > 0).any() else None,
                movement_m=stats(values[:, 10]),
                frames=frame_rows)
            predictions[key] = np.concatenate(points)
            predictions[key + '_metrics'] = values
            print(key, reports[key]['nearest_measured_m'], flush=True)
    baseline = reports['baseline_draw0']
    paired, paired_ray = {}, {}
    rng = np.random.default_rng(1028)
    def paired_metrics(reference, report):
        output = {}
        for metric in ('nearest_m', 'car_nearest_m'):
            delta = np.array([b[metric] - a[metric] for a, b in zip(reference['frames'], report['frames'])
                              if a[metric] is not None and b[metric] is not None])
            bootstrap = np.mean(rng.choice(delta, (2000, len(delta)), replace=True), 1) if len(delta) else np.array([])
            output[metric] = dict(paired_frames=len(delta), frame_mean_delta_m=float(delta.mean()) if len(delta) else None,
                frame_bootstrap_95_ci_m=np.quantile(bootstrap, [.025, .975]).tolist() if len(delta) else None)
        return output
    for key, report in reports.items():
        paired[key] = paired_metrics(baseline, report)
        draw = int(key.rsplit('draw', 1)[1])
        paired_ray[key] = paired_metrics(reports[f'ray_diffusion_draw{draw}'], report)
    dump(args.output / 'results.json', dict(arms=reports, paired_vs_baseline=paired, paired_vs_new_ray=paired_ray,
        sample_steps=args.sample_steps, draws=args.draws, training_seeds=1, detection_ap_evaluated=False,
        caveats=['Geometry-only pilot; encoders frozen, Q/K/V and geometry heads trainable.',
            'Raw XYZ supervision uses training-only GT object association; background is also sampled.',
            '20% voxel-grouped LiDAR held out from teacher construction; validation frames disjoint from head training.',
            'Nearest-measured distance is not a true pointwise XYZ correspondence error.',
            'Missing references are unknown. All methods predict the identical fixed candidate cohort.',
            'Ray arm learns projections of the same XYZ targets and cannot fit transverse components.',
            'Sampling draws are not independent training seeds. No full-training benefit is claimed.']))
    np.savez_compressed(args.output / 'predictions.npz', **predictions,
                        frame_ids=np.array(manifest['val_ids']), frame_lengths=np.array(frame_lengths))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('preflight', 'prepare', 'train', 'evaluate', 'all'))
    p.add_argument('--run', type=Path, default=Path(DEFAULT_RUN))
    p.add_argument('--epoch', type=int, default=20)
    p.add_argument('--output', type=Path, default=Path('output/test/1028/xyz_supervision_pilot'))
    p.add_argument('--train-frames', type=int, default=256)
    p.add_argument('--val-frames', type=int, default=64)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--scale', type=float, default=2.)
    p.add_argument('--image-feature-scale', type=float, default=1.,
                   help='1 for research; <1 only for a cheap CPU entry smoke, recorded in manifest')
    p.add_argument('--teacher-radius', type=float, default=1.5)
    p.add_argument('--patch-radius', type=float, default=.6)
    p.add_argument('--support', type=int, default=32)
    p.add_argument('--min-support', type=int, default=3)
    p.add_argument('--draws', type=int, default=3)
    p.add_argument('--sample-steps', type=int, default=8)
    p.add_argument('--seed', type=int, default=1028)
    p.add_argument('--split-seed', type=int, default=1028, help='Keep measurement holdout fixed across training seeds')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if min(args.train_frames, args.val_frames, args.steps, args.batch, args.draws, args.support,
           args.min_support, args.scale, args.teacher_radius, args.patch_radius, args.lr) <= 0:
        p.error('Counts, radii, learning rate and scale must be positive')
    if args.min_support > args.support or not 2 <= args.sample_steps <= 100:
        p.error('Require min-support <= support and 2 <= sample-steps <= 100')
    if not 0 < args.image_feature_scale <= 1:
        p.error('Require 0 < image-feature-scale <= 1')
    os.chdir(ROOT)
    args.run, args.output = args.run.resolve(), args.output.resolve()
    torch.set_num_threads(2)
    if args.stage == 'preflight':
        _, _, manifest = protocol(args)
        print(json.dumps(manifest, indent=2), flush=True)
        return
    if args.stage in ('prepare', 'all'):
        prepare(args)
    if args.stage in ('train', 'all'):
        train(args)
    if args.stage in ('evaluate', 'all'):
        evaluate(args)


if __name__ == '__main__':
    main()
