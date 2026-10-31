"""Two real-data AMP backward passes and LiDAR-free detector inference.

This validates integration, not accuracy. It starts no training run and writes
no checkpoint. --step_optimizer permits two isolated smoke updates. The
requested device must already be free.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import torch
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils
from train_utils.optimization import build_optimizer, build_scheduler


def gradient_stats(module):
    params = [p for p in module.parameters() if p.requires_grad]
    return dict(parameters=sum(p.numel() for p in params),
        missing=sum(p.grad is None for p in params),
        finite=all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params),
        norm=float(torch.stack([p.grad.float().norm() for p in params if p.grad is not None]).norm()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', default='tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_cross_attention.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--step_optimizer', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    common_utils.set_random_seed(666)
    cfg = cfg_from_yaml_file(args.cfg_file, EasyDict())
    cfg.DATA_CONFIG.PILOT_TRAIN_FRAMES = 4
    cfg.DATA_CONFIG.PILOT_VAL_FRAMES = 4
    logger = common_utils.create_logger()
    dataset, loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=0, logger=logger, training=True)
    original_backend = cfg.DATA_CONFIG.get('ONLINE_FOREGROUND_FROM_RHGM', False)
    shared_reader = cfg.MODEL.FusionVFE.RadarBackbone.READER.get('SHARED_POINT_ENCODER', False)
    backend_validation = None
    reference_state = None
    if original_backend:
        sys.path.insert(0, str(ROOT / 'tools/research'))
        from check_diffusion_hgsfusion_backend import assert_backend_matches, BASELINE
        backend_validation = assert_backend_matches(cfg)
        # Building the original detector first also checks that adding diffusion
        # leaves all other parameter names, shapes and random initial values equal.
        rng = torch.get_rng_state()
        reference_cfg = cfg_from_yaml_file(str(BASELINE), EasyDict())
        reference = build_network(reference_cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
        reference_state = {k:v.detach().cpu().clone() for k,v in reference.state_dict().items()}
        del reference
        torch.set_rng_state(rng)
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset).cuda().train()
    # The real four-GPU entry converts this 1x1 ASPP pooling BN to SyncBN.
    # A single-GPU, batch-one graph smoke cannot estimate its batch variance.
    # Use running statistics only for that BN during this isolated check.
    pooling_bn_eval = []
    if model.fusion_vfe.ImageVFE.use_depth:
        classifier = model.fusion_vfe.ImageVFE.ffn.ddn.model.classifier
        for name, module in classifier.named_modules():
            if type(module).__name__ == 'ASPPPooling':
                for child_name, child in module.named_modules():
                    if isinstance(child, torch.nn.BatchNorm2d):
                        child.eval()
                        pooling_bn_eval.append(f'{name}.{child_name}')
    if reference_state is not None:
        state = {k:v for k,v in model.state_dict().items()
                 if not k.startswith('fusion_vfe.online_diffusion.')}
        if shared_reader:
            state = {k:v for k,v in state.items() if not k.startswith('fusion_vfe.RadarVFE.reader.')}
            reference_state = {k:v for k,v in reference_state.items()
                               if not k.startswith('fusion_vfe.RadarVFE.reader.')}
        assert state.keys() == reference_state.keys()
        assert all(v.shape == reference_state[k].shape for k,v in state.items())
        if not shared_reader:
            assert all(torch.equal(v.detach().cpu(), reference_state[k]) for k,v in state.items())
        backend_validation['original_backend_state_keys_shapes_equal'] = True
        backend_validation['original_backend_initial_values_equal'] = not shared_reader
        del reference_state, state
    generator = model.fusion_vfe.online_diffusion
    assert generator.use_image_attention
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    scheduler, _ = build_scheduler(optimizer, total_iters_each_epoch=1285,
        total_epochs=25, last_epoch=-1, optim_cfg=cfg.OPTIMIZATION)
    optimized = [p for group in optimizer.param_groups for p in group['params']]
    assert len(optimized) == len({id(p) for p in optimized})
    assert {id(p) for p in optimized} == {id(p) for p in model.parameters() if p.requires_grad}
    # Conservative fixed scale isolates graph/precision validity from early
    # full-training GradScaler adaptation.
    scaler = torch.cuda.amp.GradScaler(init_scale=128.)
    report = dict(config=args.cfg_file, amp_scale=128., weight_updates=0,
        cuda_allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
        diffusion_x0_target=generator.x0_target,
        image_depth_supervision=model.fusion_vfe.ImageVFE.use_depth,
        single_sample_pooling_bn_eval=pooling_bn_eval,
        diffusion_initialization=generator.initialization_mode,
        reference_depth_supervision=generator.reference_enabled,
        diffusion_candidate_config=generator.candidate_cfg,
        optimizer=cfg.OPTIMIZATION.OPTIMIZER,
        optimizer_coverage_complete=True, optimizer_parameters_unique=True,
        parent_parameters_in_optimizer=['denoiser.level_embedding', 'denoiser.image_gain'], train=[])
    if backend_validation is not None:
        report['backend_validation'] = backend_validation
    generated_points = []
    def retain_point_gradient(module, inputs, output):
        generated_points.clear()
        points = output['points']
        points.retain_grad()
        generated_points.append(points)
    hook = generator.register_forward_hook(retain_point_gradient) if original_backend else None
    visual_nonzero_seen = False
    for index, batch in enumerate(loader):
        load_data_to_gpu(batch)
        scheduler.step(index)
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        with torch.cuda.amp.autocast():
            result, metrics, _ = model(batch)
            loss = result['loss'].mean()
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        modules = dict(query=generator.denoiser.query_projection,
            key=generator.denoiser.key_projection, value=generator.denoiser.value_projection,
            image_projection=generator.denoiser.image_projection,
            radar_condition=generator.base.condition,
            camera_channel_reduce=model.fusion_vfe.ImageVFE.ffn.channel_reduce)
        if generator.use_point_set:
            modules['source_group_attention'] = generator.denoiser.group_attention
            assert metrics['diffusion_point_set_supervised_sources'] > 0
            assert metrics['diffusion_set_loss_weighted'] > 0
        if generator.reference_enabled:
            modules['reference_depth_head'] = generator.base.depth_head
            assert metrics['diffusion_reference_loss'] > 0
        if model.fusion_vfe.ImageVFE.use_depth:
            modules['image_depth_classifier'] = model.fusion_vfe.ImageVFE.ffn.ddn.model.classifier
            assert metrics['loss_depth'] > 0 and metrics['image_depth_valid_count'] > 0
        if original_backend:
            assert ('reader_quality_loss' in metrics) == bool(shared_reader)
            assert model.fusion_vfe.use_radar_occupancy and model.use_occupancy_loss
            assert model.fusion_vfe.image_bev_projector is None
            assert model.fusion_vfe.RadarVFE.reader.__class__.__name__ == (
                'SourceAwarePillarFeatureNet' if shared_reader else 'DynamicPillarFeatureNet')
            assert model.fusion_after_bev.__class__.__name__ == 'FusionAfterBEVSEDirect'
            assert metrics['loss_occ'] > 0
            modules['original_occupancy'] = model.fusion_vfe.radar_occupancy
            modules['original_se_fusion'] = model.fusion_after_bev
            if shared_reader:
                modules['shared_reader'] = model.fusion_vfe.RadarVFE.reader.shared_encoder
                modules['reader_quality_head'] = model.fusion_vfe.RadarVFE.reader.reliability
                if model.fusion_vfe.RadarVFE.reader.quality_target_type == 'gaussian':
                    for key in ('reader_quality_target_mean', 'reader_quality_target_mse',
                                'reader_quality_target_mae'):
                        assert key in metrics and 0 <= metrics[key] <= 1, (key, metrics)
                    assert 'reader_quality_accuracy' not in metrics
                    assert 'reader_quality_brier' not in metrics
            points = generated_points[0]
            virtual = (points[:,-2]<.5) & (points[:,-1]>.5)
            foreground = (points[:,-2]<.5) & (points[:,-1]<.5)
            assert foreground.any() and virtual.any()
            grad = points.grad[virtual,1:4]
            assert torch.isfinite(grad).all() and grad.norm() > 0
        gradients = {name:gradient_stats(module) for name,module in modules.items()}
        assert all(row['finite'] and row['missing'] == 0 for row in gradients.values()), gradients
        visual_names = {'query','key','value','image_projection'}
        available = metrics.get('diffusion_image_context_available', 0) > 0
        for name, row in gradients.items():
            # IMAGE_DROPOUT deliberately gives the image attention zero gradient.
            # Keep the configured dropout, and require nonzero gradients when available.
            if name not in visual_names or available:
                assert row['norm'] > 0, (name, row, metrics)
        visual_nonzero_seen |= all(gradients[name]['norm'] > 0 for name in visual_names)
        parent_updates = {}
        if args.step_optimizer:
            tracked = {name:getattr(generator.denoiser, name) for name in ('level_embedding', 'image_gain')}
            before = {name:p.detach().clone() for name,p in tracked.items()}
            torch.nn.utils.clip_grad_norm_(optimized, cfg.OPTIMIZATION.GRAD_NORM_CLIP)
            scaler.step(optimizer)
            parent_updates = {name:not torch.equal(before[name], p.detach()) for name,p in tracked.items()}
            if available:
                assert all(parent_updates.values()), parent_updates
            report['weight_updates'] += 1
        report['train'].append(dict(frame=str(batch['frame_id'][0]), loss=float(loss.detach()),
            parent_parameters_updated=parent_updates,
            gradients=gradients, peak_memory_mb=torch.cuda.max_memory_allocated()/2**20,
            diffusion={k:v for k,v in metrics.items() if k.startswith('diffusion_')}))
        if original_backend:
            report['train'][-1].update(loss_occ=float(metrics['loss_occ']),
                foreground_points=int(foreground.sum()), generated_points=int(virtual.sum()),
                detection_gradient_to_generated_xyz=float(grad.norm()))
            if shared_reader:
                report['train'][-1]['reader_quality'] = {
                    k:v for k,v in metrics.items() if k.startswith('reader_quality_')}
                report['quality_target_config'] = dict(
                    cfg.MODEL.FusionVFE.RadarBackbone.READER.GEOMETRY_QUALITY)
            if model.fusion_vfe.ImageVFE.use_depth:
                report['train'][-1]['image_depth'] = dict(loss=float(metrics['loss_depth']),
                    valid_count=metrics['image_depth_valid_count'],
                    valid_fraction=metrics['image_depth_valid_fraction'])
        scaler.update()
        print(f'AMP backward {index+1}: loss={float(loss.detach()):.4f}, visual_context={available}, gradients finite', flush=True)
        del result, loss, batch
        if index == 1:
            break
    assert visual_nonzero_seen, 'Smoke sampled no active visual context'
    model.zero_grad(set_to_none=True)
    if hook is not None:
        hook.remove()
        generated_points.clear()
    model.eval()
    _, val_loader, _ = build_dataloader(copy.deepcopy(cfg.DATA_CONFIG), cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=0, logger=logger, training=False)
    batch = next(iter(val_loader))
    assert all(key not in batch for key in ('diffusion_depth_map', 'diffusion_surface_points', 'diffusion_lidar_points'))
    load_data_to_gpu(batch)
    with torch.no_grad():
        predictions, _ = model(batch)
    # A fresh detector can return zero boxes: check dense outputs as well, so
    # finiteness is not asserted only over empty post-NMS tensors.
    for name in ('batch_cls_preds', 'batch_box_preds'):
        assert batch[name].numel() > 0 and torch.isfinite(batch[name]).all(), name
    assert torch.isfinite(batch['points']).all()
    assert all(torch.isfinite(item['pred_boxes']).all() and torch.isfinite(item['pred_scores']).all()
               for item in predictions)
    report['inference'] = dict(frame=str(batch['frame_id'][0]),
        privileged_fields_absent=True, boxes=len(predictions[0]['pred_boxes']), finite=True,
        dense_logits_and_boxes_finite=True,
        generated=generator.metrics['diffusion_generated'])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(f'LiDAR-free inference passed; report: {args.output}/results.json', flush=True)


if __name__ == '__main__':
    main()
