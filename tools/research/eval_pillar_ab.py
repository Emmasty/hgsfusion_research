"""Full-val fixed-weight A/B tests for source-aware pillar inputs.

baseline: unchanged trained reader.
A_real_only: zero early generated residual AND remove generated-only pillars.
B_lambda_*: preserve all coordinates and mixed-pillar features; scale only the
final reader features at generated-only coordinates. Late fusion is unchanged.
"""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import pickle
import re
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils
from pillar_inference_interventions import PillarInferenceInterventions


VARIANTS = ('baseline', 'A_real_only', 'B_lambda_0.1', 'B_lambda_0.3', 'B_lambda_0.5')
METRIC_KEYS = ('eaa_car', 'eaa_pedestrian', 'eaa_cyclist', 'eaa_map',
               'corridor_car', 'corridor_pedestrian', 'corridor_cyclist', 'corridor_map')


def cpu_predictions(predictions):
    return [{key: value.detach().cpu() for key, value in row.items()} for row in predictions]


def check_predictions(left, right):
    for a, b in zip(left, right):
        for key in ('pred_boxes', 'pred_scores', 'pred_labels'):
            torch.testing.assert_close(a[key].cpu(), b[key].cpu(), rtol=1e-5, atol=1e-5)


def parse_metrics(text):
    numbers = re.findall(r'^(?:Car|Pedestrian|Cyclist|mAP):\s*([-+\d.eE]+)', text, re.M)
    if len(numbers) != 8:
        raise ValueError(f'Expected eight VoD metrics, received {numbers}')
    return dict(zip(METRIC_KEYS, map(float, numbers)))


def compare_reference(annotations, reference_file):
    with reference_file.open('rb') as stream:
        reference = pickle.load(stream)
    if len(reference) != len(annotations):
        raise AssertionError('Original and repeated baseline frame counts differ')
    maxima = {'score': 0., 'boxes_lidar': 0.}
    for actual, expected in zip(annotations, reference):
        if str(actual['frame_id']) != str(expected['frame_id']):
            raise AssertionError('Reference frame order differs')
        np.testing.assert_array_equal(actual['name'], expected['name'])
        for key in maxima:
            if actual[key].shape != expected[key].shape:
                raise AssertionError('Repeated baseline detection counts differ')
            maxima[key] = max(maxima[key], float(np.abs(actual[key] - expected[key]).max())
                              if actual[key].size else 0.)
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-5, atol=1e-5)
    return dict(frames=len(annotations), maximum_absolute_difference=maxima,
                same_labels_counts_and_frame_order=True, reference=str(reference_file), status='passed')


def summarize_diagnostics(output, sample_count, world_size):
    records = {}
    for rank in range(world_size):
        for line in (output / f'pillars_rank{rank}.jsonl').read_text().splitlines():
            row = json.loads(line)
            records.setdefault((row['variant'], row['frame']), row)
    summary = {}
    for name in VARIANTS:
        rows = [row for (variant, _), row in records.items() if variant == name]
        if len(rows) != sample_count:
            raise AssertionError(f'{name}: only {len(rows)} unique diagnostic frames')
        keys = [key for key, value in rows[0]['reader'].items() if isinstance(value, (int, float))]
        summary[name] = dict(unique_frames=len(rows), means={key:float(np.mean(
            [row['reader'][key] for row in rows])) for key in keys})
    (output / 'pillar_summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', required=True)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--reference_predictions', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--launcher', choices=('none', 'pytorch'), default='none')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--frames', type=int, default=0)
    parser.add_argument('--skip_ap', action='store_true', help='Only for short implementation smoke checks')
    args = parser.parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    if args.frames:
        cfg.DATA_CONFIG.PILOT_VAL_FRAMES = args.frames
    distributed = args.launcher == 'pytorch'
    if distributed:
        world_size, rank = common_utils.init_dist_pytorch(18888, args.local_rank, backend='nccl')
    else:
        torch.cuda.set_device(0)
        world_size, rank = 1, 0
    torch.set_num_threads(2)
    common_utils.set_random_seed(666 + rank)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'summary.json').exists():
        raise FileExistsError('Completed results exist; choose a new output directory')
    logger = common_utils.create_logger(args.output / 'evaluation.log', rank=rank)
    dataset, loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1,
        distributed, workers=args.workers, logger=logger, training=False)
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_with_optimizer(str(args.ckpt), to_cpu=True, logger=logger)
    model.cuda().eval()
    fusion_vfe = model.fusion_vfe
    radar = fusion_vfe.RadarVFE
    if not radar.source_aware_reader or radar.real_points_only:
        raise ValueError('A/B tests require the trained source-aware reader')
    if any((fusion_vfe.use_image_sampler, fusion_vfe.use_radar_occupancy, fusion_vfe.use_fore_sampler)):
        raise ValueError('Inspect additional point-dependent samplers before sharing camera outputs')
    if list(model.module_list)[0] is not fusion_vfe:
        raise ValueError('Unexpected detector prefix')
    suffix = list(model.module_list)[1:]
    controller = PillarInferenceInterventions(radar.reader)
    late_gain = float(model.fusion_after_bev.parameters_for_attention['gain'].detach())
    metadata = dict(started_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        checkpoint=str(args.ckpt.resolve()), checkpoint_sha256=hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        config=args.cfg_file, config_sha256=hashlib.sha256(Path(args.cfg_file).read_bytes()).hexdigest(),
        frames=len(dataset), world_size=world_size, batch_per_rank=1,
        steps_eval=fusion_vfe.online_diffusion.steps_eval, precision='FP32, matching original evaluation',
        variants=VARIANTS, late_fusion='unchanged; original points and diffusion_groups preserved',
        late_attention_gain=late_gain, torch=torch.__version__, cuda=torch.version.cuda,
        A='Early residual zero; measured-only sparse coordinates; trained 10D/LayerNorm real encoder unchanged',
        B='Scale final reader features only at generated-only pillars; measured and mixed pillars unchanged',
        shared_prefix='one deterministic generation and one camera encoding per frame; radar backbone recomputed per variant')
    if rank == 0:
        (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    outputs = {name: [] for name in VARIANTS}
    diagnostic = (args.output / f'pillars_rank{rank}.jsonl').open('w')
    started = time.time()
    with torch.no_grad():
        for iteration, batch in enumerate(loader):
            load_data_to_gpu(batch)
            if 'diffusion_depth_map' in batch:
                raise AssertionError('Inference must not load privileged LiDAR targets')
            raw = dict(batch)
            ordinary = {}
            if iteration == 0:
                # Validate before retaining the camera voxel volume in the
                # shared path, avoiding overlapping image forward allocations.
                for name in VARIANTS:
                    controller.mode = name
                    predictions, _ = model(dict(raw))
                    ordinary[name] = cpu_predictions(predictions)
                    del predictions
                    torch.cuda.empty_cache()
            shared = fusion_vfe.online_diffusion(dict(raw))
            shared = fusion_vfe.ImageVFE(shared)
            if fusion_vfe.image_bev_projector is not None:
                shared = fusion_vfe.image_bev_projector(shared)
            shared.pop('voxel_features', None)
            shared.pop('frustum_features', None)
            for name in VARIANTS:
                controller.mode = name
                current = radar(dict(shared))
                for module in suffix:
                    current = module(current)
                predictions, _ = model.post_processing(current)
                if iteration == 0:
                    check_predictions(predictions, ordinary[name])
                if not all(torch.isfinite(row['pred_boxes']).all() and
                           torch.isfinite(row['pred_scores']).all() for row in predictions):
                    raise AssertionError('Nonfinite detector predictions')
                diagnostic.write(json.dumps(dict(variant=name, frame=str(batch['frame_id'][0]),
                    reader=controller.last, fusion=dict(model.fusion_after_bev.metrics))) + '\n')
                outputs[name].extend(dataset.generate_prediction_dicts(current, predictions, cfg.CLASS_NAMES))
                del current, predictions
            if iteration == 0:
                (args.output / f'forward_validation_rank{rank}.json').write_text(json.dumps(
                    dict(status='passed', variants=VARIANTS, method='Shared camera prefix equals ordinary full forward')))
                logger.info('Rank %d: all five variants match ordinary full forward', rank)
            if iteration % 20 == 0 or iteration + 1 == len(loader):
                diagnostic.flush()
                logger.info('Rank %d inference %d/%d, elapsed %.1fs', rank, iteration + 1, len(loader), time.time() - started)
            del batch, raw, shared
    diagnostic.close()
    controller.close()
    results = {}
    for name in VARIANTS:
        path = args.output / name
        path.mkdir(exist_ok=True)
        annotations = outputs[name]
        if distributed:
            annotations = common_utils.merge_results_dist(annotations, len(dataset), path / 'merge')
        if rank == 0:
            frames = [str(row['frame_id']) for row in annotations]
            if len(annotations) != len(dataset) or len(set(frames)) != len(dataset):
                raise AssertionError('Merged predictions have missing or duplicate frames')
            with (path / 'result.pkl').open('wb') as stream:
                pickle.dump(annotations, stream)
            if name == 'baseline' and args.reference_predictions and not args.frames:
                reproduction = compare_reference(annotations, args.reference_predictions)
                (args.output / 'baseline_reproduction.json').write_text(json.dumps(reproduction, indent=2))
                logger.info('Original epoch checkpoint predictions reproduced: %s', reproduction)
            if not args.skip_ap:
                logger.info('Evaluating %s on %d unique frames', name, len(annotations))
                result_str, _ = dataset.evaluation(annotations, cfg.CLASS_NAMES,
                    eval_metric=cfg.MODEL.POST_PROCESSING.EVAL_METRIC, output_path=path)
                (path / 'metrics.txt').write_text(result_str)
                metrics = parse_metrics(result_str)
                (path / 'metrics.json').write_text(json.dumps(metrics, indent=2))
                results[name] = metrics
                logger.info('PILLAR INTERVENTION %s\n%s', name, result_str)
        if distributed:
            torch.distributed.barrier()
    if rank == 0:
        diagnostics = summarize_diagnostics(args.output, len(dataset), world_size)
        if results:
            delta = {name:{key:values[key] - results['baseline'][key] for key in METRIC_KEYS}
                     for name, values in results.items()}
            summary = dict(metadata=metadata, results=results, delta_from_baseline=delta,
                           diagnostics=diagnostics, elapsed_seconds=time.time() - started)
            (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
            header = '| Test | EAA Car | Ped | Cyclist | mAP | Corridor Car | Ped | Cyclist | mAP |'
            lines = [header, '|---|' + '---:|' * 8]
            for name, values in results.items():
                lines.append('| ' + name + ' | ' + ' | '.join(f'{values[key]:.3f}' for key in METRIC_KEYS) + ' |')
            (args.output / 'summary.md').write_text('\n'.join(lines) + '\n')
        logger.info('Completed five pillar variants in %.1fs', time.time() - started)
    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
