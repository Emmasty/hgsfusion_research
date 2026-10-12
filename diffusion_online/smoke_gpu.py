"""One CUDA training step; assert detector loss reaches the online denoiser."""

from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.kitti.vod_dataset import VODDataset
from pcdet.models import build_network, model_fn_decorator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg-file', type=Path, default=ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion.yaml')
    parser.add_argument('--frame', help='pilot train frame ID to profile; defaults to the first frame')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; cannot verify detector gradient')
    cfg_from_yaml_file(str(args.cfg_file), cfg)
    dataset = VODDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=True)
    index = 0
    if args.frame is not None:
        matching = [i for i, info in enumerate(dataset.kitti_infos)
                    if info['point_cloud']['lidar_idx'] == args.frame]
        if not matching:
            parser.error(f'frame {args.frame} is not in the pilot training split')
        index = matching[0]
    batch = VODDataset.collate_batch([dataset[index]])
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset).cuda().train()
    generator = model.fusion_vfe.online_diffusion
    generator.noise_weight = 0.0
    generator.depth_weight = 0.0
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.amp.autocast():
        result = model_fn_decorator()(model, batch)
    result.loss.backward()
    grad = sum(float(p.grad.abs().sum()) for p in generator.denoiser.parameters()
               if p.grad is not None)
    print({'frame': batch['frame_id'][0], 'generated': generator.metrics['diffusion_generated'],
           'mask_supported': generator.metrics['diffusion_mask_supported'],
           'detection_loss': float(result.loss.detach()), 'detection_to_denoiser_grad': grad,
           'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2),
           'peak_reserved_gib': round(torch.cuda.max_memory_reserved() / 2**30, 2)})
    if generator.metrics['diffusion_generated'] == 0 or grad <= 0:
        raise RuntimeError('Detector loss did not reach online diffusion coordinates')


if __name__ == '__main__':
    main()
