"""Online 2D instance-mask semantic conditioning for measured radar points.

Projects measured radar points onto the already-loaded 2D Swin-L instance
maps (`diffusion_mask_class_map` and `diffusion_mask_score_map`) without
reading any offline RHGM point-cloud caches.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class OnlineMaskSemanticConditioning(nn.Module):
    def __init__(self, config):
        super().__init__()
        min_score = config.get('MIN_SCORE', 0.3)
        use_soft_score = config.get('USE_SOFT_SCORE', True)
        dual_amax = config.get('DUAL_AMAX', True)
        sweep_mode = config.get('SWEEP_MODE', 'all')
        time_epsilon = config.get('CURRENT_TIME_EPS', 1e-6)
        if (isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or
                not math.isfinite(min_score) or not 0.0 <= float(min_score) <= 1.0):
            raise ValueError('ONLINE_MASK_SEMANTIC MIN_SCORE must be in [0, 1]')
        if not isinstance(use_soft_score, bool):
            raise ValueError('ONLINE_MASK_SEMANTIC USE_SOFT_SCORE must be boolean')
        if not isinstance(dual_amax, bool):
            raise ValueError('ONLINE_MASK_SEMANTIC DUAL_AMAX must be boolean')
        if sweep_mode not in ('all', 'current'):
            raise ValueError('ONLINE_MASK_SEMANTIC SWEEP_MODE must be all or current')
        if (isinstance(time_epsilon, bool) or not isinstance(time_epsilon, (int, float)) or
                not math.isfinite(time_epsilon) or float(time_epsilon) <= 0.0):
            raise ValueError('ONLINE_MASK_SEMANTIC CURRENT_TIME_EPS must be finite and positive')
        self.min_score = float(min_score)
        self.use_soft_score = use_soft_score
        self.dual_amax = dual_amax
        self.sweep_mode = sweep_mode
        self.time_epsilon = float(time_epsilon)

    @torch.no_grad()
    def forward(self, points, batch, batch_index):
        """Return matched measured indices, 8D semantic vectors, and foreground weights."""
        if points.ndim != 2 or points.shape[1] != 17:
            raise ValueError('ONLINE_MASK_SEMANTIC requires 17-column measured VoD points')
        required = ('diffusion_mask_class_map', 'diffusion_mask_score_map',
                    'lidar_aug_matrix', 'trans_lidar_to_cam', 'trans_cam_to_img')
        for key in required:
            if key not in batch:
                raise ValueError(f'ONLINE_MASK_SEMANTIC requires {key} in batch context')

        zero = points.new_zeros((), dtype=torch.float32)
        metrics = {
            'query_points': zero.clone(),
            'valid_points': zero.clone(),
            'hit_points': zero.clone(),
            'score_sum': zero.clone(),
        }
        empty_idx = points.new_empty(0, dtype=torch.long)
        empty_sem = points.new_empty((0, 8), dtype=torch.float32)
        empty_weight = points.new_empty(0, dtype=torch.float32)

        raw = (points[:, -2] > .5) & torch.isfinite(points[:, 6])
        query_mask = raw if self.sweep_mode == 'all' else (raw & (points[:, 6].abs() < self.time_epsilon))
        query_idx = query_mask.nonzero(as_tuple=True)[0]
        metrics['query_points'] = zero + len(query_idx)
        if not len(query_idx):
            return empty_idx, empty_sem, empty_weight, metrics

        scores_map = batch['diffusion_mask_score_map'][batch_index]
        classes_map = batch['diffusion_mask_class_map'][batch_index]
        height, width = scores_map.shape
        if classes_map.shape != (height, width) or min(height, width) <= 0:
            raise ValueError('Misaligned diffusion_mask_score_map and diffusion_mask_class_map')

        # Project augmented 3D radar XYZ back to the unflipped original camera frame
        # matching OnlineRadarDiffusion.project so flip_x aligns automatically.
        xyz = points[query_idx, :3].detach().float()
        homogeneous = torch.cat((xyz, torch.ones_like(xyz[:, :1])), dim=1)
        original = homogeneous @ torch.linalg.inv(batch['lidar_aug_matrix'][batch_index].float()).T
        camera = original @ batch['trans_lidar_to_cam'][batch_index].float().T
        projected = camera @ batch['trans_cam_to_img'][batch_index].float().T
        depth = camera[:, 2]
        uv = projected[:, :2] / depth[:, None].clamp_min(1e-4)
        px = uv.round().long()
        in_image = (torch.isfinite(uv).all(1) & (depth > 0.1) &
                    (px[:, 0] >= 0) & (px[:, 0] < width) &
                    (px[:, 1] >= 0) & (px[:, 1] < height))
        metrics['valid_points'] = zero + int(in_image.sum())
        if not bool(in_image.any()):
            return empty_idx, empty_sem, empty_weight, metrics

        valid_pos = in_image.nonzero(as_tuple=True)[0]
        py = px[valid_pos, 1]
        px_x = px[valid_pos, 0]
        raw_scores = scores_map[py, px_x]
        score = (raw_scores.float() / 255.0).clamp(0.0, 1.0)
        cls = classes_map[py, px_x].round().long()
        hit_sub = (cls > 0) & (cls <= 8) & (score >= self.min_score)
        if not bool(hit_sub.any()):
            return empty_idx, empty_sem, empty_weight, metrics

        hit_idx = query_idx[valid_pos[hit_sub]]
        hit_cls = cls[hit_sub]
        hit_score = score[hit_sub]
        one_hot = F.one_hot(hit_cls - 1, num_classes=8).float()
        if self.use_soft_score:
            sem_8d = one_hot * hit_score[:, None]
            fg_weight = hit_score
        else:
            sem_8d = one_hot
            fg_weight = torch.ones_like(hit_score)
        metrics['hit_points'] = zero + len(hit_idx)
        metrics['score_sum'] = hit_score.sum()
        return hit_idx, sem_8d, fg_weight, metrics
