"""Frame-local camera refresh from predicted clean geometry, never labels.

No trainable state is introduced. Coordinate selection is detached; resampled
features and Q/K/V projections retain gradients. Invalid proposals keep the
original context, including its image-dropout mask.
"""
import math

import torch

from diffusion_online.image_cross_attention import ImageContext


class StateImageSampler:
    def __init__(self, denoiser, features, initial_context, prior, source,
                 radar_to_cam, projection, augmentation, point_range,
                 image_size, valid_image_size, project, quality_at_uv,
                 scale_m, range_tolerance, flipped=False, max_time=.35):
        if not math.isfinite(max_time) or not 0 <= max_time <= 1:
            raise ValueError('STATE_SAMPLING.MAX_NORMALIZED_TIME must be in [0, 1]')
        self.denoiser, self.features, self.initial = denoiser, features, initial_context
        self.prior, self.source = prior.detach(), source.detach()
        self.radar_to_cam, self.projection = radar_to_cam, projection
        self.augmentation, self.point_range = augmentation, point_range
        self.image_size, self.valid_image_size = image_size, valid_image_size
        self.project, self.quality_at_uv = project, quality_at_uv
        self.scale_m, self.range_tolerance = scale_m, range_tolerance
        self.flipped, self.max_time = flipped, max_time
        self.records = {'sampling': [], 'noise': []}
        self.initial_uv, _ = project(self.prior, radar_to_cam, projection)
        if flipped:
            self.initial_uv = self.initial_uv.clone()
            self.initial_uv[:, 0] = valid_image_size[1] - 1 - self.initial_uv[:, 0]

    def eligible(self, normalized_time):
        # All-invalid initial windows include intentional camera dropout.
        return (normalized_time <= self.max_time) & self.initial.valid.any(1)

    def refresh(self, clean_residual, eligible, branch):
        if branch not in self.records:
            raise ValueError('Unknown state sampling branch')
        with torch.no_grad():
            xyz = self.prior + clean_residual.detach().float() * self.scale_m
            uv, depth = self.project(xyz, self.radar_to_cam, self.projection)
            augmented = (torch.cat((xyz, torch.ones_like(xyz[:, :1])), 1) @ self.augmentation.T)[:, :3]
            height, width = self.valid_image_size
            valid = (eligible & torch.isfinite(xyz).all(1) & torch.isfinite(uv).all(1) &
                     (depth > .1) & (uv[:, 0] >= 0) & (uv[:, 0] < width) &
                     (uv[:, 1] >= 0) & (uv[:, 1] < height) &
                     (augmented >= self.point_range[:3]).all(1) &
                     (augmented < self.point_range[3:]).all(1) &
                     ((xyz.norm(dim=1) - self.source.norm(dim=1)).abs() <= self.range_tolerance + 1e-5))
            if self.flipped:
                uv = uv.clone()
                uv[:, 0] = width - 1 - uv[:, 0]
            # Do not pass NaN/Inf/OOB coordinates to grid_sample, even for rows
            # that will later fall back. A zero upstream gradient is not enough
            # to prevent NaN gradients from an invalid sampling grid.
            safe_uv = torch.where(valid[:, None], uv, self.initial_uv).detach()
            quality = self.quality_at_uv(safe_uv).detach()
        # This call is intentionally outside no_grad(): camera features and the
        # existing projections must learn from the refreshed correspondence.
        candidate = self.denoiser.prepare_image_context(self.features, safe_uv,
            self.image_size, self.valid_image_size, quality)
        use = valid & candidate.valid.any(1)
        context = ImageContext(
            torch.where(use[:, None, None], candidate.key, self.initial.key),
            torch.where(use[:, None, None], candidate.value, self.initial.value),
            torch.where(use[:, None], candidate.valid, self.initial.valid),
            torch.where(use, candidate.quality, self.initial.quality))
        with torch.no_grad():
            self.records[branch].append((eligible.sum(), use.sum(),
                torch.where(use, (safe_uv - self.initial_uv).norm(dim=1), 0.).sum()))
        return context

    def metrics(self):
        result = {}
        for branch, records in self.records.items():
            prefix = 'diffusion_image_state_' + branch
            if records:
                values = torch.stack([torch.stack([v.float() for v in row]) for row in records]).sum(0)
                eligible, updated, shift = map(float, values)
            else:
                eligible = updated = shift = 0.
            result.update({prefix + '_calls': len(records), prefix + '_eligible': eligible,
                           prefix + '_updated': updated, prefix + '_fallback': eligible - updated,
                           prefix + '_shift_sum_px': shift,
                           prefix + '_shift_px': shift / max(updated, 1.)})
        return result
