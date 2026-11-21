"""Radar-supported cross-modal consensus gate (RSC Gate).

This residual gate differs from the original HGSFusion radar occupancy gate.
No teacher or GT enters its forward; the historical parameter layout is retained.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class RadarSupportedConsensusGate(nn.Module):
    def __init__(self, channels, point_cloud_range, config):
        super().__init__()
        self.alpha = float(config.get('ALPHA', 0.25))
        self.support_floor = float(config.get('SUPPORT_FLOOR', 0.25))
        self.support_kernel = int(config.get('SUPPORT_KERNEL', 5))
        self.image_loss_weight = float(config.get('IMAGE_LOSS_WEIGHT', 0.25))
        self.warmup_epochs = float(config.get('WARMUP_EPOCHS', 2.0))
        self.transition_epochs = float(config.get('TRANSITION_EPOCHS', 3.0))
        self.log_interval = int(config.get('LOG_INTERVAL', 50))
        if not 0 <= self.alpha < 1:
            raise ValueError('RSC Gate requires 0 <= ALPHA < 1')
        if not 0 <= self.support_floor <= 1:
            raise ValueError('SUPPORT_FLOOR must be in [0, 1]')
        if self.support_kernel < 1 or self.support_kernel % 2 != 1:
            raise ValueError('SUPPORT_KERNEL must be positive and odd')
        if not math.isfinite(self.image_loss_weight) or self.image_loss_weight <= 0:
            raise ValueError('IMAGE_LOSS_WEIGHT must be finite and positive')
        if (not math.isfinite(self.warmup_epochs) or self.warmup_epochs < 0 or
                not math.isfinite(self.transition_epochs) or self.transition_epochs <= 0):
            raise ValueError('Invalid RSC Gate warmup/transition epochs')
        if self.log_interval < 1:
            raise ValueError('LOG_INTERVAL must be positive')
        bounds = torch.as_tensor(point_cloud_range, dtype=torch.float32).clone()
        if bounds.shape != (6,) or not torch.isfinite(bounds).all() or not (bounds[3:] > bounds[:3]).all():
            raise ValueError('Invalid point cloud range')
        self.register_buffer('point_cloud_range', bounds, persistent=False)
        # Saved with the checkpoint: standalone validation uses the same gate
        # as training, including checkpoints saved during the transition.
        self.register_buffer('blend', torch.tensor(0.0))
        # New head construction must not perturb later detector initialization.
        with torch.random.fork_rng(devices=[]):
            self.image_head = nn.Sequential(
                nn.Conv2d(channels, 32, 1, bias=False),
                nn.GroupNorm(8, 32), nn.SiLU(),
                nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
                nn.GroupNorm(8, 32), nn.SiLU(),
                nn.Conv2d(32, 1, 1),
            )
            # An initially undecided image head contributes no signed evidence.
            nn.init.zeros_(self.image_head[-1].weight)
            nn.init.zeros_(self.image_head[-1].bias)
        self._forward_count = 0
        self.metrics = {}

    def set_training_progress(self, completed_epochs):
        completed_epochs = float(completed_epochs)
        if not math.isfinite(completed_epochs) or completed_epochs < 0:
            raise ValueError('RSC Gate training progress must be finite and nonnegative')
        blend = (completed_epochs - self.warmup_epochs) / self.transition_epochs
        self.blend.fill_(min(1.0, max(0.0, blend)))

    @staticmethod
    def signed_consensus(radar_probability, image_probability):
        radar = 2 * radar_probability - 1
        image = 2 * image_probability - 1
        return F.relu(radar) * F.relu(image) - F.relu(-radar) * F.relu(-image)

    @torch.no_grad()
    def observation_support(self, points, reference):
        """Packed points: batch, XYZ, attributes, ..., raw flag, virtual flag.

        Only raw measurements (penultimate flag > .5) contribute. Binary
        occupancy prevents duplicates and five-frame counts amplifying support.
        Out-of-range measurements are discarded rather than clipped to edges.
        """
        if points.ndim != 2 or points.shape[1] < 6:
            raise ValueError('RSC Gate support requires packed points with source flags')
        batch_size, _, height, width = reference.shape
        # Keep coordinate arithmetic in FP32 even when image features use AMP.
        points = points.detach()
        xyz = points[:, 1:4].float()
        bounds = self.point_cloud_range
        valid = ((points[:, -2] > .5) & torch.isfinite(xyz).all(dim=1) &
                 (xyz >= bounds[:3]).all(dim=1) & (xyz < bounds[3:]).all(dim=1) &
                 (points[:, 0] >= 0) & (points[:, 0] < batch_size) &
                 (points[:, 0] == points[:, 0].floor()))
        batch = points[valid, 0].long()
        xy = (xyz[valid, :2] - bounds[:2]) / (bounds[3:5] - bounds[:2])
        x = (xy[:, 0] * width).floor().long().clamp(0, width - 1)
        y = (xy[:, 1] * height).floor().long().clamp(0, height - 1)
        occupied = torch.zeros((batch_size, 1, height, width), device=reference.device)
        occupied.view(-1).scatter_(0, (batch * height + y) * width + x, 1.)
        support = F.max_pool2d(occupied, self.support_kernel, stride=1,
                               padding=self.support_kernel // 2)
        return (self.support_floor + (1 - self.support_floor) * support).to(reference.dtype)

    def forward(self, image, radar_probability, points):
        image_probability = self.image_head(image).sigmoid()
        support = self.observation_support(points, radar_probability)
        consensus = self.signed_consensus(radar_probability, image_probability)
        residual_gate = 1 + self.alpha * support * consensus
        blend = self.blend.to(radar_probability.dtype)
        # This form reproduces the old gate exactly when blend == 0.
        gate = radar_probability + blend * (residual_gate - radar_probability)
        self.metrics = {}
        if self.training and self._forward_count % self.log_interval == 0:
            with torch.no_grad():
                self.metrics = {
                    'dsm_blend': self.blend.detach().clone(),
                    'dsm_support_mean': support.mean(),
                    'dsm_radar_positive_fraction': (radar_probability > .5).float().mean(),
                    'dsm_image_positive_fraction': (image_probability > .5).float().mean(),
                    'dsm_gate_mean': gate.detach().mean(),
                    'dsm_enhanced_fraction': (gate > 1).float().mean(),
                    'dsm_suppressed_fraction': (gate < 1).float().mean(),
                    'dsm_consensus_active_fraction': (consensus != 0).float().mean(),
                }
        if self.training:
            self._forward_count += 1
        return gate, image_probability
