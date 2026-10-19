"""Sparse, source-aware camera/radar fusion around measured radar anchors.

Only real radar anchors and their online diffusion hypotheses participate in
cross-view attention. The camera BEV retains an independent dense path.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FusionAfterBEVAnchorGroups(nn.Module):
    def __init__(self, model_cfg, num_bev_features, image_in_channels,
                 image_out_channels, radar_in_channels, radar_out_channels,
                 **kwargs):
        super().__init__()
        if isinstance(image_in_channels, (list, tuple)):
            image_in_channels = sum(image_in_channels)
        self.num_bev_features = int(num_bev_features)
        self.feature_name = model_cfg.get('OUTPUT_FEATURE', 'spatial_features_2d')
        self.image_sample_channels = int(model_cfg.get('IMAGE_SAMPLE_CHANNELS', 64))
        self.image_feature_level = int(model_cfg.get('IMAGE_FEATURE_LEVEL', 0))
        self.hidden_dim = int(model_cfg.get('HIDDEN_DIM', 64))
        self.max_generated = int(model_cfg.get('MAX_GENERATED_PER_ANCHOR', 4))
        self.source_context = bool(model_cfg.get('USE_SOURCE_CONTEXT', False))
        self.normalize_source_mass = bool(model_cfg.get('NORMALIZE_SOURCE_MASS', False))
        self.bilinear_scatter = bool(model_cfg.get('BILINEAR_SCATTER', False))
        self.retain_radar_path = bool(model_cfg.get('RETAIN_RADAR_PATH', False))
        self.log_diagnostics = bool(model_cfg.get('LOG_DIAGNOSTICS', False))
        self.metrics = {}
        self._attention_diagnostics = []
        self.register_buffer('point_range', torch.tensor(model_cfg.POINT_CLOUD_RANGE,
                                                          dtype=torch.float32))

        def local_path(channels):
            return nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
                nn.Conv2d(channels, self.num_bev_features, 1, bias=False),
            )

        self.image_path = local_path(image_in_channels)
        self.radar_path = local_path(radar_in_channels)
        self.image_gate = nn.Conv2d(image_in_channels, 1, 1, bias=False)
        self.radar_gate = nn.Conv2d(radar_in_channels, 1, 1)
        nn.init.zeros_(self.image_gate.weight)
        nn.init.zeros_(self.radar_gate.weight)
        nn.init.zeros_(self.radar_gate.bias)

        # With USE_SOURCE_CONTEXT and a real-only radar backbone, radar-native
        # measurements enter through the measured source token. Candidate
        # velocities below are explicitly marked minimum-norm estimates.
        self.real_encoder = nn.Sequential(
            nn.Linear(radar_in_channels + 4, self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.generated_encoder = nn.Sequential(
            nn.Linear(radar_in_channels + self.image_sample_channels + 7 +
                      (self.hidden_dim + 3 if self.source_context else 0),
                      self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.query = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.key = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.real_value = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.generated_value = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.update = nn.Linear(self.hidden_dim, self.num_bev_features,
                                bias=not self.normalize_source_mass)
        self.confidence = nn.Linear(self.hidden_dim, 1)
        nn.init.zeros_(self.confidence.weight)
        nn.init.zeros_(self.confidence.bias)
        # The one-cycle optimizer visits leaf modules; a ParameterDict ensures
        # that this gain is actually optimized.
        self.parameters_for_attention = nn.ParameterDict({
            'gain': nn.Parameter(torch.tensor(float(model_cfg.get('ATTENTION_GAIN_INIT', 0.1))))
        })
        self.output_norm = nn.BatchNorm2d(self.num_bev_features)
        self.output_act = nn.ReLU(inplace=True)

    def _bev_indices(self, xyz, height, width):
        pc = self.point_range
        x = torch.floor((xyz[:, 0] - pc[0]) * width / (pc[3] - pc[0])).long()
        y = torch.floor((xyz[:, 1] - pc[1]) * height / (pc[4] - pc[1])).long()
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        return x, y, valid

    def _sample_bev(self, feature, xyz):
        pc = self.point_range
        x = 2 * (xyz[:, 0] - pc[0]) / (pc[3] - pc[0]) - 1
        y = 2 * (xyz[:, 1] - pc[1]) / (pc[4] - pc[1]) - 1
        grid = torch.stack((x, y), dim=-1).reshape(1, -1, 1, 2)
        return F.grid_sample(feature, grid, mode='bilinear', align_corners=False,
                             padding_mode='zeros')[0, :, :, 0].T

    @staticmethod
    def _sample_image(feature, uv, image_height, image_width):
        grid = torch.stack((2 * uv[:, 0] / max(image_width - 1, 1) - 1,
                            2 * uv[:, 1] / max(image_height - 1, 1) - 1),
                           dim=-1).reshape(1, -1, 1, 2)
        return F.grid_sample(feature, grid, mode='bilinear', align_corners=True,
                             padding_mode='zeros')[0, :, :, 0].T

    def _real_presence(self, points, batch_size, height, width):
        real = points[points[:, -2] > 0.5]
        present = points.new_zeros(batch_size * height * width)
        if len(real):
            x, y, valid = self._bev_indices(real[:, 1:4], height, width)
            index = real[valid, 0].long() * height * width + y[valid] * width + x[valid]
            present.index_fill_(0, index, 1)
        present = present.reshape(batch_size, 1, height, width)
        return F.max_pool2d(present, kernel_size=5, stride=1, padding=2)

    def _group_updates(self, meta, radar, image_feature, image_height, image_width):
        source = meta['source_index'].long()
        num_anchors = len(meta['anchor_xyz'])
        num_generated = len(source)
        if num_generated == 0:
            return []
        if source.min() < 0 or source.max() >= num_anchors:
            raise ValueError('Diffusion source index outside the real anchor array')

        real_bev = self._sample_bev(radar, meta['anchor_xyz'])
        generated_bev = self._sample_bev(radar, meta['generated_xyz'])
        image_at_generated = self._sample_image(
            image_feature, meta['image_uv'], image_height, image_width)
        if self.source_context:
            image_at_generated = image_at_generated * meta['image_quality'][:, None]
        attributes = meta['anchor_attributes'] / real_bev.new_tensor([20, 10, 10, 4])
        real_token = self.real_encoder(torch.cat((real_bev, attributes), dim=1))
        geometry = torch.cat((
            meta['offset_xyz'] / 3,
            meta['depth_shift'][:, None] / 3,
            meta['mask_score'][:, None],
            meta['image_quality'][:, None],
            meta['geometry_score'][:, None],
        ), dim=1)
        generated_inputs = [generated_bev, image_at_generated, geometry]
        if self.source_context:
            generated_inputs.extend((real_token[source], meta['doppler_estimate'] / 10,
                                     meta['doppler_confidence'][:, None]))
        generated_token = self.generated_encoder(torch.cat(generated_inputs, dim=1))
        confidence = torch.sigmoid(self.confidence(generated_token).squeeze(1))
        confidence = confidence * meta['geometry_score'].clamp(1e-4, 1)

        counts = torch.bincount(source, minlength=num_anchors)
        starts = counts.cumsum(0) - counts
        if (source[1:] < source[:-1]).any():
            raise ValueError('Diffusion candidates must remain grouped by source index')
        slot = torch.arange(num_generated, device=source.device) - starts[source]
        if int(slot.max()) >= self.max_generated:
            raise ValueError('MAX_GENERATED_PER_ANCHOR is below SAMPLES_PER_ANCHOR')
        flat_slot = source * self.max_generated + slot
        keys = generated_token.new_zeros(num_anchors * self.max_generated,
                                         self.hidden_dim).index_add(0, flat_slot, generated_token)
        keys = keys.reshape(num_anchors, self.max_generated, self.hidden_dim)
        values = self.generated_value(generated_token)
        padded_values = values.new_zeros(num_anchors * self.max_generated,
                                         self.hidden_dim).index_add(0, flat_slot, values)
        padded_values = padded_values.reshape(num_anchors, self.max_generated,
                                               self.hidden_dim)
        valid = torch.zeros(num_anchors * self.max_generated, device=source.device,
                            dtype=torch.bool)
        valid[flat_slot] = True
        valid = valid.reshape(num_anchors, self.max_generated)

        query = self.query(real_token)
        logits = (query[:, None] * self.key(keys)).sum(-1) / math.sqrt(self.hidden_dim)
        confidence_padded = confidence.new_zeros(num_anchors * self.max_generated)
        confidence_padded.index_copy_(0, flat_slot, confidence)
        logits = logits + confidence_padded.reshape(num_anchors, self.max_generated).clamp_min(1e-4).log()
        if self.normalize_source_mass:
            # A repeated identical hypothesis must not gain extra influence
            # over the real option merely by increasing the sampling budget.
            logits = logits - counts.clamp_min(1).to(logits.dtype).log()[:, None]
        logits = logits.masked_fill(~valid, -1e4)
        # The measured return is always an available attention option.
        weights = torch.cat((logits.new_zeros(num_anchors, 1), logits), dim=1).softmax(dim=1)
        if self.log_diagnostics:
            has_candidates = counts > 0
            self._attention_diagnostics.append((weights[has_candidates, 0].detach(),
                                                 confidence.detach()))
        measured = self.real_value(real_token)
        group = (weights[:, :1] * measured +
                 (weights[:, 1:, None] * padded_values).sum(dim=1))
        group_update = self.update(group - measured)
        if self.normalize_source_mass:
            # Split a source's residual between its anchor and candidate
            # positions. Confidence has already entered the attention logits.
            point_update = self.update(values - measured[source])
            return [(meta['anchor_xyz'], 0.5 * group_update, (counts > 0).to(group_update.dtype)),
                    (meta['generated_xyz'], 0.5 * point_update, weights[source, slot + 1])]
        point_update = self.update(values) * weights[source, slot + 1, None]
        return [(meta['anchor_xyz'], group_update, (counts > 0).to(group_update.dtype)),
                (meta['generated_xyz'], point_update, confidence)]

    def _scatter_updates(self, groups, radar_bev, image_feature, image_height, image_width):
        batch_size, _, height, width = radar_bev.shape
        flat = radar_bev.new_zeros(batch_size * height * width, self.num_bev_features)
        mass = radar_bev.new_zeros(batch_size * height * width, 1)
        for batch_index, meta in enumerate(groups):
            if meta is None:
                continue
            updates = self._group_updates(meta, radar_bev[batch_index:batch_index + 1],
                                          image_feature[batch_index:batch_index + 1],
                                          image_height, image_width)
            for xyz, feature, weight in updates:
                if self.bilinear_scatter:
                    pc = self.point_range
                    px = (xyz[:, 0] - pc[0]) * width / (pc[3] - pc[0]) - 0.5
                    py = (xyz[:, 1] - pc[1]) * height / (pc[4] - pc[1]) - 0.5
                    x0, y0 = px.floor(), py.floor()
                    fx, fy = px - x0, py - y0
                    inside = ((xyz[:, :2] >= pc[:2]) & (xyz[:, :2] < pc[3:5])).all(1)
                    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
                        x, y = x0.long() + dx, y0.long() + dy
                        valid = inside & (x >= 0) & (x < width) & (y >= 0) & (y < height)
                        spatial_weight = ((fx if dx else 1 - fx) *
                                          (fy if dy else 1 - fy))
                        w = weight[valid] * spatial_weight[valid]
                        index = batch_index * height * width + y[valid] * width + x[valid]
                        flat = flat.index_add(0, index, feature[valid] * w[:, None])
                        mass = mass.index_add(0, index, w[:, None])
                    continue
                x, y, valid = self._bev_indices(xyz, height, width)
                flat_index = batch_index * height * width + y[valid] * width + x[valid]
                flat = flat.index_add(0, flat_index, feature[valid] * weight[valid, None])
                mass = mass.index_add(0, flat_index, weight[valid, None])
        return (flat / mass.clamp_min(1)).reshape(batch_size, height, width,
                                                  self.num_bev_features).permute(0, 3, 1, 2)

    def forward(self, batch_dict):
        self._attention_diagnostics = []
        self.metrics = {}
        with torch.cuda.amp.autocast(enabled=False):
            image = batch_dict['spatial_features'].float()
            radar = batch_dict['pillar_features_scattered'].float()
            if image.shape[-2:] != radar.shape[-2:]:
                image = F.interpolate(image, size=radar.shape[-2:], mode='bilinear',
                                      align_corners=False)
            features = batch_dict['features']
            image_feature = (features[self.image_feature_level] if isinstance(features, (list, tuple))
                             else features).float()
            if image_feature.shape[1] != self.image_sample_channels:
                raise ValueError('IMAGE_SAMPLE_CHANNELS does not match the camera feature map')
            image_height, image_width = batch_dict['images'].shape[-2:]
            groups = batch_dict['diffusion_groups']
            if len(groups) != radar.shape[0]:
                raise ValueError('Diffusion group count differs from batch size')

            presence = self._real_presence(batch_dict['points'], radar.shape[0],
                                           radar.shape[-2], radar.shape[-1])
            radar_gate = torch.sigmoid(self.image_gate(image) + self.radar_gate(radar))
            if self.retain_radar_path:
                # Radar localization survives adverse imagery. Camera semantics
                # retain a dense path, including regions without measured returns.
                base = self.radar_path(radar) + (1 - radar_gate) * self.image_path(image)
            else:
                radar_gate = radar_gate * (0.05 + 0.95 * presence)
                base = ((1 - radar_gate) * self.image_path(image) +
                        radar_gate * self.radar_path(radar))
            sparse_update = self._scatter_updates(groups, radar, image_feature,
                                                  image_height, image_width)
            gain = self.parameters_for_attention['gain']
            batch_dict[self.feature_name] = self.output_act(
                self.output_norm(base + gain * sparse_update))
            if self.log_diagnostics:
                self.metrics['fusion_attention_gain'] = float(gain.detach())
                self.metrics['fusion_sparse_to_base_norm'] = float(
                    (gain.detach() * sparse_update.detach()).norm() /
                    base.detach().norm().clamp_min(1e-6))
                if self._attention_diagnostics:
                    self.metrics['fusion_real_attention_mean'] = float(torch.cat(
                        [entry[0] for entry in self._attention_diagnostics]).mean())
                    self.metrics['fusion_generated_confidence_mean'] = float(torch.cat(
                        [entry[1] for entry in self._attention_diagnostics]).mean())
        return batch_dict
