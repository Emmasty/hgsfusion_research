"""Separate measured radar evidence from generated surface hypotheses.

Point types occupy one union of pillar coordinates, with configurable shared
or independent point encoding and separate pooling. Only the fused pillars
enter the existing spatial backbone. LiDAR-derived quality labels are optional
training-only metadata, never point features or inference inputs.
"""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from pcdet.utils.metric_utils import scalar_metrics_to_python


class SourceAwarePillarFeatureNet(nn.Module):
    REAL_FEATURES = 10
    GENERATED_FEATURES = 29
    SHARED_FEATURES = 31  # generated-layout evidence plus the original two type bits

    def __init__(self, num_filters, pillar_size, pc_range, gate_init=0.1, quality_config=None,
                 shared_point_encoder=False, generated_pooling='weighted_mean', include_foreground=False,
                 visual_residual=None, semantic_conditioning=None, online_mask_semantic=None):
        super().__init__()
        if not num_filters or not 0 < gate_init < 1:
            raise ValueError('num_filters must be nonempty and 0 < gate_init < 1')
        self.pillar_size = float(pillar_size)
        self.spatial_shape = [round((pc_range[4] - pc_range[1]) / pillar_size),
                              round((pc_range[3] - pc_range[0]) / pillar_size)]
        self.register_buffer('pc_range', torch.tensor(pc_range, dtype=torch.float32))
        self.register_buffer('xyz_scale', torch.tensor([50., 25., 3.]))
        self.register_buffer('attribute_scale', torch.tensor([20., 10., 10., 4.]))
        self.register_buffer('center_scale', torch.tensor(
            [pillar_size, pillar_size, pc_range[5] - pc_range[2]]))
        self.shared_point_encoder = bool(shared_point_encoder)
        self.generated_pooling = generated_pooling
        self.include_foreground = bool(include_foreground)
        # Sharing weights and selecting the input layout are separate choices.
        # OSPE always needs the full 31-column layout, including when its
        # measured and generated encoders have independent parameters.
        self.full_point_layout = (self.shared_point_encoder or self.include_foreground or
                                  semantic_conditioning is not None or online_mask_semantic is not None)
        if generated_pooling not in ('weighted_mean', 'weighted_max'):
            raise ValueError('GENERATED_POOLING must be weighted_mean or weighted_max')
        if self.shared_point_encoder:
            self.shared_encoder = self._encoder(self.SHARED_FEATURES, num_filters)
        elif self.full_point_layout:
            self.real_encoder = self._encoder(self.SHARED_FEATURES, num_filters)
            # Equal initialization isolates the effect of untying weights and
            # preserves the initialization/RNG of every downstream module.
            self.generated_encoder = copy.deepcopy(self.real_encoder)
        else:
            self.real_encoder = self._encoder(self.REAL_FEATURES, num_filters)
            self.generated_encoder = self._encoder(self.GENERATED_FEATURES, num_filters)
        self.out_channels = int(num_filters[-1])
        quality_config = quality_config or {}
        self.quality_enabled = bool(quality_config.get('ENABLED', False))
        # Explicit opt-in keeps historical experiment configs reproducible.
        self.quality_target_type = quality_config.get('TARGET_TYPE', 'hard')
        self.quality_target_sigma = float(quality_config.get('TARGET_SIGMA_M', 0.5))
        self.quality_threshold = float(quality_config.get('DEPTH_TOLERANCE_M', 0.5))
        self.quality_loss_weight = float(quality_config.get('LOSS_WEIGHT', 0.1))
        if self.quality_target_type not in ('hard', 'gaussian'):
            raise ValueError('Quality TARGET_TYPE must be hard or gaussian')
        if not math.isfinite(self.quality_target_sigma) or self.quality_target_sigma <= 0:
            raise ValueError('Quality TARGET_SIGMA_M must be finite and positive')
        if self.quality_threshold <= 0 or self.quality_loss_weight <= 0:
            raise ValueError('Quality depth tolerance and loss weight must be positive')
        if self.quality_enabled:
            # Independent geometry quality head. Neither its inputs nor its use
            # in detection provide a gradient shortcut into the generator/head.
            self.reliability = nn.Sequential(
                nn.Linear(self.GENERATED_FEATURES, self.out_channels), nn.ReLU(),
                nn.Linear(self.out_channels, 1))
            nn.init.zeros_(self.reliability[-1].weight)
            nn.init.zeros_(self.reliability[-1].bias)
        else:
            # Legacy detection-trained weights, without probability semantics.
            self.reliability = nn.Linear(self.out_channels, 1)
            nn.init.zeros_(self.reliability.weight)
            nn.init.zeros_(self.reliability.bias)
        self.generated_projection = nn.Linear(self.out_channels, self.out_channels, bias=False)
        self.pillar_gate = nn.Sequential(
            nn.Linear(2 * self.out_channels + 4, self.out_channels), nn.ReLU(),
            nn.Linear(self.out_channels, self.out_channels))
        nn.init.zeros_(self.pillar_gate[-1].weight)
        nn.init.constant_(self.pillar_gate[-1].bias, math.log(gate_init / (1 - gate_init)))
        self.radar_query_visual_residual = visual_residual
        if visual_residual is not None and not self.shared_point_encoder:
            raise ValueError('Radar-query residual requires the shared point encoder')
        self.ospe = semantic_conditioning
        if semantic_conditioning is not None and visual_residual is not None:
            raise ValueError('OSPE requires a disabled Reader Query module')
        self.online_mask_semantic = online_mask_semantic
        if online_mask_semantic is not None and (semantic_conditioning is not None or visual_residual is not None):
            raise ValueError('ONLINE_MASK_SEMANTIC cannot be combined with OSPE or Reader Query visual residual')
        self.ospe_loss = None
        self.metrics = {}
        self.quality_loss = None

    def get_semantic_loss(self):
        if self.ospe is None or self.ospe_loss is None:
            raise RuntimeError('OSPE loss requested without an OSPE forward')
        return self.ospe_loss

    def _quality_target(self, error):
        """Detached geometric affinity in metres (camera-Z or local XYZ set error)."""
        error = error.detach().float()
        if self.quality_target_type == 'gaussian':
            return torch.exp(-0.5 * (error / self.quality_target_sigma).square())
        return (error < self.quality_threshold).float()

    def _quality_supervision(self, logits, points_list, groups, lengths):
        """Frame-mean BCE: direct mass normalization + S1's weak count reduction.

        Missing teachers are ignored, never negatives. Continuous targets do
        not discard valid surface teachers around a binary-label boundary.
        Teacher confidence, support cap and successful-update warmup remain.
        """
        zero = logits.sum() * 0
        losses, direct_losses, weak_losses, surface_losses = [], [], [], []
        direct_count = weak_count = 0
        surface_count = 0
        positive = predicted = correct = brier = 0.
        target_sum = target_squared_error = target_absolute_error = 0.
        for frame_logits, points, meta in zip(logits.split(lengths), points_list, groups):
            direct_loss = weak_loss = surface_loss = frame_logits.sum() * 0
            if len(frame_logits):
                xyz = points[~self._measured_mask(points), :3]
                valid = (torch.isfinite(xyz).all(1) & (xyz >= self.pc_range[:3]).all(1) &
                         (xyz < self.pc_range[3:]).all(1))
                required = ('quality_direct_error', 'quality_direct_weight', 'quality_weak_error',
                            'quality_weak_weight', 'quality_weak_valid', 'quality_weak_coefficient')
                if meta is None or any(key not in meta for key in required):
                    raise ValueError('Quality training requires OnlineDiffusion.EXPORT_QUALITY_TARGETS=True')
                for key in required[:-1]:
                    if meta[key].shape != valid.shape:
                        raise ValueError(f'Misaligned generated quality metadata: {key}')
                error = meta['quality_direct_error'][valid].detach()
                weight = meta['quality_direct_weight'][valid].detach()
                observed = weight > 0
                if observed.any():
                    label = self._quality_target(error[observed])
                    selected = frame_logits[observed]
                    w = weight[observed]
                    direct_loss = (F.binary_cross_entropy_with_logits(
                        selected, label, reduction='none') * w).sum() / w.sum().clamp_min(1e-6)
                    probability = selected.detach().sigmoid()
                    direct_count += len(label)
                    # Error-within-tolerance fraction is a geometry diagnostic,
                    # not a point filter or the continuous BCE target.
                    binary_label = error[observed] < self.quality_threshold
                    positive += float(binary_label.sum())
                    predicted += float(probability.sum())
                    if self.quality_target_type == 'hard':
                        correct += float(((probability >= .5) == binary_label).sum())
                        brier += float((probability - binary_label.float()).square().sum())
                    target_sum += float(label.sum())
                    target_squared_error += float((probability - label).square().sum())
                    target_absolute_error += float((probability - label).abs().sum())
                weak_valid = meta['quality_weak_valid'][valid].detach()
                if weak_valid.any():
                    label = self._quality_target(meta['quality_weak_error'][valid][weak_valid])
                    w = meta['quality_weak_weight'][valid][weak_valid].detach()
                    weak_count += int(weak_valid.sum())
                    weak_loss = (F.binary_cross_entropy_with_logits(
                        frame_logits[weak_valid], label, reduction='none') * w).sum() / len(label)
                coefficient = float(meta['quality_weak_coefficient'])
                if 'quality_surface_valid' in meta:
                    for key in ('quality_surface_valid', 'quality_surface_error', 'quality_surface_weight',
                                'quality_surface_uncertainty'):
                        if meta[key].shape != valid.shape:
                            raise ValueError(f'Misaligned generated surface quality metadata: {key}')
                    error = meta['quality_surface_error'][valid].detach()
                    uncertainty = meta['quality_surface_uncertainty'][valid].detach()
                    surface_valid = meta['quality_surface_valid'][valid].detach()
                    if self.quality_target_type == 'hard':
                        # Legacy classifier ignores uncertain binary labels.
                        clear = ((error + 2 * uncertainty < self.quality_threshold) |
                                 (error - 2 * uncertainty >= self.quality_threshold))
                        surface_valid = surface_valid & clear
                    if surface_valid.any():
                        label = self._quality_target(error[surface_valid])
                        w = meta['quality_surface_weight'][valid][surface_valid].detach()
                        surface_count += len(label)
                        surface_loss = float(meta['quality_surface_coefficient']) * (
                            F.binary_cross_entropy_with_logits(frame_logits[surface_valid], label,
                                                              reduction='none') * w).sum() / len(label)
            else:
                coefficient = 0.
            direct_losses.append(direct_loss)
            weak_losses.append(coefficient * weak_loss)
            surface_losses.append(surface_loss)
            losses.append(direct_loss + coefficient * weak_loss + surface_loss)
        raw = torch.stack(losses).mean() if losses else zero
        self.quality_loss = self.quality_loss_weight * raw
        # Ensure every head parameter participates even on an empty DDP rank.
        self.quality_loss = self.quality_loss + sum(p.reshape(-1)[0] * 0
                                                   for p in self.reliability.parameters())
        metrics = {
            'reader_quality_loss': float(self.quality_loss.detach()),
            'reader_quality_direct_bce': float(torch.stack(direct_losses).mean().detach()) if losses else 0.,
            'reader_quality_weak_bce_weighted': float(torch.stack(weak_losses).mean().detach()) if losses else 0.,
            'reader_quality_direct_count': direct_count,
            'reader_quality_weak_count': weak_count,
            'reader_quality_surface_count': surface_count,
            'reader_quality_surface_bce_weighted': float(torch.stack(surface_losses).mean().detach()) if losses else 0.,
            'reader_quality_positive_fraction': positive / max(direct_count, 1),
            'reader_quality_observed_mean': predicted / max(direct_count, 1),
            # Unweighted direct-teacher diagnostics; losses keep teacher weights.
            'reader_quality_target_mean': target_sum / max(direct_count, 1),
            'reader_quality_target_mse': target_squared_error / max(direct_count, 1),
            'reader_quality_target_mae': target_absolute_error / max(direct_count, 1),
        }
        if self.quality_target_type == 'hard':
            metrics.update(reader_quality_accuracy=correct / max(direct_count, 1),
                           reader_quality_brier=brier / max(direct_count, 1))
        return metrics

    def get_quality_loss(self):
        if not self.quality_enabled or self.quality_loss is None:
            raise RuntimeError('Reader quality loss requested without a quality training forward')
        return self.quality_loss

    @staticmethod
    def _encoder(input_channels, filters):
        layers = []
        for output_channels in filters:
            # Per-point LayerNorm avoids mixing real/generated statistics and
            # remains defined for an empty branch or a single point per rank.
            layers.extend([nn.Linear(input_channels, output_channels, bias=False),
                           nn.LayerNorm(output_channels), nn.ReLU()])
            input_channels = output_channels
        return nn.Sequential(*layers)

    def _xy_indices(self, xyz):
        xy = torch.floor((xyz[:, :2] - self.pc_range[:2]) / self.pillar_size).long()
        # Float32 subtraction can round an in-range upper-edge point to W/H.
        height, width = self.spatial_shape
        return torch.minimum(xy.clamp_min(0), xy.new_tensor([width - 1, height - 1]))

    def _center_offsets(self, xyz):
        xy = self._xy_indices(xyz)
        centers_xy = (xy + 0.5) * self.pillar_size + self.pc_range[:2]
        center_z = ((self.pc_range[2] + self.pc_range[5]) / 2).expand(len(xyz), 1)
        return (xyz - torch.cat((centers_xy, center_z), dim=1)) / self.center_scale

    def _measured_mask(self, points):
        raw = points[:, -2] > 0.5
        foreground = (points[:, -2] <= 0.5) & (points[:, -1] <= 0.5)
        return raw | foreground if self.include_foreground else raw

    def _shared_measured_input(self, points, basic):
        """Pack measured evidence into the full point-encoder input layout.

        Raw semantic placeholders are not class predictions. Foreground copies
        carry their original eight semantic channels; neither teacher errors nor
        quality targets enter this feature vector.
        """
        features = basic.new_zeros((len(points), self.SHARED_FEATURES))
        features[:, :3] = basic[:, :3]                     # XYZ
        features[:, 3:6] = basic[:, 7:10]                 # center offset
        features[:, 11] = 1                              # measured geometry
        features[:, 12:16] = basic[:, 3:7]                # native/source attributes
        features[:, 16:18] = basic[:, 4:6]                # measured Doppler pair
        features[:, 18] = 1                              # measured, not a projection prior
        foreground = (points[:, -2] <= .5) & (points[:, -1] <= .5)
        features[foreground, 19:27] = points[foreground, 7:15]
        features[foreground, 27] = 1                     # categorical foreground evidence
        features[:, 29:31] = points[:, -2:]
        return features.clamp(-5, 5)

    def _shared_generated_input(self, features):
        """Append provenance bits for either full-layout point encoder."""
        flags = features.new_zeros((len(features), 2))
        flags[:, 1] = 1
        return torch.cat((features, flags), dim=1)

    def _frame_features(self, points, meta):
        if points.ndim != 2 or points.shape[1] != 17:
            raise ValueError('Source-aware VoD reader expects 17 point columns without batch index')
        real = self._measured_mask(points)
        virtual_xyz = points[~real, :3]
        if len(virtual_xyz):
            if meta is None or len(meta['generated_xyz']) != len(virtual_xyz):
                raise ValueError('Generated points require aligned diffusion_groups metadata')
            if not torch.equal(virtual_xyz, meta['generated_xyz']):
                raise ValueError('Generated point order differs from diffusion_groups metadata')
        valid = (torch.isfinite(points[:, :3]).all(1) &
                 (points[:, :3] >= self.pc_range[:3]).all(1) &
                 (points[:, :3] < self.pc_range[3:]).all(1))
        generated_valid = valid[~real]
        real_points = points[valid & real]
        real_features = torch.cat((real_points[:, :3] / self.xyz_scale,
                                   real_points[:, 3:7] / self.attribute_scale,
                                   self._center_offsets(real_points[:, :3])), dim=1).clamp(-5, 5)
        if self.full_point_layout:
            real_features = self._shared_measured_input(real_points, real_features)
        generated_points = points[valid & ~real]
        if not len(generated_points):
            empty = points.new_empty(0)
            return (points[valid, :3], real[valid], real_features,
                    points.new_empty((0, self.GENERATED_FEATURES)), empty, empty)
        source = meta['source_index'][generated_valid].long()
        attributes = meta['anchor_attributes'][source].float()
        geometry = meta['geometry_score'][generated_valid].float().clamp(0, 1)
        score = meta['mask_score'][generated_valid].float().clamp(0, 1)
        quality = meta['image_quality'][generated_valid].float().clamp(0, 1)
        doppler_confidence = meta['doppler_confidence'][generated_valid].float().clamp(0, 1)
        # Unknown surface RCS is never consumed as a measured zero. Anchor RCS
        # and velocities occupy explicitly source-context columns instead.
        generated_features = torch.cat((
            generated_points[:, :3] / self.xyz_scale,
            self._center_offsets(generated_points[:, :3]),
            meta['offset_xyz'][generated_valid].float() / 3,
            meta['depth_shift'][generated_valid, None].float() / 3,
            meta['prior_camera_depth'][generated_valid, None].float() / 50,
            geometry[:, None], attributes / self.attribute_scale,
            meta['doppler_estimate'][generated_valid].float() * doppler_confidence[:, None] / 10,
            doppler_confidence[:, None],
            generated_points[:, 7:15] * score[:, None],
            score[:, None], quality[:, None]), dim=1).clamp(-5, 5)
        counts = torch.bincount(source, minlength=len(meta['anchor_attributes']))
        inverse_source_count = counts[source].to(points.dtype).reciprocal()
        return (points[valid, :3], real[valid], real_features, generated_features,
                geometry, inverse_source_count)

    def encode_pillars(self, points_list, groups, visual_context=None):
        """Return differentiable features and union [batch,y,x] coordinates.

        Discrete membership uses native torch indexing. Coordinates remain in
        point features, so detection gradients also reach generated geometry.
        This method can be checked on CPU without importing spconv/CUDA ops.
        """
        if len(points_list) != len(groups):
            raise ValueError('Expected one diffusion metadata group per batch frame')
        frames = [self._frame_features(points, meta) for points, meta in zip(points_list, groups)]
        self.ospe_loss = None
        ospe_metrics = {}
        raw_input = None
        if self.ospe is not None:
            if visual_context is None:
                raise ValueError('OSPE Reader requires image/calibration context')
            if self.ospe.preserve_raw_max:
                raw_input = torch.cat([frame[2] for frame in frames])
            losses, totals = [], {}
            for b, points in enumerate(points_list):
                valid = (torch.isfinite(points[:, :3]).all(1) &
                         (points[:, :3] >= self.pc_range[:3]).all(1) &
                         (points[:, :3] < self.pc_range[3:]).all(1))
                measured = points[valid & self._measured_mask(points)]
                conditioned, loss, metrics = self.ospe(frames[b][2], measured, visual_context, b)
                frames[b] = (*frames[b][:2], conditioned, *frames[b][3:])
                losses.append(loss)
                for name, value in metrics.items():
                    totals[name] = totals.get(name, 0) + value.detach()
            self.ospe_loss = torch.stack(losses).mean()
            ospe_metrics = {'ospe_' + name: value for name, value in totals.items()}
            ospe_metrics.update(
                ospe_loss=self.ospe_loss.detach(),
                ospe_valid_fraction=totals['valid_points'] / totals['query_points'].clamp_min(1),
                ospe_current_valid_fraction=totals['current_valid_points'] / totals['current_points'].clamp_min(1),
                ospe_history_valid_fraction=totals['history_valid_points'] / totals['history_points'].clamp_min(1),
                ospe_accuracy=totals['correct_points'] / totals['supervised_points'].clamp_min(1))
        online_mask_metrics = {}
        mask_copy_index = xyz_empty = points_list[0].new_empty(0, dtype=torch.long) if points_list else torch.empty(0, dtype=torch.long)
        mask_copy_sem = mask_copy_weight = None
        if self.online_mask_semantic is not None:
            if visual_context is None:
                raise ValueError('ONLINE_MASK_SEMANTIC Reader requires diffusion mask/calibration context')
            hit_indices, hit_sems, hit_weights, totals = [], [], [], {}
            offset = 0
            for b, points in enumerate(points_list):
                valid = (torch.isfinite(points[:, :3]).all(1) &
                         (points[:, :3] >= self.pc_range[:3]).all(1) &
                         (points[:, :3] < self.pc_range[3:]).all(1))
                measured = points[valid & self._measured_mask(points)]
                hit_local, sem_8d, fg_weight, metrics = self.online_mask_semantic(measured, visual_context, b)
                if len(hit_local):
                    hit_indices.append(hit_local + offset)
                    hit_sems.append(sem_8d)
                    hit_weights.append(fg_weight)
                offset += len(frames[b][2])
                for name, value in metrics.items():
                    totals[name] = totals.get(name, 0) + value.detach()
            if hit_indices:
                mask_copy_index = torch.cat(hit_indices)
                mask_copy_sem = torch.cat(hit_sems)
                mask_copy_weight = torch.cat(hit_weights)
            online_mask_metrics = {'online_mask_' + name: value for name, value in totals.items()}
            online_mask_metrics.update(
                online_mask_valid_fraction=totals['valid_points'] / totals['query_points'].clamp_min(1),
                online_mask_hit_fraction=totals['hit_points'] / totals['valid_points'].clamp_min(1),
                online_mask_score_mean=totals['score_sum'] / totals['hit_points'].clamp_min(1))
        xyz = torch.cat([frame[0] for frame in frames])
        real_mask = torch.cat([frame[1] for frame in frames])
        real_input = torch.cat([frame[2] for frame in frames])
        generated_input = torch.cat([frame[3] for frame in frames])
        geometry = torch.cat([frame[4] for frame in frames])
        inverse_source_count = torch.cat([frame[5] for frame in frames])
        batch_index = torch.cat([torch.full((len(frame[0]),), b, device=xyz.device,
                                            dtype=torch.long) for b, frame in enumerate(frames)])
        height, width = self.spatial_shape
        xy = self._xy_indices(xyz)
        linear = (batch_index * height + xy[:, 1]) * width + xy[:, 0]
        occupied, point_to_pillar = torch.unique(linear, sorted=True, return_inverse=True)
        indices = torch.stack((occupied // (height * width), (occupied // width) % height,
                               occupied % width), dim=1).int()
        count = len(occupied)
        real_index, generated_index = point_to_pillar[real_mask], point_to_pillar[~real_mask]
        real_pool_index = real_index
        online_fg_index = xyz.new_empty(0, dtype=torch.long)
        online_fg_weight = xyz.new_empty(0)
        if self.online_mask_semantic is not None and len(mask_copy_index):
            online_fg_index = real_index[mask_copy_index]
            online_fg_weight = mask_copy_weight.to(xyz.dtype)
            if self.online_mask_semantic.dual_amax:
                copy_fields = real_input.new_zeros((len(mask_copy_index), 4))
                copy_fields[:, 0] = mask_copy_weight.to(real_input.dtype)
                copies = torch.cat((real_input[mask_copy_index, :19],
                                    mask_copy_sem.to(real_input.dtype), copy_fields), dim=1).clamp(-5, 5)
                real_input = torch.cat((real_input, copies), dim=0)
                real_pool_index = torch.cat((real_index, online_fg_index))
            else:
                real_input = real_input.clone()
                real_input[mask_copy_index, 19:27] = mask_copy_sem.to(real_input.dtype)
                real_input[mask_copy_index, 27] = mask_copy_weight.to(real_input.dtype)
                real_input = real_input.clamp(-5, 5)
        if self.shared_point_encoder:
            encoded = self.shared_encoder(torch.cat((real_input,
                self._shared_generated_input(generated_input)), dim=0))
            real_encoded, generated_encoded = encoded.split([len(real_input), len(generated_input)])
        else:
            real_encoded = self.real_encoder(real_input)
            encoder_input = (self._shared_generated_input(generated_input)
                             if self.full_point_layout else generated_input)
            generated_encoded = self.generated_encoder(encoder_input)
        if raw_input is not None:
            # Max commutes with the pillar amax. Keep a single row, index and
            # physical count per return, even when both views contribute.
            encoder = self.shared_encoder if self.shared_point_encoder else self.real_encoder
            real_encoded = torch.maximum(real_encoded, encoder(raw_input))
        visual_metrics = {}
        if self.radar_query_visual_residual is not None:
            if visual_context is None:
                raise ValueError('Radar-query Reader requires image/calibration context')
            pieces = real_encoded.split([len(frame[2]) for frame in frames])
            enhanced = []
            totals = {}
            for b, (points, features) in enumerate(zip(points_list, pieces)):
                valid = (torch.isfinite(points[:, :3]).all(1) &
                         (points[:, :3] >= self.pc_range[:3]).all(1) &
                         (points[:, :3] < self.pc_range[3:]).all(1))
                measured = points[valid & self._measured_mask(points)]
                raw_index = (measured[:, -2] > .5).nonzero(as_tuple=True)[0]
                updated = self.radar_query_visual_residual(
                    features[raw_index], measured[raw_index], visual_context, b)
                enhanced.append(features.index_copy(0, raw_index, updated))
                for key, value in self.radar_query_visual_residual.metrics.items():
                    totals[key] = totals.get(key, 0) + value
            real_encoded = torch.cat(enhanced)
            visual_metrics = {
                'rqvr_raw_points': totals['points'],
                'rqvr_valid_fraction': totals['valid_points'] / totals['points'].clamp_min(1),
                'rqvr_active_fraction': totals['active_points'] / totals['points'].clamp_min(1),
                'rqvr_gate_mean': totals['gate_sum'] / (totals['active_points'] * self.out_channels).clamp_min(1),
                'rqvr_residual_ratio': (totals['residual_squared'] / totals['base_squared'].clamp_min(1e-12)).sqrt(),
                'rqvr_gain': self.radar_query_visual_residual.gain_logit.detach().sigmoid(),
            }
        real_features = xyz.new_zeros((count, self.out_channels)).scatter_reduce(
            0, real_pool_index[:, None].expand_as(real_encoded), real_encoded,
            reduce='amax', include_self=True)
        real_count = xyz.new_zeros(count).index_add(0, real_index, xyz.new_ones(len(real_index)))
        if len(online_fg_index):
            real_count = real_count.index_add(0, online_fg_index, online_fg_weight)
        generated_count = xyz.new_zeros(count).index_add(
            0, generated_index, xyz.new_ones(len(generated_index)))
        quality_metrics = {}
        self.quality_loss = None
        if self.quality_enabled:
            logits = self.reliability(generated_input.detach()).squeeze(1)
            probability = logits.sigmoid().detach()
            confidence = probability * geometry
            if self.training:
                quality_metrics = self._quality_supervision(
                    logits, points_list, groups, [len(frame[3]) for frame in frames])
            quality_metrics['reader_quality_mean'] = probability.mean() if len(logits) else 0.
        else:
            confidence = self.reliability(generated_encoded).squeeze(1).sigmoid() * geometry
        weights = confidence * inverse_source_count
        mass = xyz.new_zeros(count).index_add(0, generated_index, weights)
        weighted_generated = generated_encoded * weights[:, None]
        if self.generated_pooling == 'weighted_max':
            generated_features = xyz.new_zeros((count, self.out_channels)).scatter_reduce(
                0, generated_index[:, None].expand_as(weighted_generated), weighted_generated,
                reduce='amax', include_self=True)
        else:
            generated_features = xyz.new_zeros((count, self.out_channels)).index_add(
                0, generated_index, weighted_generated) / mass.clamp_min(1)[:, None]
        real_present, generated_present = real_count > 0, generated_count > 0
        gate_input = torch.cat((real_features, generated_features,
                                real_present[:, None], generated_present[:, None],
                                real_count.log1p()[:, None], mass[:, None]), dim=1)
        gate = self.pillar_gate(gate_input).sigmoid()
        update = gate * self.generated_projection(generated_features)
        update = update * generated_present[:, None]
        fused = real_features + update
        with torch.no_grad():
            generated_gate = gate[generated_present]
            generated_only_gate = gate[~real_present & generated_present]
            mixed_gate = gate[real_present & generated_present]
            self.metrics = scalar_metrics_to_python({
                'pillar_real_points': real_mask.sum(),
                'pillar_generated_points': (~real_mask).sum(),
                'pillar_foreground_points': (
                    len(online_fg_index) if self.online_mask_semantic is not None else
                    sum(((p[:, -2] <= .5) & (p[:, -1] <= .5)).sum() for p in points_list)
                    if self.include_foreground else 0),
                'pillar_real_cells': real_present.sum(),
                'pillar_generated_cells': generated_present.sum(),
                'pillar_generated_only_cells': (~real_present & generated_present).sum(),
                'pillar_mixed_cells': (real_present & generated_present).sum(),
                'pillar_generated_weight_mean': confidence.mean() if len(confidence) else 0.,
                'pillar_generated_gate_mean': generated_gate.mean() if len(generated_gate) else 0.,
                'pillar_generated_update_ratio': update.norm() / real_features.norm().clamp_min(1e-6),
                'pillar_generated_gate_std': generated_gate.std(unbiased=False) if len(generated_gate) else 0.,
                'pillar_generated_only_gate_mean': generated_only_gate.mean() if len(generated_only_gate) else 0.,
                'pillar_mixed_gate_mean': mixed_gate.mean() if len(mixed_gate) else 0.,
                **quality_metrics,
                **visual_metrics,
                **ospe_metrics,
                **online_mask_metrics,
            })
        return fused, indices

    def forward(self, example):
        import spconv.pytorch as spconv

        points = example['points']
        groups = example.get('diffusion_groups', [None] * len(points))
        features, indices = self.encode_pillars(points, groups, example.get('visual_context'))
        return spconv.SparseConvTensor(features, indices, self.spatial_shape, len(points))
