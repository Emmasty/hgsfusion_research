"""Online radar-anchored diffusion for the VoD fusion detector.

The condition encoder can train from scratch on directly supervised LiDAR
residuals. Legacy pilot initialization remains available for prior ablations.
LiDAR teachers (depth maps or raw XYZ patches) are training-only inputs.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from pcdet.utils.metric_utils import scalar_metrics_to_python

from diffusion_test.radar_prior_model import BaseDepthModel
from diffusion_debug01.oned_model import DepthDenoiser, DepthSchedule, SCALE_M
from diffusion_online.geometry import (
    camera_rays, ray_shift_bounds, lidar_depth_targets, normalized_match_weights,
    project_doppler_context, select_image_supported_rays,
)
from diffusion_online.lidar_teacher import local_depth_teacher, cap_support_mass
from diffusion_online.surface_teacher import local_surface_teacher
from diffusion_online.image_cross_attention import LocalImageDepthDenoiser
from diffusion_online.point_set_diffusion import (
    LocalImagePointSetDenoiser, group_candidates, sample_point_set, constrain_generated_points,
    predict_point_set_noise,
)
from diffusion_online.state_image_sampling import StateImageSampler
from diffusion_online.point_set_teacher import local_lidar_point_sets, point_set_geometry_loss


class OnlineRadarDiffusion(nn.Module):
    def __init__(self, config, point_cloud_range):
        super().__init__()
        checkpoint_path = config.get('CHECKPOINT')
        self.initialization_mode = config.get(
            'INITIALIZATION', 'checkpoint' if checkpoint_path else 'random')
        self.train_condition_encoder = bool(config.get('TRAIN_CONDITION_ENCODER', False))
        self.x0_target = config.get('X0_TARGET', 'proxy')
        self.use_point_set = self.x0_target == 'lidar_local_xyz_set'
        self.point_set_cfg = config.get('LOCAL_POINT_SET', {})
        self.xyz_scale_m = float(self.point_set_cfg.get('SCALE_M', 2.0))
        self.set_weight = float(self.point_set_cfg.get('SET_WEIGHT', 0.1))
        if (not math.isfinite(self.xyz_scale_m) or self.xyz_scale_m <= 0 or
                not math.isfinite(self.set_weight) or self.set_weight <= 0):
            raise ValueError('Local point-set scale and loss weight must be finite and positive')
        if self.use_point_set and self.initialization_mode != 'random':
            raise ValueError('Local XYZ point-set diffusion requires random initialization')
        checkpoint = None
        if self.initialization_mode == 'checkpoint':
            if not checkpoint_path:
                raise ValueError('Checkpoint initialization requires OnlineDiffusion.CHECKPOINT')
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if checkpoint.get('method') != 'radar_prior_1d_proxy_diffusion_v1':
                raise ValueError('ONLINE_DIFFUSION.CHECKPOINT must be the 1D pilot checkpoint')
            if config.get('CANDIDATE_CONFIG') is not None:
                raise ValueError('Checkpoint initialization uses its saved candidate_config')
            self.candidate_cfg = dict(checkpoint['candidate_config'])
        elif self.initialization_mode == 'random':
            if checkpoint_path:
                raise ValueError('Random initialization must not specify a diffusion CHECKPOINT')
            if not self.train_condition_encoder or self.x0_target not in ('lidar_depth_residual', 'lidar_local_xyz_set'):
                raise ValueError('Random initialization requires trainable conditions and LiDAR x0')
            candidate = config.get('CANDIDATE_CONFIG', {})
            required = ('SEED', 'SIGMA_RANGE_M', 'SIGMA_AZ_DEG', 'SIGMA_EL_DEG', 'PATCH_SIZE')
            if any(key not in candidate for key in required):
                raise ValueError('Random initialization requires explicit CANDIDATE_CONFIG: ' +
                                 ', '.join(required))
            self.candidate_cfg = dict(seed=int(candidate['SEED']),
                sigma_range=float(candidate['SIGMA_RANGE_M']), sigma_az_deg=float(candidate['SIGMA_AZ_DEG']),
                sigma_el_deg=float(candidate['SIGMA_EL_DEG']), patch_size=int(candidate['PATCH_SIZE']))
        else:
            raise ValueError('OnlineDiffusion.INITIALIZATION must be random or checkpoint')
        if (self.candidate_cfg['seed'] < 0 or self.candidate_cfg['patch_size'] < 1 or
                self.candidate_cfg['patch_size'] % 2 != 1 or any(
                    not math.isfinite(self.candidate_cfg[key]) or self.candidate_cfg[key] < 0
                    for key in ('sigma_range', 'sigma_az_deg', 'sigma_el_deg'))):
            raise ValueError('Invalid candidate seed, patch size or perturbation standard deviations')
        self.base = BaseDepthModel()
        if checkpoint is not None:
            self.base.load_state_dict(checkpoint['base_state'])
        self.base.requires_grad_(self.train_condition_encoder)
        self.denoiser = DepthDenoiser()
        if checkpoint is not None:
            self.denoiser.load_state_dict(checkpoint['denoiser'])
        attention_config = config.get('IMAGE_CROSS_ATTENTION', {})
        self.use_image_attention = bool(attention_config.get('ENABLED', False))
        self.state_image_cfg = attention_config.get('STATE_SAMPLING', {})
        self.use_state_image_sampling = bool(self.state_image_cfg.get('ENABLED', False))
        self.state_image_max_time = float(self.state_image_cfg.get('MAX_NORMALIZED_TIME', .35))
        if self.use_state_image_sampling and (not self.use_point_set or not self.use_image_attention):
            raise ValueError('STATE_SAMPLING requires local XYZ point sets and image cross-attention')
        if not math.isfinite(self.state_image_max_time) or not 0 <= self.state_image_max_time <= 1:
            raise ValueError('STATE_SAMPLING.MAX_NORMALIZED_TIME must be in [0, 1]')
        if self.use_point_set and not self.use_image_attention:
            raise ValueError('Local point-set diffusion requires IMAGE_CROSS_ATTENTION.ENABLED=True')
        if self.use_image_attention:
            denoiser_class = LocalImagePointSetDenoiser if self.use_point_set else LocalImageDepthDenoiser
            denoiser = denoiser_class(
                image_channels=attention_config.get('IMAGE_CHANNELS', [64, 64, 64, 64]),
                hidden_dim=int(attention_config.get('HIDDEN_DIM', 64)),
                num_heads=int(attention_config.get('NUM_HEADS', 4)),
                window_size=int(attention_config.get('WINDOW_SIZE', 3)),
                gain_init=float(attention_config.get('GAIN_INIT', 0.1)))
            if checkpoint is not None:
                denoiser.net.load_state_dict(self.denoiser.net.state_dict())
            self.denoiser = denoiser
            # Camera information enters exclusively through spatial K/V in this
            # variant. Keep the old patch encoder for legacy checkpoint layout.
            self.base.image_encoder.requires_grad_(False)
        self.schedule = DepthSchedule()
        self.samples_per_anchor = int(config.get('SAMPLES_PER_ANCHOR', 4))
        self.max_anchors = int(config.get('MAX_ANCHORS', 256))
        anchor_cfg = config.get('ANCHOR_SELECTION', {})
        fg_enabled = anchor_cfg.get('ENABLED', False)
        fg_quota_ratio = anchor_cfg.get('FG_QUOTA_RATIO', 0.75)
        fg_min_score = anchor_cfg.get('MIN_MASK_SCORE', 0.3)
        fg_bev_dedup = anchor_cfg.get('BEV_DEDUP_CELL_M', 0.0)
        if not isinstance(fg_enabled, bool):
            raise ValueError('ANCHOR_SELECTION ENABLED must be boolean')
        if (isinstance(fg_quota_ratio, bool) or not isinstance(fg_quota_ratio, (int, float)) or
                not math.isfinite(fg_quota_ratio) or not 0.0 <= float(fg_quota_ratio) <= 1.0):
            raise ValueError('ANCHOR_SELECTION FG_QUOTA_RATIO must be in [0, 1]')
        if (isinstance(fg_min_score, bool) or not isinstance(fg_min_score, (int, float)) or
                not math.isfinite(fg_min_score) or not 0.0 <= float(fg_min_score) <= 1.0):
            raise ValueError('ANCHOR_SELECTION MIN_MASK_SCORE must be in [0, 1]')
        if (isinstance(fg_bev_dedup, bool) or not isinstance(fg_bev_dedup, (int, float)) or
                not math.isfinite(fg_bev_dedup) or float(fg_bev_dedup) < 0.0):
            raise ValueError('ANCHOR_SELECTION BEV_DEDUP_CELL_M must be finite and nonnegative')
        self.fg_anchor_priority = fg_enabled
        self.fg_quota_ratio = float(fg_quota_ratio)
        self.fg_min_mask_score = float(fg_min_score)
        self.fg_bev_dedup_m = float(fg_bev_dedup)
        if 'STEPS' in config:
            if 'STEPS_TRAIN' in config or 'STEPS_EVAL' in config:
                raise ValueError('Use shared STEPS or legacy STEPS_TRAIN/STEPS_EVAL, not both')
            self.steps_train = self.steps_eval = int(config['STEPS'])
        else:
            # Preserve historical experiment configs, including their 4/8 schedules.
            self.steps_train = int(config.get('STEPS_TRAIN', 4))
            self.steps_eval = int(config.get('STEPS_EVAL', 8))
        self.max_residual_m = float(config.get('MAX_RESIDUAL_M', 3.0))
        self.pixel_radius = int(config.get('LIDAR_PIXEL_RADIUS', 2))
        self.depth_weight = float(config.get('DEPTH_WEIGHT', 0.1))
        self.depth_loss_beta = float(config.get('DEPTH_LOSS_BETA', 1.0))
        reference_cfg = config.get('REFERENCE_DEPTH_SUPERVISION', {})
        self.reference_enabled = bool(reference_cfg.get('ENABLED', False))
        self.reference_weight = float(reference_cfg.get('WEIGHT', 0.1))
        self.reference_beta = float(reference_cfg.get('BETA', 0.5))
        if (not math.isfinite(self.reference_weight) or self.reference_weight <= 0 or
                not math.isfinite(self.reference_beta) or self.reference_beta <= 0):
            raise ValueError('Reference depth weight and beta must be finite and positive')
        if self.reference_enabled and (not self.train_condition_encoder or
                                       self.x0_target != 'lidar_depth_residual'):
            raise ValueError('Reference depth supervision requires trainable conditions and LiDAR x0')
        self.export_quality_targets = bool(config.get('EXPORT_QUALITY_TARGETS', False))
        self.noise_weight = float(config.get('NOISE_WEIGHT', 0.1))
        self.image_dropout = float(config.get('IMAGE_DROPOUT', 0.15))
        self.ray_constraints = bool(config.get('RAY_CONSTRAINTS', False))
        self.range_tolerance = float(config.get('RADAR_RANGE_TOLERANCE_M', 2.0))
        self.max_depth_spread = float(config.get('LIDAR_MAX_DEPTH_SPREAD_M', 2.0))
        self.proposal_factor = int(config.get('RAY_PROPOSAL_FACTOR', 1))
        self.ray_image_weight = float(config.get('RAY_IMAGE_WEIGHT', 0.25))
        self.attribute_mode = config.get('VIRTUAL_ATTRIBUTE_MODE', 'inherit')
        self.doppler_max_angle = float(config.get('DOPPLER_MAX_ANGLE_DEG', 10.0))
        self.doppler_prior_confidence = float(config.get('DOPPLER_PRIOR_CONFIDENCE', 0.25))
        self.weak_teacher = config.get('WEAK_TEACHER', 'none')
        self.weak_weight = float(config.get('WEAK_WEIGHT', 0.25))
        self.weak_warmup = int(config.get('WEAK_WARMUP_STEPS', 100))
        self.surface_cfg = config.get('SURFACE_SUPERVISION', {})
        self.surface_enabled = bool(self.surface_cfg.get('ENABLED', False))
        self.surface_weight = float(self.surface_cfg.get('WEIGHT', 0.025))
        self.surface_warmup = int(self.surface_cfg.get('WARMUP_STEPS', 500))
        self.isolate_pilot_rng = bool(config.get('PILOT_RNG_ISOLATION', False))
        self.pilot_seed = int(config.get('PILOT_SEED', 20261018))
        self.supervision_step = 0
        # Diagnostics are opt-in, detached and never condition the network.
        self.collect_pilot_diagnostics = False
        self.pilot_disable_image_condition = False
        self.pilot_frames = []
        if self.weak_teacher not in ('none', 'reachable6', 'gaussian'):
            raise ValueError('WEAK_TEACHER must be none, reachable6 or gaussian')
        if self.surface_enabled and (self.x0_target != 'lidar_depth_residual' or self.weak_teacher != 'reachable6'):
            raise ValueError('Surface supervision augments lidar_depth_residual + reachable6 S1 only')
        if self.surface_weight <= 0 or self.surface_warmup < 0:
            raise ValueError('Surface weight must be positive and warmup nonnegative')
        if self.surface_enabled and self.depth_weight <= 0:
            raise ValueError('Surface quality weighting requires positive DEPTH_WEIGHT')
        if self.weak_weight < 0 or self.weak_warmup < 0:
            raise ValueError('Weak supervision weight/warmup must be nonnegative')
        if self.depth_loss_beta <= 0:
            raise ValueError('DEPTH_LOSS_BETA must be positive (geometry distance in metres)')
        if self.export_quality_targets and self.x0_target not in ('lidar_depth_residual', 'lidar_local_xyz_set'):
            raise ValueError('Quality targets require LiDAR depth or local XYZ point-set supervision')
        if self.weak_teacher != 'none' and self.x0_target != 'lidar_depth_residual':
            raise ValueError('Weak LiDAR teachers require lidar_depth_residual')
        if self.x0_target not in ('proxy', 'lidar_depth_residual', 'lidar_local_xyz_set'):
            raise ValueError('X0_TARGET must be proxy, lidar_depth_residual or lidar_local_xyz_set')
        if self.use_image_attention and self.x0_target not in ('lidar_depth_residual', 'lidar_local_xyz_set'):
            raise ValueError('Image cross-attention requires lidar_depth_residual supervision')
        if self.train_condition_encoder and self.x0_target not in ('lidar_depth_residual', 'lidar_local_xyz_set'):
            raise ValueError('TRAIN_CONDITION_ENCODER requires X0_TARGET=lidar_depth_residual '
                             'so the proxy teacher target stays fixed in legacy experiments')
        if self.attribute_mode not in ('inherit', 'source_context'):
            raise ValueError('VIRTUAL_ATTRIBUTE_MODE must be inherit or source_context')
        if self.use_point_set and (self.ray_constraints or self.reference_enabled or
                                   self.surface_enabled or self.weak_teacher != 'none' or self.depth_weight != 0):
            raise ValueError('Local point-set mode replaces ray, reference-depth and S1/surface teachers; disable them')
        if self.use_point_set and not 2 <= self.samples_per_anchor <= 6:
            raise ValueError('Local point-set mode requires 2..6 SAMPLES_PER_ANCHOR')
        self.use_offline_masks = config.get('USE_OFFLINE_MASKS', True)
        if not self.use_offline_masks and (
                not self.use_point_set or self.proposal_factor != 1 or self.fg_anchor_priority):
            raise ValueError('Mask-free generation requires local XYZ, one proposal per slot '
                             'and no offline mask anchor ranking')
        if (min(self.samples_per_anchor, self.max_anchors, self.proposal_factor) < 1 or
                min(self.max_residual_m, self.range_tolerance, self.max_depth_spread) <= 0 or
                self.pixel_radius < 0 or min(self.steps_train, self.steps_eval) < 2 or
                max(self.steps_train, self.steps_eval) > len(self.schedule.alpha_bar)):
            raise ValueError('Invalid online diffusion budget, bounds, matching radius or steps')
        if not (0 <= self.ray_image_weight <= 1 and 0 <= self.doppler_prior_confidence <= 1
                and 0 < self.doppler_max_angle <= 90):
            raise ValueError('Invalid ray image weight or Doppler approximation bounds')
        self.register_buffer('point_range', torch.tensor(point_cloud_range, dtype=torch.float32))
        self.register_buffer('raw_scale', torch.tensor([50, 25, 3, 20, 10, 10, 4], dtype=torch.float32))
        self.loss = None
        self.metrics = {}
        self._frame_metrics = {}

    def train(self, mode=True):
        super().train(mode)
        if not self.train_condition_encoder:
            self.base.eval()
        return self

    def _pilot_rng(self, batch_dict, batch_index, stream, device):
        if not (self.training and self.isolate_pilot_rng):
            return None
        seed = batch_dict.get('pilot_rng_seed')
        seed = int(seed[batch_index]) if seed is not None else self.pilot_seed + self.supervision_step
        frame = int(batch_dict['frame_id'][batch_index])
        return torch.Generator(device=device).manual_seed(
            (seed * 1000003 + frame * 97 + stream * 1000000007) % (2 ** 63 - 1))

    def _reference_depth_loss(self, prior_depth, reference_shift, target, valid, weight,
                              source, coefficient=1., mass_normalized=False):
        """Supervise the unclipped reference head; no denoiser/sample in this loss.

        Reuse exactly the geometry teacher's valid queries and support weights.
        Direct reduction divides by support mass; S1/surface divide by query
        count so low-confidence labels keep their original attenuation.
        """
        if not self.reference_enabled:
            return prior_depth.sum() * 0
        if reference_shift is None:
            raise ValueError('Reference supervision requires the reference head output')
        raw = reference_shift.float().sum() * 0
        w = weight[valid].detach().float()
        positive = w > 0
        mae = 0.
        if valid.any():
            prediction = prior_depth[valid].detach().float() + reference_shift[valid].float()
            teacher = target[valid].detach().float()
            errors = F.smooth_l1_loss(prediction, teacher, beta=self.reference_beta, reduction='none')
            denominator = w.sum().clamp_min(1e-6) if mass_normalized else int(valid.sum())
            raw = (errors * w).sum() / denominator
            if positive.any():
                mae = float(((prediction.detach() - teacher).abs() * w).sum() / w.sum())
        loss = self.reference_weight * coefficient * raw
        self._frame_metrics.update({
            f'diffusion_reference_{source}_loss_raw': float(raw.detach()),
            f'diffusion_reference_{source}_loss_weighted': float(loss.detach()),
            f'diffusion_reference_{source}_mae_m': mae,
            f'diffusion_reference_{source}_count': int(positive.sum()),
        })
        return loss

    def _weak_losses(self, depth_map, uv, prior_depth, lower, upper, inside,
                     direct, direct_ids, direct_weight, condition, shift, rng, generated_meta=None,
                     support_context=None, image_context=None, reference_shift=None):
        zero = shift.sum() * 0
        if self.weak_teacher == 'none':
            return zero
        teacher = local_depth_teacher(depth_map, uv, prior_depth, lower, upper,
                                      method=self.weak_teacher)
        valid = teacher['valid'] & inside & ~direct
        weight, stats = cap_support_mass(teacher['quality'], teacher['support_ids'],
            teacher['support_weights'], valid, direct_ids[direct], direct_weight[direct])
        if support_context is not None:
            support_context.update(valid=valid, weight=weight, ids=teacher['support_ids'],
                                   mixture=teacher['support_weights'])
        count = int(valid.sum())
        coefficient = self.weak_weight * (min(1., self.supervision_step / self.weak_warmup)
                                         if self.weak_warmup else 1.)
        if self.export_quality_targets and generated_meta is not None:
            generated_meta.update({
                'quality_weak_error': (prior_depth + shift - teacher['target']).abs()[inside].detach(),
                'quality_weak_weight': weight[inside].detach(),
                'quality_weak_valid': valid[inside].detach(),
                'quality_weak_coefficient': coefficient,
            })
        noise_loss, depth_loss = zero, zero
        if count:
            x0 = (teacher['target'][valid] - prior_depth[valid]).detach() / SCALE_M
            t = torch.randint(len(self.schedule.alpha_bar), x0.shape, device=x0.device, generator=rng)
            noise = torch.randn(x0.shape, device=x0.device, generator=rng)
            alpha = self.schedule.alpha_bar[t]
            prediction = self._predict_noise(alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise,
                t.float() / (len(self.schedule.alpha_bar) - 1), condition[valid],
                image_context.select(valid) if image_context is not None else None)
            w = weight[valid]
            # Divide by query count: low confidence must reduce total loss mass.
            noise_loss = ((prediction - noise).square() * w).sum() / count
            depth_loss = (F.smooth_l1_loss(prior_depth[valid] + shift[valid],
                teacher['target'][valid], beta=self.depth_loss_beta, reduction='none') * w).sum() / count
        weighted = coefficient * (self.noise_weight * noise_loss + self.depth_weight * depth_loss)
        self._frame_metrics.update({
            'diffusion_weak_matched': count,
            'diffusion_supervised_union': int(direct.sum()) + count,
            'diffusion_weak_coefficient': coefficient,
            'diffusion_weak_noise_loss_raw': float(noise_loss.detach()),
            'diffusion_weak_depth_loss_raw': float(depth_loss.detach()),
            'diffusion_weak_aux_loss': float(weighted.detach()),
            **{f'diffusion_weak_{key}': value for key, value in stats.items()},
        })
        reference_loss = self._reference_depth_loss(prior_depth, reference_shift,
            teacher['target'], valid, weight, 'weak', coefficient=coefficient)
        return weighted + reference_loss

    def _surface_losses(self, batch, batch_index, uv, prior_depth, lower, upper, inside,
                        direct, direct_ids, direct_weight, weak, shift, meta, reference_shift=None):
        """Additional depth-only plane loss; existing x0/noise losses stay intact."""
        records = batch.get('diffusion_surface_points')
        if records is None:
            raise ValueError('Surface supervision requires DATA_CONFIG.LIDAR_SURFACE_SUPERVISION=True')
        records = records[records[:, 0] == batch_index, 1:]
        eligible = inside & ~direct & ~weak['valid']
        selected = eligible.nonzero(as_tuple=True)[0]
        arguments = {key.lower():value for key, value in self.surface_cfg.items()
                     if key not in ('ENABLED', 'WEIGHT', 'WARMUP_STEPS')}
        teacher = local_surface_teacher(records, batch['diffusion_depth_map'][batch_index].shape,
            uv[selected], prior_depth[selected], lower[selected], upper[selected],
            batch['trans_cam_to_img'][batch_index].float(), **arguments)
        valid = teacher['valid']
        # Reserve actual direct+S1 loads before assigning any surface support.
        used = (weak['mixture'] * weak['weight'][:, None]) > 0
        reserve_ids = torch.cat((direct_ids[direct], weak['ids'][used]))
        reserve_weight = torch.cat((direct_weight[direct],
                                    (weak['mixture'] * weak['weight'][:, None])[used]))
        weight, stats = cap_support_mass(teacher['quality'], teacher['support_ids'],
            teacher['support_weights'], valid, reserve_ids, reserve_weight)
        count = int(valid.sum())
        positive = valid & (weight > 0)
        coefficient = self.surface_weight * (min(1., self.supervision_step / self.surface_warmup)
                                             if self.surface_warmup else 1.)
        raw = shift.sum() * 0
        if count:
            error_loss = F.smooth_l1_loss(prior_depth[selected][valid] + shift[selected][valid],
                teacher['target'][valid], beta=self.depth_loss_beta, reduction='none')
            raw = (error_loss * weight[valid]).sum() / count
        loss = coefficient * raw
        if self.export_quality_targets:
            # Keep the new teacher separate so S1 BCE keeps its denominator.
            error, aligned_weight, aligned_valid = torch.zeros_like(shift), torch.zeros_like(shift), torch.zeros_like(inside)
            uncertainty = torch.zeros_like(shift)
            error[selected] = (prior_depth[selected] + shift[selected] - teacher['target']).abs().detach()
            aligned_weight[selected] = weight
            aligned_valid[selected] = positive
            uncertainty[selected] = teacher['depth_uncertainty']
            meta.update(quality_surface_error=error[inside].detach(),
                        quality_surface_weight=aligned_weight[inside].detach(),
                        quality_surface_valid=aligned_valid[inside].detach(),
                        quality_surface_uncertainty=uncertainty[inside].detach(),
                        quality_surface_coefficient=coefficient / max(self.depth_weight, 1e-8))
        self._frame_metrics.update({
            'diffusion_surface_eligible': len(selected),
            'diffusion_surface_matched': count,
            'diffusion_surface_positive_queries': int(positive.sum()),
            'diffusion_surface_effective_mass': stats['effective_mass'],
            'diffusion_surface_max_pixel_mass': stats['max_pixel_mass'],
            'diffusion_surface_coefficient': coefficient,
            'diffusion_surface_depth_loss_raw': float(raw.detach()),
            'diffusion_surface_aux_loss': float(loss.detach()),
            'diffusion_surface_rmse_m': float(teacher['rmse'][valid].mean()) if count else 0.,
            'diffusion_surface_depth_uncertainty_m': float(teacher['depth_uncertainty'][valid].mean()) if count else 0.,
            'diffusion_supervised_union': int(direct.sum()) + int(weak['valid'].sum()) + count,
        })
        reference_loss = self._reference_depth_loss(prior_depth[selected],
            reference_shift[selected] if reference_shift is not None else None,
            teacher['target'], valid, weight, 'surface',
            coefficient=coefficient / max(self.depth_weight, 1e-8))
        return loss + reference_loss

    @staticmethod
    def project(xyz, radar_to_cam, cam_to_img):
        xyz_h = torch.cat((xyz, torch.ones_like(xyz[:, :1])), dim=1)
        camera = xyz_h @ radar_to_cam.T
        projected = camera @ cam_to_img.T
        depth = camera[:, 2]
        uv = projected[:, :2] / depth[:, None].clamp_min(1e-4)
        return uv, depth

    @staticmethod
    def image_patches(image, uv, patch_size, width, height):
        radius = patch_size // 2
        offsets = torch.arange(-radius, radius + 1, device=uv.device, dtype=uv.dtype)
        dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
        sample_uv = uv[:, None, None, :] + torch.stack((dx, dy), -1)[None]
        grid = torch.stack((2 * sample_uv[..., 0] / (width - 1) - 1,
                            2 * sample_uv[..., 1] / (height - 1) - 1), dim=-1)
        # One image, many patches: stack patches along the output-height axis.
        grid = grid.reshape(1, len(uv) * patch_size, patch_size, 2)
        patches = F.grid_sample(image[None].float(), grid, mode='bilinear',
                                padding_mode='reflection', align_corners=True)
        return patches.reshape(3, len(uv), patch_size, patch_size).permute(1, 0, 2, 3) * 255

    def _nearest_depth(self, depth_map, uv):
        h, w = depth_map.shape
        centers = uv.round().long()
        offsets = torch.arange(-self.pixel_radius, self.pixel_radius + 1, device=uv.device)
        dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
        dx, dy = dx.reshape(1, -1), dy.reshape(1, -1)
        px = (centers[:, 0:1] + dx).clamp(0, w - 1)
        py = (centers[:, 1:2] + dy).clamp(0, h - 1)
        depth = depth_map[py, px]
        gap2 = (px.float() - uv[:, 0:1]).square() + (py.float() - uv[:, 1:2]).square()
        gap2 = torch.where((depth > 0) & (gap2 <= self.pixel_radius ** 2),
                           gap2, torch.full_like(gap2, float('inf')))
        best_gap2, best = gap2.min(dim=1)
        target = depth.gather(1, best[:, None]).squeeze(1)
        return target, torch.isfinite(best_gap2)

    def _predict_noise(self, noisy, time, condition, image_context=None):
        if self.use_image_attention:
            if image_context is None:
                raise ValueError('Image cross-attention requires prepared camera context')
            return self.denoiser(noisy, time, condition, image_context)
        return self.denoiser(noisy, time, condition)

    def _radar_condition(self, features):
        # Last two pilot features are image mask score and photometric quality.
        # Retain calibrated candidate geometry but exclude camera appearance.
        radar_features = features.clone()
        radar_features[:, 21:] = 0
        condition = self.base.condition(torch.cat((radar_features,
            features.new_zeros((len(features), 16))), dim=1))
        proxy_shift = self.base.depth_head(condition).squeeze(1).tanh() * self.base.max_depth_shift_m
        return condition, proxy_shift

    def _sample(self, condition, steps, generator=None, image_context=None):
        times = torch.linspace(len(self.schedule.alpha_bar) - 1, 0, steps,
                               device=condition.device).round().long().unique_consecutive()
        x = torch.randn(len(condition), device=condition.device, generator=generator)
        for i, t in enumerate(times):
            alpha = self.schedule.alpha_bar[t]
            time = torch.full_like(x, t.float() / (len(self.schedule.alpha_bar) - 1))
            eps = self._predict_noise(x, time, condition, image_context)
            clean = (x - (1 - alpha).sqrt() * eps) / alpha.sqrt()
            if i + 1 < len(times):
                next_alpha = self.schedule.alpha_bar[times[i + 1]]
                x = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * eps
            else:
                x = clean
        return x * SCALE_M

    def _mask_at_uv(self, batch, batch_index, uv):
        if not self.use_offline_masks:
            # Generated points have no measured OSPE label. Keep their slots
            # empty and retain image attention, photometric and geometry cues.
            return uv.new_zeros(len(uv)), uv.new_zeros(len(uv), dtype=torch.long)
        scores = batch['diffusion_mask_score_map'][batch_index]
        classes = batch['diffusion_mask_class_map'][batch_index]
        px = uv.round().long()
        x = px[:, 0].clamp(0, scores.shape[1] - 1)
        y = px[:, 1].clamp(0, scores.shape[0] - 1)
        return scores[y, x].float() / 255, classes[y, x].long()

    def _point_set_frame(self, batch, batch_index, anchors, source, source_index, prior,
                         prior_depth, condition, image_context, generator, noise_rng):
        """XYZ branch at the existing densifier interface; the backend is shared."""
        groups = group_candidates(source_index, self.samples_per_anchor)
        offset = (prior - source) / self.xyz_scale_m
        r2c = batch['trans_lidar_to_cam'][batch_index].float()
        p2 = batch['trans_cam_to_img'][batch_index].float()
        aug = batch['lidar_aug_matrix'][batch_index].float()
        height, width = batch['images'].shape[-2:]
        frame_shape = batch.get('image_shape', prior.new_tensor([[height, width]]).expand(batch['batch_size'], -1))[batch_index]
        frame_height, frame_width = map(int, frame_shape)
        image_sampler = None
        if self.use_state_image_sampling:
            image = batch['images'][batch_index]
            def quality_at_uv(uv):
                patches = self.image_patches(image, uv, self.candidate_cfg['patch_size'], width, height)
                saturated = (patches >= 250).all(1) | (patches <= 5).all(1)
                return 1 - saturated.float().mean((1, 2))
            image_sampler = StateImageSampler(self.denoiser,
                [f[batch_index] for f in batch['features']], image_context, prior, source,
                r2c, p2, aug, self.point_range, (height, width), (frame_height, frame_width),
                self.project, quality_at_uv, self.xyz_scale_m, self.range_tolerance,
                flipped='flip_x' in batch and bool(batch['flip_x'][batch_index]),
                max_time=self.state_image_max_time)
        sample_args = (self.denoiser, self.schedule.alpha_bar, condition, image_context, groups,
                       offset, self.steps_train if self.training else self.steps_eval,
                       self.xyz_scale_m, self.max_residual_m, generator)
        # Keep the old call signature as well as behavior for legacy ablations.
        residual = sample_point_set(*sample_args, image_sampler=image_sampler) if image_sampler is not None else sample_point_set(*sample_args)
        generated, inside, fraction = constrain_generated_points(prior, residual, source, r2c, p2, aug,
            self.point_range, (frame_height, frame_width), self.max_residual_m, self.range_tolerance)
        augmented = (torch.cat((generated, torch.ones_like(generated[:, :1])), 1) @ aug.T)[:, :3]
        # XYZ moves change the pixel. Recompute semantics/appearance metadata at
        # the final location; the mask stays a soft input, never an acceptance test.
        uv, camera_depth = self.project(generated, r2c, p2)
        image_uv = uv.clone()
        if 'flip_x' in batch and bool(batch['flip_x'][batch_index]):
            image_uv[:, 0] = frame_width - 1 - image_uv[:, 0]
        mask_score, mask_class = self._mask_at_uv(batch, batch_index, uv)
        patches = self.image_patches(batch['images'][batch_index], image_uv,
                                     self.candidate_cfg['patch_size'], width, height)
        saturated = ((patches >= 250).all(1) | (patches <= 5).all(1))
        final_quality = 1 - saturated.float().mean((1, 2))
        virtual = anchors.new_zeros((int(inside.sum()), 18))
        virtual[:, 0] = batch_index
        virtual[:, 1:4] = augmented[inside]
        virtual[:, 4:8] = anchors[source_index[inside], 4:8]
        doppler_confidence = virtual.new_ones(len(virtual))
        if self.attribute_mode == 'source_context':
            projected, doppler_confidence = project_doppler_context(source[inside], generated[inside],
                anchors[source_index[inside], 4:8], self.doppler_max_angle, self.doppler_prior_confidence)
            virtual[:, 4] = 0
            virtual[:, 5:7] = projected
        supported = mask_class[inside] > 0
        virtual[supported, 8:16] = F.one_hot(mask_class[inside][supported] - 1, num_classes=8).float()
        virtual[:, -1] = 1
        _, ray = camera_rays(uv, r2c, p2)
        meta = dict(anchor_xyz=anchors[:, 1:4], anchor_attributes=anchors[:, 4:8],
            generated_xyz=augmented[inside], source_index=source_index[inside], image_uv=image_uv[inside],
            offset_xyz=augmented[inside] - anchors[source_index[inside], 1:4],
            xyz_residual=(generated - prior)[inside], depth_shift=(camera_depth - prior_depth)[inside],
            prior_camera_depth=prior_depth[inside], ray_direction=ray[inside],
            mask_score=mask_score[inside], image_quality=final_quality[inside],
            geometry_score=torch.exp(-.5 * ((generated[inside].norm(dim=1) -
                source[inside].norm(dim=1)) / self.range_tolerance).square()),
            doppler_estimate=virtual[:, 5:7], doppler_confidence=doppler_confidence,
            source_scan_id=anchors[source_index[inside], 7], target_scan_id=torch.zeros_like(doppler_confidence))
        zero = generated.sum() * 0
        noise_loss = set_loss = zero
        matched_count = 0
        self._frame_metrics.update(diffusion_point_set_sources=len(groups.sources),
            diffusion_xyz_backtracked=(inside & (fraction < 1)).sum(),
            diffusion_xyz_displacement_m=(generated - prior).norm(dim=1).detach().mean())
        if self.training:
            records = batch.get('diffusion_lidar_points')
            if records is None:
                raise ValueError('Local point-set training requires DATA_CONFIG.LIDAR_POINT_SET_SUPERVISION=True')
            camera = records[records[:, 0] == batch_index, 1:4].float()
            cloud = (torch.cat((camera, torch.ones_like(camera[:, :1])), 1) @ torch.linalg.inv(r2c).T)[:, :3]
            # The teacher uses the same final detection region, in the original
            # radar frame. Neither sampled geometry nor image mask selects it.
            cloud_aug = (torch.cat((cloud, torch.ones_like(cloud[:, :1])), 1) @ aug.T)[:, :3]
            cloud = cloud[((cloud_aug >= self.point_range[:3]) & (cloud_aug < self.point_range[3:])).all(1)]
            arguments = {key.lower(): value for key, value in self.point_set_cfg.items()
                         if key not in ('SCALE_M', 'SET_WEIGHT')}
            teacher = local_lidar_point_sets(cloud, prior, source, groups,
                self.max_residual_m, self.range_tolerance, **arguments)
            slot_valid = groups.valid & teacher['valid'][:, None]
            point_valid = groups.unpack(slot_valid)
            supervised_generated = point_valid & inside
            matched_count = int(supervised_generated.sum())
            if point_valid.any():
                # A common timestep per source makes the group one diffusion
                # state. The target matching is fixed before adding noise.
                x0 = groups.unpack(teacher['target'] - groups.pack(prior)) / self.xyz_scale_m
                times = torch.randint(len(self.schedule.alpha_bar), (len(groups.sources),),
                                      device=prior.device, generator=noise_rng)
                point_times = groups.unpack(times[:, None].expand_as(groups.valid))
                alpha = self.schedule.alpha_bar[point_times, None]
                noise = torch.randn(x0.shape, device=x0.device, generator=noise_rng)
                predicted = predict_point_set_noise(self.denoiser,
                    alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise,
                    point_times.float() / (len(self.schedule.alpha_bar) - 1), alpha,
                    condition, image_context, groups, offset, self.max_residual_m / self.xyz_scale_m,
                    image_sampler, branch='noise')
                error = groups.pack((predicted - noise).square().mean(1))
                group_error = (error * slot_valid).sum(1) / slot_valid.sum(1).clamp_min(1)
                weight = teacher['weight']
                noise_loss = (group_error * weight).sum() / weight.sum().clamp_min(1e-6)
            precision, coverage, quality_error = point_set_geometry_loss(generated, groups, teacher, self.depth_loss_beta)
            set_loss = .5 * (precision + coverage)
            point_weight = groups.unpack((teacher['weight'] / groups.valid.sum(1).clamp_min(1))[:, None].expand_as(groups.valid))
            if self.export_quality_targets:
                # Reuse the Reader's generic error/weight interface, now with
                # Euclidean local-set error rather than camera-Z error.
                meta.update(quality_direct_error=quality_error[inside].detach(),
                    quality_direct_weight=point_weight[inside].detach(),
                    quality_weak_error=torch.zeros_like(quality_error[inside]),
                    quality_weak_weight=torch.zeros_like(quality_error[inside]),
                    quality_weak_valid=torch.zeros_like(inside[inside]), quality_weak_coefficient=0.)
            self._frame_metrics.update(diffusion_point_set_supervised_sources=teacher['valid'].sum(),
                diffusion_point_set_supervised_queries=point_valid.sum(),
                diffusion_supervised_union=matched_count,
                diffusion_set_precision_loss_raw=precision.detach(),
                diffusion_set_coverage_loss_raw=coverage.detach(),
                diffusion_set_loss_raw=set_loss.detach(),
                diffusion_set_loss_weighted=(self.set_weight * set_loss).detach(),
                diffusion_xyz_support_mae_m=quality_error[supervised_generated].mean().detach() if matched_count else 0.)
        if image_sampler is not None:
            self._frame_metrics.update(image_sampler.metrics())
        loss = self.noise_weight * noise_loss + self.set_weight * set_loss
        return virtual, loss, (len(virtual), matched_count, int(supported.sum())), (noise_loss.detach(), zero.detach()), meta

    def _select_anchors(self, xyz_all, batch_dict, batch_index, generator):
        total = len(xyz_all)
        if not self.fg_anchor_priority:
            if total <= self.max_anchors:
                return torch.arange(total, device=xyz_all.device)
            if self.training:
                return torch.randperm(total, device=xyz_all.device, generator=generator)[:self.max_anchors]
            return torch.linspace(0, total - 1, self.max_anchors, device=xyz_all.device).long()

        r2c = batch_dict['trans_lidar_to_cam'][batch_index].float()
        p2 = batch_dict['trans_cam_to_img'][batch_index].float()
        uv, depth = self.project(xyz_all, r2c, p2)
        score_map = batch_dict['diffusion_mask_score_map'][batch_index]
        class_map = batch_dict['diffusion_mask_class_map'][batch_index]
        map_h, map_w = score_map.shape
        if class_map.shape != (map_h, map_w):
            raise ValueError('Misaligned diffusion_mask_score_map and diffusion_mask_class_map')
        image = batch_dict['images'][batch_index]
        img_h, img_w = image.shape[-2:]
        frame_h, frame_w = batch_dict.get(
            'image_shape', image.new_tensor([[img_h, img_w]]).expand(batch_dict['batch_size'], -1)
        )[batch_index]
        bound_h = min(int(frame_h), map_h)
        bound_w = min(int(frame_w), map_w)

        px = uv.round().long()
        in_image = (torch.isfinite(uv).all(dim=1) & (depth > 0.1) &
                    (uv[:, 0] >= 0) & (uv[:, 0] < bound_w) &
                    (uv[:, 1] >= 0) & (uv[:, 1] < bound_h) &
                    (px[:, 0] >= 0) & (px[:, 0] < bound_w) &
                    (px[:, 1] >= 0) & (px[:, 1] < bound_h))

        fg_mask = torch.zeros(total, dtype=torch.bool, device=xyz_all.device)
        fg_scores = torch.zeros(total, dtype=torch.float32, device=xyz_all.device)
        if in_image.any():
            valid_idx = in_image.nonzero(as_tuple=True)[0]
            vx, vy = px[valid_idx, 0], px[valid_idx, 1]
            scores = score_map[vy, vx].float() / 255.0
            classes = class_map[vy, vx].long()
            hit = (classes > 0) & (classes <= 8) & (scores >= self.fg_min_mask_score)
            fg_hit_idx = valid_idx[hit]
            fg_mask[fg_hit_idx] = True
            fg_scores[fg_hit_idx] = scores[hit]

        fg_raw_count = int(fg_mask.sum())
        if total <= self.max_anchors:
            self._frame_metrics.update(
                diffusion_anchor_fg_pool=fg_raw_count,
                diffusion_anchor_fg_selected=fg_raw_count,
                diffusion_anchor_bg_selected=total - fg_raw_count,
            )
            return torch.arange(total, device=xyz_all.device)

        fg_pool = fg_mask.nonzero(as_tuple=True)[0]
        if self.fg_bev_dedup_m > 0.0 and len(fg_pool) > 1:
            order = torch.argsort(fg_scores[fg_pool], descending=True, stable=True)
            ordered = fg_pool[order]
            cells = (xyz_all[ordered, :2] / self.fg_bev_dedup_m).floor().long()
            _, inv = torch.unique(cells, dim=0, return_inverse=True)
            pos = torch.arange(len(ordered), device=xyz_all.device)
            first = torch.full((len(ordered),), len(ordered), dtype=torch.long, device=xyz_all.device)
            first.scatter_reduce_(0, inv, pos, reduce='amin', include_self=True)
            fg_pool = ordered[first[first < len(ordered)]].sort().values

        fg_quota = min(self.max_anchors, max(0, int(self.max_anchors * self.fg_quota_ratio + 1e-6)))
        if len(fg_pool) <= fg_quota:
            chosen_fg = fg_pool
        elif self.training:
            perm = torch.randperm(len(fg_pool), device=xyz_all.device, generator=generator)[:fg_quota]
            chosen_fg = fg_pool[perm]
        else:
            top = torch.argsort(fg_scores[fg_pool], descending=True, stable=True)[:fg_quota]
            chosen_fg = fg_pool[top]

        need = self.max_anchors - len(chosen_fg)
        bg_pool = (~fg_mask).nonzero(as_tuple=True)[0]
        if need == 0:
            chosen_bg = chosen_fg[:0]
        elif len(bg_pool) >= need:
            if len(bg_pool) == need:
                chosen_bg = bg_pool
            elif self.training:
                perm = torch.randperm(len(bg_pool), device=xyz_all.device, generator=generator)[:need]
                chosen_bg = bg_pool[perm]
            else:
                lin = torch.linspace(0, len(bg_pool) - 1, need, device=xyz_all.device).long()
                chosen_bg = bg_pool[lin]
        else:
            # All non-mask points fit; fill any residual slots from dedup-dropped foreground points.
            extra_need = need - len(bg_pool)
            avail = torch.ones(total, dtype=torch.bool, device=xyz_all.device)
            avail[chosen_fg] = False
            avail[bg_pool] = False
            extra_pool = avail.nonzero(as_tuple=True)[0]
            if len(extra_pool) <= extra_need:
                chosen_extra = extra_pool
            elif self.training:
                perm = torch.randperm(len(extra_pool), device=xyz_all.device, generator=generator)[:extra_need]
                chosen_extra = extra_pool[perm]
            else:
                top = torch.argsort(fg_scores[extra_pool], descending=True, stable=True)[:extra_need]
                chosen_extra = extra_pool[top]
            chosen_bg = torch.cat((bg_pool, chosen_extra))

        selected = torch.cat((chosen_fg, chosen_bg)).sort().values
        fg_selected_count = int(fg_mask[selected].sum())
        self._frame_metrics.update(
            diffusion_anchor_fg_pool=len(fg_pool),
            diffusion_anchor_fg_selected=fg_selected_count,
            diffusion_anchor_bg_selected=len(selected) - fg_selected_count,
        )
        return selected

    def _one_frame(self, batch_dict, batch_index):
        self._frame_metrics = {}
        points = batch_dict['points']
        real = points[(points[:, 0] == batch_index) & (points[:, -2] > 0.5)]
        if len(real) == 0:
            return None, None, (0, 0, 0), None, None
        aug = batch_dict['lidar_aug_matrix'][batch_index].float()
        inv_aug = torch.linalg.inv(aug)
        real_orig = torch.cat((real[:, 1:4], torch.ones_like(real[:, 1:2])), 1) @ inv_aug.T
        xyz_all = real_orig[:, :3]
        pc = self.point_range
        usable = ((xyz_all >= pc[:3]) & (xyz_all < pc[3:])).all(dim=1)
        radar = real[usable]
        xyz_all = xyz_all[usable]
        if len(radar) == 0:
            return None, None, (0, 0, 0), None, None
        generator = self._pilot_rng(batch_dict, batch_index, 0, radar.device)
        original_rng = self._pilot_rng(batch_dict, batch_index, 1, radar.device)
        weak_rng = self._pilot_rng(batch_dict, batch_index, 2, radar.device)
        selected = self._select_anchors(xyz_all, batch_dict, batch_index, generator)
        anchors = radar[selected]
        anchor_xyz = xyz_all[selected]
        if not self.training:
            generator = torch.Generator(device=radar.device)
            generator.manual_seed(int(self.candidate_cfg['seed']) + int(batch_dict['frame_id'][batch_index]))
        repeat = torch.arange(len(anchors), device=radar.device).repeat_interleave(
            self.samples_per_anchor * self.proposal_factor)
        source_xyz = anchor_xyz[repeat]
        radius = torch.linalg.vector_norm(source_xyz, dim=1)
        az = torch.atan2(source_xyz[:, 1], source_xyz[:, 0])
        el = torch.atan2(source_xyz[:, 2], torch.linalg.vector_norm(source_xyz[:, :2], dim=1))
        count = len(repeat)
        sigma = (self.candidate_cfg['sigma_range'],
                 self.candidate_cfg['sigma_az_deg'] * torch.pi / 180,
                 self.candidate_cfg['sigma_el_deg'] * torch.pi / 180)
        dr, da, de = [torch.randn(count, device=radar.device, generator=generator) * value
                      for value in sigma]
        if self.ray_constraints or self.use_point_set:
            dr = dr.clamp(-0.95 * self.range_tolerance, 0.95 * self.range_tolerance)
        r = (radius + dr).clamp_min(0.1)
        az, el = az + da, el + de
        prior = torch.stack((r * el.cos() * az.cos(), r * el.cos() * az.sin(),
                             r * el.sin()), dim=1)
        r2c = batch_dict['trans_lidar_to_cam'][batch_index].float()
        p2 = batch_dict['trans_cam_to_img'][batch_index].float()
        uv, prior_depth = self.project(prior, r2c, p2)
        anchor_uv, anchor_depth = self.project(anchor_xyz, r2c, p2)
        image = batch_dict['images'][batch_index]
        height, width = image.shape[-2:]
        frame_height, frame_width = batch_dict.get('image_shape',
            image.new_tensor([[height, width]]).expand(batch_dict['batch_size'], -1))[batch_index]
        frame_height, frame_width = int(frame_height), int(frame_width)
        flipped = 'flip_x' in batch_dict and bool(batch_dict['flip_x'][batch_index].item())
        if self.proposal_factor > 1:
            scores = batch_dict['diffusion_mask_score_map'][batch_index]
            classes = batch_dict['diffusion_mask_class_map'][batch_index]
            px = uv.round().long()
            px[:, 0] = px[:, 0].clamp(0, scores.shape[1] - 1)
            px[:, 1] = px[:, 1].clamp(0, scores.shape[0] - 1)
            anchor_px = anchor_uv.round().long()
            anchor_px[:, 0] = anchor_px[:, 0].clamp(0, classes.shape[1] - 1)
            anchor_px[:, 1] = anchor_px[:, 1].clamp(0, classes.shape[0] - 1)
            sample_uv = uv.clone()
            if flipped:
                sample_uv[:, 0] = frame_width - 1 - sample_uv[:, 0]
            supported_image = ((uv[:, 0] >= 0) & (uv[:, 0] < frame_width) &
                               (uv[:, 1] >= 0) & (uv[:, 1] < frame_height) & (prior_depth > 0.1))
            selected_rays = select_image_supported_rays(
                prior, repeat, self.samples_per_anchor, self.proposal_factor,
                sample_uv, image, scores[px[:, 1], px[:, 0]].float() / 255 * supported_image,
                classes[px[:, 1], px[:, 0]], classes[anchor_px[:, 1], anchor_px[:, 0]],
                self.ray_image_weight)
            prior, uv, prior_depth, repeat, source_xyz = [value[selected_rays] for value in
                (prior, uv, prior_depth, repeat, source_xyz)]
        in_image = ((uv[:, 0] >= 0) & (uv[:, 0] < frame_width) &
                    (uv[:, 1] >= 0) & (uv[:, 1] < frame_height) & (prior_depth > 0.1))
        if not in_image.any():
            return None, None, (0, 0, 0), None, None
        prior, uv, prior_depth, repeat = prior[in_image], uv[in_image], prior_depth[in_image], repeat[in_image]
        source_xyz = source_xyz[in_image]
        mask_score, mask_class = self._mask_at_uv(batch_dict, batch_index, uv)
        # The dataset flips the image in tandem with the x-axis world flip.
        image_uv = uv.clone()
        if flipped:
            image_uv[:, 0] = frame_width - 1 - image_uv[:, 0]
        patches = self.image_patches(image, image_uv, self.candidate_cfg['patch_size'], width, height)
        saturated = ((patches >= 250).all(dim=1) | (patches <= 5).all(dim=1))
        quality = 1 - saturated.float().mean(dim=(1, 2))
        k = min(8, len(xyz_all))
        nearest = torch.cdist(anchor_xyz[None], xyz_all[None])[0].topk(k, largest=False).indices
        neighbors = xyz_all[nearest] - anchor_xyz[:, None]
        local_mean = neighbors.mean(1)
        local_std = neighbors.std(1, unbiased=False)
        uv_scale = uv.new_tensor([width, height])
        features = torch.cat((
            (torch.cat((source_xyz, anchors[repeat, 4:8]), dim=1) / self.raw_scale).clamp(-5, 5),
            local_mean[repeat] / 5, local_std[repeat] / 5,
            (prior - source_xyz) / 2,
            anchor_depth[repeat, None] / 50,
            uv / uv_scale,
            (uv - anchor_uv[repeat]) / uv_scale,
            mask_score[:, None], quality[:, None]), dim=1)
        if features.shape[1] != 23:
            raise RuntimeError(f'expected 23 pilot features, got {features.shape[1]}')
        image_rng = self._pilot_rng(batch_dict, batch_index, 3, 'cpu')
        drop_image = (self.training and torch.rand((), generator=image_rng) < self.image_dropout)
        drop_image = bool(drop_image) or self.pilot_disable_image_condition
        # Respect an outer no_grad() during inference. In LiDAR mode both the
        # encoded features and the depth-head reference can learn through the
        # denoiser and optional direct reference loss; the reference is never
        # substituted for the LiDAR x0 target.
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.train_condition_encoder):
            if self.use_image_attention:
                condition, proxy_shift = self._radar_condition(features)
            else:
                condition, _, proxy_shift = self.base(features, patches, prior_depth,
                                                       drop_image=bool(drop_image))
        condition = torch.cat((condition, (proxy_shift / 5)[:, None]), dim=1)
        image_context = None
        if self.use_image_attention:
            image_features = batch_dict.get('features')
            if not isinstance(image_features, (tuple, list)):
                raise ValueError('Run ImageVFE.ffn before diffusion to expose multi-scale camera features')
            image_context = self.denoiser.prepare_image_context(
                [feature[batch_index] for feature in image_features], image_uv,
                (height, width), (frame_height, frame_width), quality, drop_image=drop_image)
            self._frame_metrics.update({
                'diffusion_image_token_valid_fraction': image_context.valid.float().mean(),
                'diffusion_image_context_available': image_context.valid.any(dim=1).sum(),
            })
        if self.use_point_set:
            return self._point_set_frame(batch_dict, batch_index, anchors, source_xyz, repeat, prior,
                prior_depth, condition, image_context, generator, original_rng)
        raw_shift = self._sample(condition, self.steps_train if self.training else self.steps_eval,
                                 generator, image_context)
        if self.ray_constraints:
            camera_origin, ray = camera_rays(uv, r2c, p2)
        else:
            camera_origin = torch.linalg.inv(r2c)[:3, 3]
            ray = (prior - camera_origin) / prior_depth[:, None]
        cap_depth = self.max_residual_m / torch.linalg.vector_norm(ray, dim=1)
        lower, upper = -cap_depth, cap_depth
        ray_valid = torch.ones_like(prior_depth, dtype=torch.bool)
        if self.ray_constraints:
            lower, upper, ray_valid = ray_shift_bounds(
                camera_origin, ray, prior_depth, source_xyz.norm(dim=1),
                self.max_residual_m, self.range_tolerance)
        if self.x0_target == 'lidar_depth_residual':
            # x0 and DDIM samples are physical camera-Z residuals / SCALE_M.
            # Clamp rather than tanh: no hidden nonlinear target reparameterization.
            safe_lower = torch.where(ray_valid, lower, torch.zeros_like(lower))
            safe_upper = torch.where(ray_valid, upper, torch.zeros_like(upper))
            shift = torch.maximum(torch.minimum(raw_shift, safe_upper), safe_lower)
        else:
            shift = cap_depth * torch.tanh(raw_shift / cap_depth)
            if self.ray_constraints:
                shift = torch.maximum(torch.minimum(shift, upper), lower)
        generated_orig = prior + ray * shift[:, None]
        generated_aug = (torch.cat((generated_orig, torch.ones_like(shift[:, None])), 1) @ aug.T)[:, :3]
        inside = (((generated_aug >= pc[:3]) & (generated_aug < pc[3:])).all(dim=1)
                  & ray_valid & torch.isfinite(generated_aug).all(dim=1))
        if self.collect_pilot_diagnostics:
            self.pilot_frames.append({key: value.detach() for key, value in {
                'uv': uv, 'prior_depth': prior_depth, 'lower': lower, 'upper': upper,
                'shift': shift, 'raw_shift': raw_shift, 'inside': inside, 'ray_valid': ray_valid,
                'source_xyz': source_xyz, 'source_scan': anchors[repeat, 7],
                'generated_xyz_original': generated_orig,
            }.items()})
        if not inside.any():
            return None, None, (0, 0, 0), None, None
        # Batch index + 17 point columns matches the existing fusion input. Anchor RCS,
        # Doppler and time are inherited context, flagged as virtual below.
        virtual = torch.zeros((int(inside.sum()), 18), device=radar.device, dtype=radar.dtype)
        virtual[:, 0] = batch_index
        virtual[:, 1:4] = generated_aug[inside]
        virtual[:, 4:8] = anchors[repeat[inside], 4:8]
        doppler_confidence = torch.ones(len(virtual), device=radar.device)
        if self.attribute_mode == 'source_context':
            projected, doppler_confidence = project_doppler_context(
                source_xyz[inside], generated_orig[inside], anchors[repeat[inside], 4:8],
                self.doppler_max_angle, self.doppler_prior_confidence)
            # RCS is only available through anchor_attributes, never synthesized
            # as a new surface measurement. The point's source flag disambiguates zeros.
            virtual[:, 4] = 0
            virtual[:, 5:7] = projected
            self._frame_metrics['diffusion_doppler_projected'] = int((doppler_confidence > 0).sum())
        classes = mask_class[inside]
        supported = classes > 0
        if supported.any():
            virtual[supported, 8:16] = F.one_hot(classes[supported] - 1, num_classes=8).float()
        virtual[:, -1] = 1
        source_index = repeat[inside]
        generated_meta = {
            'anchor_xyz': anchors[:, 1:4],
            'anchor_attributes': anchors[:, 4:8],
            'generated_xyz': generated_aug[inside],
            'source_index': source_index,
            'image_uv': image_uv[inside],
            'offset_xyz': generated_aug[inside] - anchors[source_index, 1:4],
            'depth_shift': shift[inside],
            'prior_camera_depth': prior_depth[inside],
            'ray_direction': ray[inside],
            'mask_score': mask_score[inside],
            'image_quality': quality[inside],
            'geometry_score': (torch.exp(-0.5 * ((generated_orig[inside].norm(dim=1) -
                                source_xyz[inside].norm(dim=1)) / self.range_tolerance).square())
                               if self.ray_constraints else
                               torch.exp(-shift[inside].abs() / cap_depth[inside].clamp_min(1e-3))),
            'doppler_estimate': virtual[:, 5:7],
            'doppler_confidence': doppler_confidence,
            'source_scan_id': anchors[repeat[inside], 7],
            # Keyframe geometry is the training target; source_scan_id remains
            # provenance. This does not perform dynamic-object motion compensation.
            'target_scan_id': torch.zeros_like(doppler_confidence),
        }
        noise_loss = shift.sum() * 0
        depth_loss = shift.sum() * 0
        matched_count = 0
        if self.training:
            if self.x0_target == 'lidar_depth_residual':
                target, available, consistent, pixel_weight, target_index = lidar_depth_targets(
                    batch_dict['diffusion_depth_map'][batch_index], uv,
                    self.pixel_radius, self.max_depth_spread)
                residual = target - prior_depth
                matched = (consistent & inside & (residual >= lower) & (residual <= upper))
                matched_count = int(matched.sum())
                weight = normalized_match_weights(pixel_weight, target_index, matched)
                reference_loss = self._reference_depth_loss(prior_depth, proxy_shift,
                    target, matched, weight, 'direct', mass_normalized=True)
                if self.export_quality_targets:
                    # Targets are aligned with the filtered virtual points, never
                    # part of reader features, and absent from evaluation metadata.
                    generated_meta.update({
                        'quality_direct_error': (prior_depth + shift - target).abs()[inside].detach(),
                        'quality_direct_weight': weight[inside].detach(),
                        'quality_weak_error': torch.zeros_like(shift[inside]).detach(),
                        'quality_weak_weight': torch.zeros_like(shift[inside]).detach(),
                        'quality_weak_valid': torch.zeros_like(inside[inside]),
                        'quality_weak_coefficient': 0.,
                    })
                self._frame_metrics.update({
                    'diffusion_lidar_available': int(available.sum()),
                    'diffusion_lidar_ambiguous': int((available & ~consistent).sum()),
                    'diffusion_lidar_out_of_bounds': int((consistent & ~(
                        (residual >= lower) & (residual <= upper))).sum()),
                    'diffusion_lidar_weight_sum': float(weight.sum()),
                })
                if matched.any():
                    x0 = residual[matched].detach() / SCALE_M
                    t = torch.randint(len(self.schedule.alpha_bar), (len(x0),), device=x0.device,
                                      **({'generator': original_rng} if original_rng is not None else {}))
                    alpha = self.schedule.alpha_bar[t]
                    noise = (torch.randn_like(x0) if original_rng is None else
                             torch.randn(x0.shape, device=x0.device, generator=original_rng))
                    noisy = alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise
                    predicted = self._predict_noise(noisy, t.float() / (len(self.schedule.alpha_bar) - 1),
                                              condition[matched],
                                              image_context.select(matched) if image_context is not None else None)
                    w = weight[matched]
                    noise_loss = ((predicted - noise).square() * w).sum() / w.sum().clamp_min(1e-6)
                    depth_loss = (F.smooth_l1_loss(prior_depth[matched] + shift[matched],
                        target[matched], beta=self.depth_loss_beta, reduction='none') * w).sum() / w.sum().clamp_min(1e-6)
                weak_context = {} if self.surface_enabled else None
                weak_loss = self._weak_losses(batch_dict['diffusion_depth_map'][batch_index],
                    uv, prior_depth, lower, upper, inside, matched, target_index, weight,
                    condition, shift, weak_rng, generated_meta, weak_context, image_context,
                    reference_shift=proxy_shift)
                surface_loss = shift.sum() * 0
                if self.surface_enabled:
                    surface_loss = self._surface_losses(batch_dict, batch_index, uv, prior_depth,
                        lower, upper, inside, matched, target_index, weight, weak_context, shift, generated_meta,
                        reference_shift=proxy_shift)
                return (virtual, self.noise_weight * noise_loss + self.depth_weight * depth_loss + weak_loss + surface_loss + reference_loss,
                        (len(virtual), matched_count, int(supported.sum())),
                        (noise_loss.detach(), depth_loss.detach()), generated_meta)
            t = torch.randint(len(self.schedule.alpha_bar), (len(condition),), device=condition.device)
            alpha = self.schedule.alpha_bar[t]
            x0 = proxy_shift.detach() / SCALE_M
            noise = torch.randn_like(x0)
            noisy = alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise
            predicted = self.denoiser(noisy, t.float() / (len(self.schedule.alpha_bar) - 1), condition)
            noise_loss = F.mse_loss(predicted, noise)
            target, matched = self._nearest_depth(batch_dict['diffusion_depth_map'][batch_index], uv)
            # Exclude impossible depth corrections from the physically capped pilot.
            matched &= (target - prior_depth).abs() <= cap_depth
            matched &= inside
            matched_count = int(matched.sum())
            if matched.any():
                depth_loss = F.smooth_l1_loss(prior_depth[matched] + shift[matched],
                                              target[matched], beta=self.depth_loss_beta)
        return (virtual, self.noise_weight * noise_loss + self.depth_weight * depth_loss,
                (len(virtual), matched_count, int(supported.sum())),
                (noise_loss.detach(), depth_loss.detach()), generated_meta)

    def forward(self, batch_dict):
        self.pilot_frames = []
        virtual_batches, losses, noise_losses, depth_losses = [], [], [], []
        generated_groups = []
        generated_count = matched_count = mask_supported = 0
        extra_metrics = {}
        with torch.cuda.amp.autocast(enabled=False):
            for b in range(batch_dict['batch_size']):
                virtual, loss, counts, components, meta = self._one_frame(batch_dict, b)
                for name, value in scalar_metrics_to_python(self._frame_metrics).items():
                    extra_metrics[name] = extra_metrics.get(name, 0) + value
                generated_groups.append(meta)
                if virtual is not None:
                    virtual_batches.append(virtual)
                if loss is not None:
                    losses.append(loss)
                    noise_losses.append(components[0])
                    depth_losses.append(components[1])
                generated_count += counts[0]
                matched_count += counts[1]
                mask_supported += counts[2]
            if virtual_batches:
                batch_dict['points'] = torch.cat([batch_dict['points'], *virtual_batches], dim=0)
            batch_dict['diffusion_groups'] = generated_groups
            self.loss = torch.stack(losses).mean() if losses else batch_dict['points'].sum() * 0
            if self.training:
                # Empty/missing supervision still participates in DDP backward.
                self.loss = self.loss + sum(p.reshape(-1)[0] * 0 for p in self.parameters()
                                            if p.requires_grad)
        noise_mean = float(torch.stack(noise_losses).mean()) if noise_losses else 0.0
        depth_mean = float(torch.stack(depth_losses).mean()) if depth_losses else 0.0
        self.metrics = {'diffusion_generated': generated_count,
                        'diffusion_lidar_matched': matched_count,
                        'diffusion_mask_supported': mask_supported,
                        'diffusion_noise_loss_raw': noise_mean,
                        'diffusion_depth_loss_raw': depth_mean,
                        'diffusion_noise_loss_weighted': self.noise_weight * noise_mean,
                        'diffusion_depth_loss_weighted': self.depth_weight * depth_mean,
                        'diffusion_aux_loss': float(self.loss.detach()), **extra_metrics}
        if self.use_point_set:
            for key in ('diffusion_set_precision_loss_raw', 'diffusion_set_coverage_loss_raw',
                        'diffusion_set_loss_raw', 'diffusion_set_loss_weighted',
                        'diffusion_xyz_support_mae_m', 'diffusion_xyz_displacement_m'):
                self.metrics[key] = extra_metrics.get(key, 0.) / max(len(losses), 1)
        if self.reference_enabled and self.training:
            # Match the frame-mean reduction of the actual diffusion loss.
            for source in ('direct', 'weak', 'surface'):
                for suffix in ('loss_raw', 'loss_weighted', 'mae_m'):
                    key = f'diffusion_reference_{source}_{suffix}'
                    self.metrics[key] = extra_metrics.get(key, 0.) / max(len(losses), 1)
                self.metrics.setdefault(f'diffusion_reference_{source}_count', 0)
            self.metrics['diffusion_reference_loss'] = sum(
                self.metrics[f'diffusion_reference_{source}_loss_weighted']
                for source in ('direct', 'weak', 'surface'))
        if self.use_image_attention:
            self.metrics['diffusion_image_attention_gain'] = float(self.denoiser.image_gain.detach())
            self.metrics['diffusion_image_token_valid_fraction'] = extra_metrics.get(
                'diffusion_image_token_valid_fraction', 0.) / batch_dict['batch_size']
        if self.use_state_image_sampling:
            for branch in ('sampling', 'noise'):
                prefix = 'diffusion_image_state_' + branch
                self.metrics[prefix + '_shift_px'] = extra_metrics.get(prefix + '_shift_sum_px', 0.) / max(
                    extra_metrics.get(prefix + '_updated', 0.), 1.)
        return batch_dict
