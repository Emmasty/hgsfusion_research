"""Online radar-anchored diffusion for the VoD fusion detector.

The frozen pilot encoder supplies conditions and proxy residuals. The denoiser
is trainable. LiDAR is read only from training depth maps; it is absent at eval.
"""

import torch
from torch import nn
from torch.nn import functional as F

from diffusion_test.radar_prior_model import BaseDepthModel
from diffusion_debug01.oned_model import DepthDenoiser, DepthSchedule, SCALE_M


class OnlineRadarDiffusion(nn.Module):
    def __init__(self, config, point_cloud_range):
        super().__init__()
        checkpoint = torch.load(config.CHECKPOINT, map_location='cpu', weights_only=False)
        if checkpoint.get('method') != 'radar_prior_1d_proxy_diffusion_v1':
            raise ValueError('ONLINE_DIFFUSION.CHECKPOINT must be the 1D pilot checkpoint')
        self.base = BaseDepthModel()
        self.base.load_state_dict(checkpoint['base_state'])
        self.base.requires_grad_(False)
        self.denoiser = DepthDenoiser()
        self.denoiser.load_state_dict(checkpoint['denoiser'])
        self.schedule = DepthSchedule()
        self.candidate_cfg = checkpoint['candidate_config']
        self.samples_per_anchor = int(config.get('SAMPLES_PER_ANCHOR', 4))
        self.max_anchors = int(config.get('MAX_ANCHORS', 256))
        self.steps_train = int(config.get('STEPS_TRAIN', 4))
        self.steps_eval = int(config.get('STEPS_EVAL', 8))
        self.max_residual_m = float(config.get('MAX_RESIDUAL_M', 3.0))
        self.pixel_radius = int(config.get('LIDAR_PIXEL_RADIUS', 2))
        self.depth_weight = float(config.get('DEPTH_WEIGHT', 0.1))
        self.noise_weight = float(config.get('NOISE_WEIGHT', 0.1))
        self.image_dropout = float(config.get('IMAGE_DROPOUT', 0.15))
        self.register_buffer('point_range', torch.tensor(point_cloud_range, dtype=torch.float32))
        self.register_buffer('raw_scale', torch.tensor([50, 25, 3, 20, 10, 10, 4], dtype=torch.float32))
        self.loss = None
        self.metrics = {}

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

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

    def _sample(self, condition, steps, generator=None):
        times = torch.linspace(len(self.schedule.alpha_bar) - 1, 0, steps,
                               device=condition.device).round().long().unique_consecutive()
        x = torch.randn(len(condition), device=condition.device, generator=generator)
        for i, t in enumerate(times):
            alpha = self.schedule.alpha_bar[t]
            time = torch.full_like(x, t.float() / (len(self.schedule.alpha_bar) - 1))
            eps = self.denoiser(x, time, condition)
            clean = (x - (1 - alpha).sqrt() * eps) / alpha.sqrt()
            if i + 1 < len(times):
                next_alpha = self.schedule.alpha_bar[times[i + 1]]
                x = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * eps
            else:
                x = clean
        return x * SCALE_M

    def _one_frame(self, batch_dict, batch_index):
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
        if self.training and len(radar) > self.max_anchors:
            selected = torch.randperm(len(radar), device=radar.device)[:self.max_anchors]
        elif not self.training and len(radar) > self.max_anchors:
            selected = torch.linspace(0, len(radar) - 1, self.max_anchors,
                                      device=radar.device).long()
        else:
            selected = torch.arange(len(radar), device=radar.device)
        anchors = radar[selected]
        anchor_xyz = xyz_all[selected]
        generator = None
        if not self.training:
            generator = torch.Generator(device=radar.device)
            generator.manual_seed(int(self.candidate_cfg['seed']) + int(batch_dict['frame_id'][batch_index]))
        repeat = torch.arange(len(anchors), device=radar.device).repeat_interleave(self.samples_per_anchor)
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
        in_image = ((uv[:, 0] >= 0) & (uv[:, 0] < width) &
                    (uv[:, 1] >= 0) & (uv[:, 1] < height) & (prior_depth > 0.1))
        if not in_image.any():
            return None, None, (0, 0, 0), None, None
        prior, uv, prior_depth, repeat = prior[in_image], uv[in_image], prior_depth[in_image], repeat[in_image]
        source_xyz = source_xyz[in_image]
        mask_score_map = batch_dict['diffusion_mask_score_map'][batch_index]
        mask_class_map = batch_dict['diffusion_mask_class_map'][batch_index]
        px = uv.round().long()
        px[:, 0] = px[:, 0].clamp(0, mask_score_map.shape[1] - 1)
        px[:, 1] = px[:, 1].clamp(0, mask_score_map.shape[0] - 1)
        mask_score = mask_score_map[px[:, 1], px[:, 0]].float() / 255
        mask_class = mask_class_map[px[:, 1], px[:, 0]].long()
        # The dataset flips the image in tandem with the x-axis world flip.
        image_uv = uv.clone()
        if 'flip_x' in batch_dict and bool(batch_dict['flip_x'][batch_index].item()):
            image_uv[:, 0] = width - 1 - image_uv[:, 0]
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
        drop_image = self.training and torch.rand(()) < self.image_dropout
        with torch.no_grad():
            condition, _, proxy_shift = self.base(features, patches, prior_depth,
                                                   drop_image=bool(drop_image))
        condition = torch.cat((condition, (proxy_shift / 5)[:, None]), dim=1)
        raw_shift = self._sample(condition, self.steps_train if self.training else self.steps_eval,
                                 generator)
        camera_origin = torch.linalg.inv(r2c)[:3, 3]
        ray = (prior - camera_origin) / prior_depth[:, None]
        cap_depth = self.max_residual_m / torch.linalg.vector_norm(ray, dim=1)
        shift = cap_depth * torch.tanh(raw_shift / cap_depth)
        generated_orig = prior + ray * shift[:, None]
        generated_aug = (torch.cat((generated_orig, torch.ones_like(shift[:, None])), 1) @ aug.T)[:, :3]
        inside = ((generated_aug >= pc[:3]) & (generated_aug < pc[3:])).all(dim=1)
        if not inside.any():
            return None, None, (0, 0, 0), None, None
        # Batch index + 17 point columns matches the existing fusion input. Anchor RCS,
        # Doppler and time are inherited context, flagged as virtual below.
        virtual = torch.zeros((int(inside.sum()), 18), device=radar.device, dtype=radar.dtype)
        virtual[:, 0] = batch_index
        virtual[:, 1:4] = generated_aug[inside]
        virtual[:, 4:8] = anchors[repeat[inside], 4:8]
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
            'mask_score': mask_score[inside],
            'image_quality': quality[inside],
            'geometry_score': torch.exp(-shift[inside].abs() / cap_depth[inside].clamp_min(1e-3)),
        }
        noise_loss = shift.sum() * 0
        depth_loss = shift.sum() * 0
        matched_count = 0
        if self.training:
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
                                              target[matched], beta=1)
        return (virtual, self.noise_weight * noise_loss + self.depth_weight * depth_loss,
                (len(virtual), matched_count, int(supported.sum())),
                (noise_loss.detach(), depth_loss.detach()), generated_meta)

    def forward(self, batch_dict):
        virtual_batches, losses, noise_losses, depth_losses = [], [], [], []
        generated_groups = []
        generated_count = matched_count = mask_supported = 0
        with torch.cuda.amp.autocast(enabled=False):
            for b in range(batch_dict['batch_size']):
                virtual, loss, counts, components, meta = self._one_frame(batch_dict, b)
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
        noise_mean = float(torch.stack(noise_losses).mean()) if noise_losses else 0.0
        depth_mean = float(torch.stack(depth_losses).mean()) if depth_losses else 0.0
        self.metrics = {'diffusion_generated': generated_count,
                        'diffusion_lidar_matched': matched_count,
                        'diffusion_mask_supported': mask_supported,
                        'diffusion_noise_loss_raw': noise_mean,
                        'diffusion_depth_loss_raw': depth_mean,
                        'diffusion_noise_loss_weighted': self.noise_weight * noise_mean,
                        'diffusion_depth_loss_weighted': self.depth_weight * depth_mean,
                        'diffusion_aux_loss': float(self.loss.detach())}
        return batch_dict
