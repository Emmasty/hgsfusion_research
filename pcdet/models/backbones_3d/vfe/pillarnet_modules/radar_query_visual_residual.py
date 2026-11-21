"""Measured-radar queries with local camera attention and a gated residual.

No LiDAR, GT labels, mask maps or generated points enter this module. Sampling
uses original radar coordinates; output stays aligned to the measured rows.
"""
import math
import zlib

import torch
from torch import nn
from torch.nn import functional as F


class RadarQueryVisualResidual(nn.Module):
    def __init__(self, channels, config):
        super().__init__()
        self.channels = int(channels)
        self.dim = int(config.get('HIDDEN_DIM', 32))
        self.heads = int(config.get('NUM_HEADS', 4))
        self.image_channels = tuple(config.get('IMAGE_CHANNELS', [64] * 4))
        self.window = int(config.get('WINDOW_SIZE', 3))
        self.neighbors = int(config.get('MAX_NEIGHBORS', 8))
        self.radius = float(config.get('NEIGHBOR_RADIUS_M', 1.0))
        self.chunk = int(config.get('CHUNK_SIZE', 256))
        self.dropout = float(config.get('VISUAL_DROPOUT', .1))
        self.seed = int(config.get('SEED', 20261118))
        gain = float(config.get('GAIN_INIT', .1))
        gate = float(config.get('GATE_INIT', .1))
        if (min(self.channels, self.dim, self.heads, self.window, self.neighbors, self.chunk) < 1 or
                self.dim % self.heads or self.window % 2 != 1 or not self.image_channels or
                min(self.image_channels) < 1 or not math.isfinite(self.radius) or self.radius <= 0 or
                not 0 <= self.dropout <= 1 or not 0 < gain < 1 or not 0 < gate < 1):
            raise ValueError('Invalid radar-query visual residual configuration')
        # Construction must not perturb the original detector's initialization.
        with torch.random.fork_rng(devices=[]):
            self.edge_encoder = nn.Sequential(nn.Linear(9, self.dim), nn.SiLU(),
                                               nn.Linear(self.dim, self.dim), nn.SiLU())
            self.local_projection = nn.Sequential(nn.Linear(2 * self.dim + 2, self.dim), nn.SiLU())
            self.query = nn.Linear(self.channels + self.dim, self.dim)
            self.image_projection = nn.ModuleList(nn.Linear(c, self.dim) for c in self.image_channels)
            self.position = nn.Linear(2, self.dim, bias=False)
            self.level_embedding = nn.Parameter(torch.randn(len(self.image_channels), self.dim) * .02)
            self.token_norm = nn.LayerNorm(self.dim)
            self.key = nn.Linear(self.dim, self.dim)
            self.value = nn.Linear(self.dim, self.dim)
            self.output = nn.Linear(self.dim, self.channels)
            self.gate = nn.Sequential(nn.Linear(self.channels + 2 * self.dim + 2, self.dim),
                                      nn.SiLU(), nn.Linear(self.dim, self.channels))
            self.gain_logit = nn.Parameter(torch.tensor(math.log(gain / (1 - gain))))
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.constant_(self.gate[-1].bias, math.log(gate / (1 - gate)))
        self.register_buffer('dropout_step', torch.zeros((), dtype=torch.long))
        self.metrics = {}

    def _local_context(self, xyz, attributes):
        count = len(xyz)
        local, quality = [], []
        ranges = xyz.norm(dim=1)
        directions = F.normalize(xyz, dim=1)
        for start in range(0, count, self.chunk):
            end = min(start + self.chunk, count)
            distance = torch.cdist(xyz[start:end], xyz)
            self_mask = (torch.arange(start, end, device=xyz.device)[:, None]
                         == torch.arange(count, device=xyz.device)[None, :])
            # cdist saves its output for backward when point coordinates carry gradients.
            distance = distance.masked_fill(self_mask, float('inf'))
            k = min(self.neighbors, count)
            nearest, index = distance.topk(k, largest=False)
            valid = torch.isfinite(nearest) & (nearest <= self.radius)
            delta = attributes[index] - attributes[start:end, None]
            cosine = (directions[index] * directions[start:end, None]).sum(-1, keepdim=True)
            edge = torch.cat(((xyz[index] - xyz[start:end, None]) / self.radius,
                (ranges[index] - ranges[start:end, None])[..., None] / self.radius,
                delta / delta.new_tensor([20., 10., 10., 4.]), cosine), -1)
            encoded = self.edge_encoder(edge)
            number = valid.sum(1)
            mean = (encoded * valid[..., None]).sum(1) / number.clamp_min(1)[:, None]
            maximum = encoded.masked_fill(~valid[..., None], torch.finfo(encoded.dtype).min).max(1).values
            maximum = torch.where(number[:, None] > 0, maximum, torch.zeros_like(maximum))
            gap = torch.where(valid.any(1), nearest[:, 0] / self.radius, torch.zeros_like(nearest[:, 0]))
            support = torch.stack((number.to(xyz.dtype) / self.neighbors, gap), 1)
            context = self.local_projection(torch.cat((mean, maximum, support), 1))
            local.append(context * (number > 0)[:, None])
            quality.append(support)
        return torch.cat(local), torch.cat(quality)

    def _tokens(self, uv, maps, image_size, valid_size):
        height, width = image_size
        valid_height, valid_width = valid_size
        radius = self.window // 2
        axis = torch.arange(-radius, radius + 1, device=uv.device, dtype=torch.float32)
        dy, dx = torch.meshgrid(axis, axis, indexing='ij')
        relative = torch.stack((dx.flatten(), dy.flatten()), -1)
        tokens, masks = [], []
        for level, (feature, projection) in enumerate(zip(maps, self.image_projection)):
            fh, fw = feature.shape[-2:]
            stride = uv.new_tensor([(width - 1) / max(fw - 1, 1), (height - 1) / max(fh - 1, 1)])
            sample_uv = uv[:, None] + relative[None] * stride
            valid = (torch.isfinite(sample_uv).all(-1) & (sample_uv[..., 0] >= 0) &
                     (sample_uv[..., 0] <= valid_width - 1) & (sample_uv[..., 1] >= 0) &
                     (sample_uv[..., 1] <= valid_height - 1))
            grid = 2 * torch.nan_to_num(sample_uv) / uv.new_tensor([width - 1, height - 1]) - 1
            sampled = F.grid_sample(feature[None], grid[None], mode='bilinear',
                                    padding_mode='zeros', align_corners=True)[0].permute(1, 2, 0)
            tokens.append(projection(sampled) + self.position(relative / max(radius, 1))[None]
                          + self.level_embedding[level])
            masks.append(valid)
        return self.token_norm(torch.cat(tokens, 1)), torch.cat(masks, 1)

    def forward(self, encoded, points, batch, batch_index):
        """encoded [N,C] post-ReLU; points [N,17], all original measured radar."""
        if encoded.shape != (len(points), self.channels) or points.shape[1] != 17:
            raise ValueError('Misaligned measured radar rows/features')
        if len(points) and not bool((points[:, -2] > .5).all()):
            raise ValueError('Radar queries accept original measured points only')
        zero = encoded.detach().new_zeros(())
        self.metrics = {key: zero.clone() for key in
                        ('valid_points', 'active_points', 'gate_sum', 'residual_squared')}
        self.metrics.update(points=zero + len(points), base_squared=encoded.detach().square().sum())
        if not len(points):
            return encoded
        maps = batch.get('features')
        if not isinstance(maps, (list, tuple)) or len(maps) != len(self.image_channels):
            raise ValueError('Radar queries require ImageVFE multi-scale features')
        maps = [feature[batch_index].float() for feature in maps]
        if any(feature.shape[0] != c for feature, c in zip(maps, self.image_channels)):
            raise ValueError('Radar-query image channel mismatch')
        padded = tuple(batch['images'].shape[-2:])
        valid_size = tuple(map(int, batch['image_shape'][batch_index]))
        if min(*padded, *valid_size) <= 1:
            raise ValueError('Invalid radar-query image size')
        aug = batch['lidar_aug_matrix'][batch_index].float()
        homogeneous = torch.cat((points[:, :3].float(), torch.ones_like(points[:, :1])), 1)
        original = (homogeneous @ torch.linalg.inv(aug).T)[:, :3]
        camera = torch.cat((original, torch.ones_like(original[:, :1])), 1) @ batch['trans_lidar_to_cam'][batch_index].float().T
        projected = camera @ batch['trans_cam_to_img'][batch_index].float().T
        uv = projected[:, :2] / camera[:, 2:3].clamp_min(1e-4)
        center_valid = (torch.isfinite(uv).all(1) & (camera[:, 2] > .1) &
                        (uv[:, 0] >= 0) & (uv[:, 0] < valid_size[1]) &
                        (uv[:, 1] >= 0) & (uv[:, 1] < valid_size[0]))
        if 'flip_x' in batch and bool(batch['flip_x'][batch_index]):
            uv = torch.stack((valid_size[1] - 1 - uv[:, 0], uv[:, 1]), 1)
        local, support = self._local_context(original, points[:, 3:7].float())
        keep = torch.ones(len(points), device=encoded.device, dtype=torch.bool)
        if self.training and self.dropout:
            frame = str(batch.get('frame_id', [str(batch_index)] * batch['batch_size'])[batch_index])
            generator = torch.Generator(device=encoded.device)
            generator.manual_seed((self.seed + int(self.dropout_step) + zlib.crc32(frame.encode())) % (2**63 - 1))
            keep = torch.rand(len(points), device=encoded.device, generator=generator) >= self.dropout
            self.dropout_step.add_(1)
        outputs = []
        for start in range(0, len(points), self.chunk):
            end = min(start + self.chunk, len(points))
            h, l = encoded[start:end], local[start:end]
            tokens, valid = self._tokens(uv[start:end], maps, padded, valid_size)
            valid = valid & center_valid[start:end, None]
            width = self.dim // self.heads
            q = self.query(torch.cat((h, l), 1)).reshape(-1, self.heads, 1, width)
            k = self.key(tokens).reshape(len(h), -1, self.heads, width).transpose(1, 2)
            v = self.value(tokens).reshape(len(h), -1, self.heads, width).transpose(1, 2)
            logits = (q @ k.transpose(-1, -2)) / math.sqrt(width)
            attention = logits.masked_fill(~valid[:, None, None], torch.finfo(logits.dtype).min).softmax(-1)
            attention = attention.masked_fill(~valid[:, None, None], 0)
            context = (attention @ v).reshape(len(h), self.dim)
            quality = torch.stack((support[start:end, 0], valid.float().mean(1)), 1)
            gate = self.gate(torch.cat((h, l, context, quality), 1)).sigmoid()
            available = valid.any(1)
            active = available & keep[start:end]
            residual = self.gain_logit.sigmoid() * gate * self.output(context).tanh()
            residual = residual * active[:, None]
            result = F.relu(h + residual)
            outputs.append(result)
            with torch.no_grad():
                self.metrics['valid_points'] += available.sum()
                self.metrics['active_points'] += active.sum()
                self.metrics['gate_sum'] += (gate * active[:, None]).sum()
                self.metrics['residual_squared'] += (result - h).square().sum()
        return torch.cat(outputs)
