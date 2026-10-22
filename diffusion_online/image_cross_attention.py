"""Local camera conditioning for scalar radar-depth diffusion.

Only radar/image inputs are accepted. Context is prepared once per frame and
reused at every DDIM step and for the direct/weak random-time noise objectives.
"""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from diffusion_debug01.oned_model import DepthDenoiser


class ImageContext(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor
    valid: torch.Tensor
    quality: torch.Tensor

    def select(self, index):
        return ImageContext(*(tensor[index] for tensor in self))


class LocalImageDepthDenoiser(DepthDenoiser):
    """Radar/noisy-state query attending to spatial camera tokens.

    The inherited ``net`` keeps the proxy denoiser's parameter names and
    initialization. A small residual image branch learns conditional refinement.
    No candidate self-attention or LiDAR teacher is introduced.
    """
    def __init__(self, image_channels, hidden_dim=64, num_heads=4,
                 window_size=3, gain_init=0.1):
        super().__init__()
        if (not image_channels or min(image_channels) < 1 or hidden_dim < 1 or
                num_heads < 1 or hidden_dim % num_heads or window_size < 1 or
                window_size % 2 != 1 or not math.isfinite(gain_init) or gain_init <= 0):
            raise ValueError('Invalid local image attention dimensions/window/gain')
        self.image_channels = tuple(image_channels)
        self.hidden_dim, self.num_heads = hidden_dim, num_heads
        self.window_size = window_size
        self.image_projection = nn.ModuleList(nn.Linear(c, hidden_dim) for c in image_channels)
        self.position = nn.Linear(2, hidden_dim, bias=False)
        self.level_embedding = nn.Parameter(torch.empty(len(image_channels), hidden_dim))
        nn.init.normal_(self.level_embedding, std=0.02)
        self.token_norm = nn.LayerNorm(hidden_dim)
        self.key_projection = nn.Linear(hidden_dim, hidden_dim)
        self.value_projection = nn.Linear(hidden_dim, hidden_dim)
        self.query_projection = nn.Sequential(
            nn.Linear(65 + 1 + 16, hidden_dim), nn.SiLU(), nn.LayerNorm(hidden_dim))
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.image_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        # Nonzero, small gain allows Q/K/V to receive gradients from the first update.
        self.image_gain = nn.Parameter(torch.tensor(float(gain_init)))
        self.register_buffer('time_frequencies', torch.exp(torch.linspace(0, math.log(1000), 8)))

    def prepare_image_context(self, feature_maps, uv, image_size, valid_image_size,
                              quality, drop_image=False):
        """Sample a window in each level, respecting image flip and batch padding.

        ``uv`` is already in the augmented image frame. ``image_size`` is the
        padded input H/W; valid_image_size is this frame's unpadded H/W. Offsets
        are feature-map pixels. Projection uses the same align_corners=True
        convention as the existing late-fusion image sampler.
        """
        if len(feature_maps) != len(self.image_channels):
            raise ValueError('Image attention feature level count differs from IMAGE_CHANNELS')
        height, width = image_size
        valid_height, valid_width = valid_image_size
        if min(height, width, valid_height, valid_width) <= 1:
            raise ValueError('Image attention requires image dimensions greater than one')
        radius = self.window_size // 2
        offsets = torch.arange(-radius, radius + 1, device=uv.device, dtype=torch.float32)
        dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
        relative = torch.stack((dx.flatten(), dy.flatten()), -1)
        position = self.position(relative / max(radius, 1))
        tokens, masks = [], []
        for level, (feature, channels, projection) in enumerate(zip(
                feature_maps, self.image_channels, self.image_projection)):
            if feature.ndim != 3 or feature.shape[0] != channels:
                raise ValueError('Image attention feature channel/shape mismatch')
            fh, fw = feature.shape[-2:]
            stride = uv.new_tensor([(width - 1) / max(fw - 1, 1),
                                    (height - 1) / max(fh - 1, 1)])
            sample_uv = uv[:, None, :].float() + relative[None] * stride
            valid = ((sample_uv[..., 0] >= 0) & (sample_uv[..., 0] <= valid_width - 1) &
                     (sample_uv[..., 1] >= 0) & (sample_uv[..., 1] <= valid_height - 1))
            grid = 2 * sample_uv / uv.new_tensor([width - 1, height - 1]) - 1
            sampled = F.grid_sample(feature[None].float(), grid[None], mode='bilinear',
                                    padding_mode='zeros', align_corners=True)[0].permute(1, 2, 0)
            tokens.append(projection(sampled) + position[None] + self.level_embedding[level])
            masks.append(valid)
        tokens = self.token_norm(torch.cat(tokens, dim=1))
        valid = torch.cat(masks, dim=1)
        if drop_image:
            valid = torch.zeros_like(valid)
        return ImageContext(self.key_projection(tokens), self.value_projection(tokens),
                            valid, quality.float().clamp(0, 1))

    def forward(self, noisy, normalized_time, condition, image_context):
        phase = normalized_time[:, None] * self.time_frequencies[None]
        time = torch.cat((phase.sin(), phase.cos()), dim=1)
        query = self.query_projection(torch.cat((condition, noisy[:, None], time), dim=1))
        count, length = image_context.valid.shape
        head_width = self.hidden_dim // self.num_heads
        q = query.reshape(count, self.num_heads, 1, head_width)
        k = image_context.key.reshape(count, length, self.num_heads, head_width).transpose(1, 2)
        v = image_context.value.reshape(count, length, self.num_heads, head_width).transpose(1, 2)
        valid = image_context.valid[:, None, None, :]
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(head_width)
        # Finite masking + explicit zeroing keeps empty/OOB/dropped windows finite.
        weights = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(-1)
        weights = weights.masked_fill(~valid, 0)
        attended = (weights @ v).reshape(count, self.hidden_dim)
        image_update = self.image_head(self.output_norm(query + self.output_projection(attended))).squeeze(1)
        available = image_context.valid.any(dim=1).to(image_update.dtype) * image_context.quality
        return super().forward(noisy, normalized_time, condition) + self.image_gain * available * image_update
