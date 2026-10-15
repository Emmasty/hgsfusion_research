"""Radar-query local cross-attention for the final camera/radar BEV fusion."""

import torch
from torch import nn
from torch.nn import functional as F


class FusionAfterBEVLocalAttention(nn.Module):
    def __init__(self, model_cfg, num_bev_features, image_in_channels,
                 image_out_channels, radar_in_channels, radar_out_channels,
                 **kwargs):
        super().__init__()
        if isinstance(image_in_channels, (list, tuple)):
            image_in_channels = sum(image_in_channels)

        self.num_bev_features = int(num_bev_features)
        self.feature_name = model_cfg.get('OUTPUT_FEATURE', 'spatial_features_2d')
        self.attention_dim = int(model_cfg.get('ATTENTION_DIM', 128))
        self.num_heads = int(model_cfg.get('NUM_HEADS', 4))
        self.window_size = int(model_cfg.get('WINDOW_SIZE', 3))
        if self.attention_dim % self.num_heads:
            raise ValueError('ATTENTION_DIM must be divisible by NUM_HEADS')
        if self.window_size < 1 or self.window_size % 2 != 1:
            raise ValueError('WINDOW_SIZE must be a positive odd number')
        if self.num_bev_features != image_out_channels + radar_out_channels:
            raise ValueError('NUM_BEV_FEATURES must equal IMAGE_OUT_CHANNELS + RADAR_OUT_CHANNELS')

        # Radar asks which nearby camera features are useful at each BEV cell.
        self.query = nn.Conv2d(radar_in_channels, self.attention_dim, 1, bias=False)
        self.key = nn.Conv2d(image_in_channels, self.attention_dim, 1, bias=False)
        self.value = nn.Conv2d(image_in_channels, self.attention_dim, 1, bias=False)
        # The one-cycle optimizer collects parameters from leaf modules. Keep
        # these learnable scalars in a child module so they enter the optimizer.
        self.attention_parameters = nn.ParameterDict({
            'relative_bias': nn.Parameter(torch.zeros(self.num_heads, self.window_size ** 2)),
            'gain': nn.Parameter(torch.tensor(float(model_cfg.get('ATTENTION_GAIN_INIT', 0.1)))),
        })

        # Both modalities retain a direct path, including camera-only cells.
        self.image_residual = nn.Conv2d(image_in_channels, self.num_bev_features, 1)
        self.radar_residual = nn.Conv2d(radar_in_channels, self.num_bev_features, 1)
        self.context_out = nn.Conv2d(self.attention_dim, self.num_bev_features, 1)
        self.output_norm = nn.BatchNorm2d(self.num_bev_features)
        self.output_act = nn.ReLU(inplace=True)

    def _local_attention(self, radar_features, image_features):
        batch_size, _, height, width = radar_features.shape
        head_dim = self.attention_dim // self.num_heads
        query = self.query(radar_features).reshape(batch_size, self.num_heads,
                                                    head_dim, height, width)
        key = self.key(image_features)
        value = self.value(image_features)

        # Shifted views avoid materializing a large [B, C, window^2, H, W] tensor.
        radius = self.window_size // 2
        key = F.pad(key, (radius, radius, radius, radius))
        value = F.pad(value, (radius, radius, radius, radius))
        valid = F.pad(torch.ones((1, 1, height, width), device=query.device,
                                 dtype=torch.bool), (radius, radius, radius, radius))
        positions = [(dy + radius, dx + radius)
                     for dy in range(-radius, radius + 1)
                     for dx in range(-radius, radius + 1)]

        logits = []
        scale = head_dim ** -0.5
        for index, (y, x) in enumerate(positions):
            local_key = key[:, :, y:y + height, x:x + width].reshape(
                batch_size, self.num_heads, head_dim, height, width)
            score = (query * local_key).sum(dim=2) * scale
            score = score + self.attention_parameters['relative_bias'][:, index][None, :, None, None]
            score = score.masked_fill(~valid[:, :, y:y + height, x:x + width],
                                      torch.finfo(score.dtype).min)
            logits.append(score)
        weights = torch.stack(logits, dim=2).softmax(dim=2)

        context = torch.zeros_like(query)
        for index, (y, x) in enumerate(positions):
            local_value = value[:, :, y:y + height, x:x + width].reshape(
                batch_size, self.num_heads, head_dim, height, width)
            context = context + weights[:, :, index].unsqueeze(2) * local_value
        return context.reshape(batch_size, self.attention_dim, height, width)

    def forward(self, batch_dict):
        image_features = batch_dict['spatial_features']
        radar_features = batch_dict['pillar_features_scattered']
        # QK products and softmax are especially sensitive to half-precision
        # overflow. Keep this small final fusion stage in float32 under AMP.
        with torch.cuda.amp.autocast(enabled=False):
            image_features = image_features.float()
            radar_features = radar_features.float()
            if image_features.shape[-2:] != radar_features.shape[-2:]:
                image_features = F.interpolate(image_features, size=radar_features.shape[-2:],
                                               mode='bilinear', align_corners=False)
            context = self._local_attention(radar_features, image_features)
            fused = (self.image_residual(image_features)
                     + self.radar_residual(radar_features)
                     + self.attention_parameters['gain'] * self.context_out(context))
            batch_dict[self.feature_name] = self.output_act(self.output_norm(fused))
        return batch_dict
