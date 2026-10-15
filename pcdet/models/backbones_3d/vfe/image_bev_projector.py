"""Project camera voxel features to BEV without radar occupancy synchronization."""

import torch.nn as nn
import torch.nn.functional as F


class ImageBEVProjector(nn.Module):
    def __init__(self, model_cfg, point_cloud_range, voxel_size):
        super().__init__()
        heights = round((point_cloud_range[5] - point_cloud_range[2]) / voxel_size[2])
        self.heights = int(heights)
        self.input_channels = int(model_cfg.INPUT_CHANNELS)
        self.output_channels = int(model_cfg.OUTPUT_CHANNELS)
        self.chunk_size = int(model_cfg.get('CHANNEL_CHUNK_SIZE', 16))
        self.conv = nn.Conv2d(self.input_channels * self.heights,
                              self.output_channels, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(self.output_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, batch_dict):
        voxel = batch_dict['voxel_features']
        batch_size, channels, heights, _, _ = voxel.shape
        if channels != self.input_channels or heights != self.heights:
            raise ValueError(f'Expected camera voxel shape (B, {self.input_channels}, '
                             f'{self.heights}, H, W), got {tuple(voxel.shape)}')
        # Summing channel chunks avoids materializing a very wide flattened
        # image voxel volume. This is only the view collapse, not DSM gating.
        bev = None
        for start in range(0, channels, self.chunk_size):
            end = min(start + self.chunk_size, channels)
            weight = self.conv.weight[:, start * heights:end * heights]
            part = F.conv2d(voxel[:, start:end].reshape(batch_size, -1, *voxel.shape[-2:]),
                            weight, bias=None)
            bev = part if bev is None else bev + part
        batch_dict['spatial_features'] = self.activation(self.norm(bev))
        return batch_dict
