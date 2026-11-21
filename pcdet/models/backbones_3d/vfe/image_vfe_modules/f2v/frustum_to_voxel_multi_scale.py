import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .frustum_grid_generator import FrustumGridGenerator
from .sampler import Sampler
from diffusion_online.image_depth_supervision import reflect_image_sampling_grid


class FrustumToVoxelMultiScale(nn.Module):

    def __init__(self, model_cfg, grid_size, pc_range, disc_cfg, 
                 use_depth=True, feature_num=None, fuse_mode=None,
                 in_channels=None, out_channels=None, **kwargs):
        """
        Initializes module to transform frustum features to voxel features via 3D transformation and sampling
        Args:
            model_cfg: EasyDict, Module configuration
            grid_size: [X, Y, Z], Voxel grid size
            pc_range: [x_min, y_min, z_min, x_max, y_max, z_max], Voxelization point cloud range (m)
            disc_cfg: EasyDict, Depth discretiziation configuration
        """
        assert feature_num is not None
        super().__init__()
        self.model_cfg = model_cfg
        self.grid_size = grid_size
        self.pc_range = pc_range
        self.disc_cfg = disc_cfg
        self.bev_augment = self.model_cfg.get('BEV_AUG', False)
        self.grid_generator = FrustumGridGenerator(grid_size=grid_size,
                                                   pc_range=pc_range,
                                                   disc_cfg=disc_cfg,
                                                   bev_aug=self.bev_augment)
        self.sampler = Sampler(**model_cfg.SAMPLER)
        self.use_depth = use_depth
        self.feature_num = feature_num
        self.fuse_mode = fuse_mode
        self.in_channels = in_channels * feature_num
        self.out_channels = out_channels
        self.use_checkpoint = self.model_cfg.get('USE_CHECKPOINT', False)
        self.factorized_depth = bool(self.model_cfg.get('FACTORIZED_DEPTH', False))
        self.depth_channel_chunk = int(self.model_cfg.get('DEPTH_CHANNEL_CHUNK', 16))
        if self.depth_channel_chunk < 1:
            raise ValueError('DEPTH_CHANNEL_CHUNK must be positive')
        self.image_flip_aware = bool(self.model_cfg.get('IMAGE_FLIP_AWARE', False))
        if self.factorized_depth and (not self.use_depth or self.fuse_mode != 'CONCAT'):
            raise ValueError('FACTORIZED_DEPTH requires USE_DEPTH and CONCAT fusion')
        if self.fuse_mode == 'CONCAT':
            assert self.in_channels is not None
            assert self.out_channels is not None
            self.channel_reduce = nn.Sequential(
                nn.Conv3d(self.in_channels, self.out_channels, (1, 1, 1)),
                nn.BatchNorm3d(num_features=self.out_channels),
                nn.ReLU(inplace=True)
            )

    def sample_and_project_feature(self, grid, feature, weight, bias):
        if not self.use_depth:
            feature = feature.unsqueeze(2)
        sampled = self.sampler(input_features=feature, grid=grid)
        # A 1x1x1 convolution is a per-voxel matrix multiplication. Project
        # before permuting XYZ to ZYX to avoid cuDNN's large temporary buffers
        # for the non-contiguous sampled volume (also rebuilt in backward).
        projected = torch.matmul(weight[:, :, 0, 0, 0], sampled.flatten(2))
        if bias is not None:
            projected = projected + bias.to(projected.dtype).view(1, -1, 1)
        projected = projected.view(sampled.shape[0], weight.shape[0], *sampled.shape[2:])
        # The concat accumulator mutates its first checkpoint output. Return
        # owned storage instead of a view of CheckpointFunction's output.
        return projected.permute(0, 1, 4, 3, 2).contiguous()

    def sample_depth_and_project_feature(self, grid, feature, depth_logits, weight, bias):
        if depth_logits.shape[-2:] != feature.shape[-2:]:
            depth_logits = F.interpolate(depth_logits, feature.shape[-2:], mode='bilinear',
                                         align_corners=False)
        probabilities = F.softmax(depth_logits.float(), dim=1)[:, :-1].to(feature.dtype)
        frustum = feature.unsqueeze(2) * probabilities.unsqueeze(1)
        sampled = self.sampler(input_features=frustum, grid=grid)
        # A 1x1x1 convolution is a per-voxel matrix multiplication. Apply it
        # before the XYZ->ZYX permutation, avoiding cuDNN's large FP32 workspace
        # and algorithm limits during post-training evaluation on 11 GiB GPUs.
        projected = torch.matmul(weight[:, :, 0, 0, 0], sampled.flatten(2))
        if bias is not None:
            projected = projected + bias.to(projected.dtype).view(1, -1, 1)
        projected = projected.view(sampled.shape[0], weight.shape[0], *sampled.shape[2:])
        return projected.permute(0, 1, 4, 3, 2)

    def sample_and_project_concat(self, grid, *features, depth_logits=None):
        """Rebuild a scale/channel chunk at a time, including the depth lift."""
        conv = self.channel_reduce[0]
        reduced = None
        channel_offset = 0
        use_checkpoint = self.use_checkpoint and self.training and torch.is_grad_enabled()

        for scale_feature in features:
            chunks = (scale_feature.split(self.depth_channel_chunk, dim=1)
                      if depth_logits is not None else (scale_feature,))
            for feature in chunks:
                channel_count = feature.shape[1]
                weight = conv.weight[:, channel_offset:channel_offset + channel_count]
                bias = conv.bias if reduced is None else None
                if depth_logits is not None:
                    arguments = (grid, feature, depth_logits, weight, bias)
                    if use_checkpoint:
                        part = checkpoint(self.sample_depth_and_project_feature, *arguments,
                                          preserve_rng_state=False)
                    else:
                        part = self.sample_depth_and_project_feature(*arguments)
                elif use_checkpoint:
                    part = checkpoint(self.sample_and_project_feature, grid, feature, weight, bias,
                                      preserve_rng_state=False)
                else:
                    part = self.sample_and_project_feature(grid, feature, weight, bias)
                if reduced is None:
                    # The matrix projection returns a permuted view. Own the
                    # accumulator storage before later in-place additions;
                    # checkpoint outputs that are views cannot be mutated.
                    reduced = part.clone() if depth_logits is not None and use_checkpoint else part
                    del part
                else:
                    reduced.add_(part)
                    del part
                channel_offset += channel_count

        if channel_offset != conv.in_channels:
            raise RuntimeError(
                f'Expected {conv.in_channels} concatenated channels, got {channel_offset}'
            )
        return reduced

    def finish_concat_features(self, reduced):
        # BatchNorm must stay outside checkpointing: recomputation during
        # backward must not update its running statistics a second time.
        norm, activation = self.channel_reduce[1], self.channel_reduce[2]
        return activation(norm(reduced))

    def forward(self, batch_dict):
        """
        Generates voxel features via 3D transformation and sampling
        Args:
            batch_dict:
                frustum_features: (B, C, D, H_image, W_image), Image frustum features
                lidar_to_cam: (B, 4, 4), LiDAR to camera frame transformation
                cam_to_img: (B, 3, 4), Camera projection matrix
                image_shape: (B, 2), Image shape [H, W]
        Returns:
            batch_dict:
                voxel_features: (B, C, Z, Y, X), Image voxel features
        """
        # Generate sampling grid for frustum volume
        grid = self.grid_generator(lidar_to_cam=batch_dict["trans_lidar_to_cam"],
                                   cam_to_img=batch_dict["trans_cam_to_img"], # Lidar-X*Y*Z  [pixel-uv, depth] [W, H, D]
                                   image_shape=batch_dict["image_shape"],
                                   bda=batch_dict['lidar_aug_matrix'])  # (B, X_D, Y_W, Z_H, 3) [2, 160, 160, 16, 3]
        if self.image_flip_aware and 'flip_x' in batch_dict:
            grid = reflect_image_sampling_grid(grid, batch_dict['image_shape'], batch_dict['flip_x'])

        # # DEBUG code
        # print("debug code!")
        # batch_dict["features"][0][0, 0, :, :] = 0
        # batch_dict["features"][0][0, 0, 50:70, 220:260] = 1
        # batch_dict["features"][1][0, 0, :, :] = 0
        # batch_dict["features"][1][0, 0, 25:35, 110:130] = 1
        # batch_dict["features"][2][0, 0, :, :] = 0
        # batch_dict["features"][2][0, 0, 25:35, 110:130] = 1
        # batch_dict["features"][3][0, 0, :, :] = 0
        # batch_dict["features"][3][0, 0, 25:35, 110:130] = 1

        source_key = "frustum_features" if self.use_depth and not self.factorized_depth else "features"
        source_features = batch_dict[source_key]

        if self.fuse_mode == 'CONCAT':
            depth_logits = batch_dict['image_depth_logits'] if self.factorized_depth else None
            reduced = self.sample_and_project_concat(grid, *source_features, depth_logits=depth_logits)
            voxel_features = self.finish_concat_features(reduced)
        else:
            voxel_features = []
            for feature in source_features:
                if not self.use_depth:
                    feature = feature.unsqueeze(2)
                voxel_features.append(
                    self.sampler(input_features=feature, grid=grid).permute(0, 1, 4, 3, 2)
                )

        if self.use_depth:
            batch_dict.pop('image_depth_logits' if self.factorized_depth else 'frustum_features')

        if self.fuse_mode == 'ADD':
            voxel_features = torch.stack(voxel_features) # [4,1,64,31,320,320]
            voxel_features = torch.sum(voxel_features, dim=0) # [1,64,31,320,320]
        elif self.fuse_mode != 'CONCAT':
            raise NotImplementedError
        
        # print("debug")
        # from matplotlib import pyplot as plt
        # for idx, feat in enumerate(voxel_features):
        #     heatmap = feat[0][0].sum(dim=0)
        #     plt.imshow(heatmap.cpu().detach().numpy())
        #     plt.savefig(f'{idx}.png')


        batch_dict["voxel_features"] = voxel_features
        return batch_dict
