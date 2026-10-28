import torch
import torch.nn as nn


from .balancer import Balancer
from pcdet.utils import transform_utils

try:
    from kornia.losses.focal import FocalLoss
except:
    pass 
    # print('Warning: kornia is not installed. This package is only required by CaDDN')

    
class DDNLoss(nn.Module):

    def __init__(self,
                 weight,
                 alpha,
                 gamma,
                 disc_cfg,
                 fg_weight,
                 bg_weight,
                 downsample_factor,
                 sparse_valid_only=False):
        """
        Initializes DDNLoss module
        Args:
            weight: float, Loss function weight
            alpha: float, Alpha value for Focal Loss
            gamma: float, Gamma value for Focal Loss
            disc_cfg: dict, Depth discretiziation configuration
            fg_weight: float, Foreground loss weight
            bg_weight: float, Background loss weight
            downsample_factor: int, Depth map downsample factor
        """
        super().__init__()
        self.disc_cfg = disc_cfg
        self.sparse_valid_only = bool(sparse_valid_only)
        self.balancer = Balancer(downsample_factor=downsample_factor,
                                 fg_weight=fg_weight,
                                 bg_weight=bg_weight)

        # Set loss function
        self.alpha = alpha
        self.gamma = gamma
        self.loss_func = FocalLoss(alpha=self.alpha, gamma=self.gamma, reduction="none")
        self.weight = weight

    def forward(self, depth_logits, depth_maps, gt_boxes2d):
        """
        Gets DDN loss
        Args:
            depth_logits: (B, D+1, H, W), Predicted depth logits
            depth_maps: (B, H, W), Depth map [m]
            gt_boxes2d: torch.Tensor (B, N, 4), 2D box labels for foreground/background balancing
        Returns:
            loss: (1), Depth distribution network loss
            tb_dict: dict[float], All losses to log in tensorboard
        """
        tb_dict = {}

        # Bin depth map to create target
        depth_target = transform_utils.bin_depths(depth_maps, **self.disc_cfg, target=True)

        # Compute loss
        # Keep focal/log operations in FP32 under mixed precision.
        loss = self.loss_func(depth_logits.float(), depth_target)

        # Compute foreground/background balancing
        valid = None
        if self.sparse_valid_only:
            valid = (torch.isfinite(depth_maps) & (depth_maps > 0) &
                     (depth_target < self.disc_cfg['num_bins']))
        loss, tb_dict = self.balancer(loss=loss, gt_boxes2d=gt_boxes2d, valid_mask=valid)

        # Final loss
        loss *= self.weight
        tb_dict.update({"ddn_loss": loss.item()})
        if valid is not None:
            tb_dict.update(image_depth_valid_count=int(valid.sum()),
                           image_depth_valid_fraction=float(valid.float().mean()))

        return loss, tb_dict
