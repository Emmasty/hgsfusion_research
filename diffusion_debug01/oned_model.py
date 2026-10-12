"""Scalar camera-depth residual diffusion around a frozen radar-camera teacher."""

import torch
from torch import nn
from torch.nn import functional as F


SCALE_M = 2.0


class DepthDenoiser(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        # Frozen teacher feature: 64, teacher depth shift: 1, noisy residual: 1, time: 1.
        self.net = nn.Sequential(nn.Linear(width + 3, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 1))

    def forward(self, noisy, normalized_time, condition):
        return self.net(torch.cat((condition, noisy[:, None],
                                   normalized_time[:, None]), dim=1)).squeeze(1)


class DepthSchedule(nn.Module):
    def __init__(self, timesteps=100):
        super().__init__()
        beta = torch.linspace(1e-4, 0.1, timesteps)
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, dim=0))

    def loss(self, denoiser, condition, proxy_depth_shift, prior_depth,
             lidar_depth, depth_weight=0.1):
        n = len(proxy_depth_shift)
        t = torch.randint(len(self.alpha_bar), (n,), device=proxy_depth_shift.device)
        alpha = self.alpha_bar[t]
        x0 = proxy_depth_shift.detach() / SCALE_M
        noise = torch.randn_like(x0)
        xt = alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise
        prediction = denoiser(xt, t.float() / (len(self.alpha_bar) - 1), condition)
        noise_loss = F.mse_loss(prediction, noise)
        clean = (xt - (1 - alpha).sqrt() * prediction) / alpha.sqrt()
        z_pred = prior_depth + SCALE_M * clean
        depth_loss = (F.smooth_l1_loss(z_pred, lidar_depth, beta=1,
                                      reduction="none") * alpha).mean()
        return noise_loss + depth_weight * depth_loss, noise_loss.detach(), depth_loss.detach()

    @torch.no_grad()
    def sample(self, denoiser, condition, steps=8):
        if not 1 <= steps <= len(self.alpha_bar):
            raise ValueError("invalid DDIM step count")
        times = torch.linspace(len(self.alpha_bar) - 1, 0, steps,
                               device=condition.device).round().long().unique_consecutive()
        if times[-1] != 0:
            times = torch.cat((times, times.new_zeros(1)))
        x = torch.randn(len(condition), device=condition.device)
        for index, t in enumerate(times):
            alpha = self.alpha_bar[t]
            normalized = torch.full((len(condition),), t.item() / (len(self.alpha_bar) - 1),
                                    device=condition.device)
            eps = denoiser(x, normalized, condition)
            clean = (x - (1 - alpha).sqrt() * eps) / alpha.sqrt()
            if index + 1 == len(times):
                x = clean
            else:
                next_alpha = self.alpha_bar[times[index + 1]]
                x = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * eps
        return SCALE_M * x
