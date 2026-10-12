"""A LiDAR-depth-trained teacher and its conditional 3D proxy-residual diffusion."""

import torch
from torch import nn
from torch.nn import functional as F

# The condition layout is fixed by radar_prior_data.make_candidates(). Keeping
# its width local lets the detector load the pilot weights without data helpers.
FEATURE_DIM = 23


RESIDUAL_SCALE_M = 2.0


class BaseDepthModel(nn.Module):
    def __init__(self, width=64, max_depth_shift_m=5.0):
        super().__init__()
        self.max_depth_shift_m = max_depth_shift_m
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1), nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.condition = nn.Sequential(nn.Linear(FEATURE_DIM + 16, width),
                                       nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.depth_head = nn.Linear(width, 1)

    def encode(self, features, patches, drop_image=False):
        visual = self.image_encoder(patches.float() / 255)
        visual = visual * features[:, 22:23].clamp(0, 1)
        if drop_image:
            visual = torch.zeros_like(visual)
            features = features.clone()
            features[:, 21] = 0  # score-weighted mask support
        return self.condition(torch.cat((features, visual), dim=1))

    def forward(self, features, patches, prior_depth, drop_image=False):
        condition = self.encode(features, patches, drop_image)
        shift = self.depth_head(condition).squeeze(1).tanh() * self.max_depth_shift_m
        depth = (prior_depth + shift).clamp_min(0.1)
        return condition, depth, depth - prior_depth


class ResidualDenoiser(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        # The extra scalar is the frozen teacher's predicted depth shift.
        self.net = nn.Sequential(nn.Linear(width + 1 + 3 + 1, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 3))

    def forward(self, noisy, time, condition):
        return self.net(torch.cat((noisy, time[:, None], condition), dim=1))


class ResidualSchedule(nn.Module):
    def __init__(self, timesteps=100):
        super().__init__()
        beta = torch.linspace(1e-4, 0.1, timesteps)
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, dim=0))

    def loss(self, denoiser, condition, proxy_xyz, prior_depth, lidar_depth,
             camera_z_axis, depth_weight=0.1):
        """Noise target is teacher proxy; LiDAR enters only the metric-depth term."""
        batch = len(proxy_xyz)
        t = torch.randint(len(self.alpha_bar), (batch,), device=proxy_xyz.device)
        alpha = self.alpha_bar[t, None]
        x0 = proxy_xyz / RESIDUAL_SCALE_M
        noise = torch.randn_like(x0)
        noisy = alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise
        predicted_noise = denoiser(noisy, t.float() / (len(self.alpha_bar) - 1), condition)
        noise_loss = F.mse_loss(predicted_noise, noise)
        clean = (noisy - (1 - alpha).sqrt() * predicted_noise) / alpha.sqrt()
        predicted_depth = prior_depth + (clean * RESIDUAL_SCALE_M * camera_z_axis).sum(1)
        metric_loss = (F.smooth_l1_loss(predicted_depth, lidar_depth, beta=1,
                                       reduction="none") * alpha[:, 0]).mean()
        return noise_loss + depth_weight * metric_loss, noise_loss.detach(), metric_loss.detach()

    @torch.no_grad()
    def sample(self, denoiser, condition, steps=8):
        if not 1 <= steps <= len(self.alpha_bar):
            raise ValueError("steps outside diffusion schedule")
        times = torch.linspace(len(self.alpha_bar) - 1, 0, steps,
                               device=condition.device).round().long().unique_consecutive()
        if times[-1] != 0:
            times = torch.cat((times, times.new_zeros(1)))
        x = torch.randn((len(condition), 3), device=condition.device)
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
        return x * RESIDUAL_SCALE_M
