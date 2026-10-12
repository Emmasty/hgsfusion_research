"""Joint residual diffusion conditioned on every radar point in an instance."""

import torch
from torch import nn
from torch.nn import functional as F


MODES = ("anchor_pointwise", "radar_pointwise", "radar_joint")


class InstanceDepthDenoiser(nn.Module):
    def __init__(self, width=64, heads=4, mode="radar_joint"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.radar_encoder = (nn.Sequential(nn.Linear(10, width), nn.SiLU(),
                                            nn.Linear(width, width))
                              if mode != "anchor_pointwise" else None)
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(32, 16), nn.SiLU())
        self.candidate_encoder = nn.Sequential(nn.Linear(28 + 16 + 2, width),
                                               nn.SiLU(), nn.Linear(width, width))
        self.radar_attention = (nn.MultiheadAttention(width, heads, batch_first=True)
                                if mode != "anchor_pointwise" else None)
        self.candidate_attention = (nn.MultiheadAttention(width, heads, batch_first=True)
                                    if mode == "radar_joint" else None)
        self.norm1 = nn.LayerNorm(width) if mode != "anchor_pointwise" else None
        self.norm2 = nn.LayerNorm(width) if mode == "radar_joint" else None
        self.output = nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                    nn.Linear(width, 1))

    def forward(self, radar, radar_mask, features, patches, candidate_mask,
                noisy_residual, time):
        batch, count = features.shape[:2]
        rgb = patches.reshape(batch * count, *patches.shape[2:]).float().div(255)
        visual = self.image_encoder(rgb).reshape(batch, count, -1)
        t = time[:, None, None].expand(batch, count, 1)
        token = self.candidate_encoder(torch.cat((features, visual, noisy_residual, t), dim=-1))
        if self.radar_encoder is not None:
            radar_token = self.radar_encoder(radar)
            # Global mean guarantees all assigned radar returns contribute;
            # attention supplies a candidate-specific weighting of the set.
            weight = radar_mask.unsqueeze(-1)
            global_radar = ((radar_token * weight).sum(dim=1, keepdim=True) /
                            weight.sum(dim=1, keepdim=True).clamp_min(1))
            attended, _ = self.radar_attention(token, radar_token, radar_token,
                                               key_padding_mask=~radar_mask,
                                               need_weights=False)
            token = self.norm1(token + attended + global_radar)
        if self.candidate_attention is not None:
            related, _ = self.candidate_attention(token, token, token,
                                                   key_padding_mask=~candidate_mask,
                                                   need_weights=False)
            token = self.norm2(token + related)
        return self.output(token) * candidate_mask.unsqueeze(-1)


class InstanceDepthSchedule(nn.Module):
    def __init__(self, timesteps=100):
        super().__init__()
        beta = torch.linspace(1e-4, 0.1, timesteps)
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, dim=0))

    def loss(self, model, radar, radar_mask, features, patches, candidate_mask,
             clean, anchor_depth, lidar_depth, clean_weight=0.5,
             metric_weight=0.5, return_terms=False):
        if clean_weight < 0 or metric_weight < 0:
            raise ValueError("loss weights must be nonnegative")
        batch = len(features)
        t = torch.randint(len(self.alpha_bar), (batch,), device=clean.device)
        alpha = self.alpha_bar[t, None, None]
        noise = torch.randn_like(clean)
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
        predicted = model(radar, radar_mask, features, patches, candidate_mask,
                          noisy, t.float() / (len(self.alpha_bar) - 1))
        valid = candidate_mask.unsqueeze(-1)
        noise_loss = ((predicted - noise).square() * valid).sum() / valid.sum()
        x0 = (noisy - (1 - alpha).sqrt() * predicted) / alpha.sqrt()
        log_depth_loss = F.smooth_l1_loss(x0[valid], clean[valid], beta=0.1)
        # Supervise metric camera depth against LiDAR. Bound only the exponent
        # during training for numerical stability; high-noise steps receive less
        # metric weight, while the noise objective remains active at all steps.
        z0 = anchor_depth * torch.exp(x0.clamp(-3, 3))
        metric_error = F.smooth_l1_loss(z0 / 10, lidar_depth / 10,
                                        beta=0.1, reduction="none")
        metric_depth_loss = (metric_error * valid * alpha).sum() / valid.sum()
        total = noise_loss + clean_weight * log_depth_loss + metric_weight * metric_depth_loss
        if return_terms:
            return total, (noise_loss.detach(), log_depth_loss.detach(),
                           metric_depth_loss.detach())
        return total

    @torch.no_grad()
    def sample(self, model, radar, radar_mask, features, patches, candidate_mask,
               steps=8):
        if steps < 1 or steps > len(self.alpha_bar):
            raise ValueError(f"steps must be in [1, {len(self.alpha_bar)}]")
        times = torch.linspace(len(self.alpha_bar) - 1, 0, steps,
                               device=features.device).round().long().unique_consecutive()
        if times[-1] != 0:
            times = torch.cat((times, times.new_zeros(1)))
        x = torch.randn((*features.shape[:2], 1), device=features.device)
        x *= candidate_mask.unsqueeze(-1)
        for index, t in enumerate(times):
            alpha = self.alpha_bar[t]
            normalized_t = torch.full((len(features),), t.item() / (len(self.alpha_bar) - 1),
                                      device=features.device)
            predicted = model(radar, radar_mask, features, patches, candidate_mask,
                              x, normalized_t)
            clean = (x - (1 - alpha).sqrt() * predicted) / alpha.sqrt()
            if index + 1 == len(times):
                x = clean
            else:
                next_alpha = self.alpha_bar[times[index + 1]]
                x = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * predicted
            x *= candidate_mask.unsqueeze(-1)
        return x
