"""A tiny conditional diffusion model for camera depth residuals."""

import torch
from torch import nn


class DepthDenoiser(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(30, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, condition, noisy_depth, time):
        return self.net(torch.cat((condition, noisy_depth, time[:, None]), dim=1))


class DepthSchedule(nn.Module):
    def __init__(self, timesteps=100):
        super().__init__()
        beta = torch.linspace(1e-4, 0.1, timesteps)
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, dim=0))

    def loss(self, model, condition, clean, patches=None):
        t = torch.randint(len(self.alpha_bar), (len(clean),), device=clean.device)
        a = self.alpha_bar[t, None]
        noise = torch.randn_like(clean)
        noisy = a.sqrt() * clean + (1 - a).sqrt() * noise
        normalized_t = t.float() / (len(self.alpha_bar) - 1)
        predicted = (model(condition, noisy, normalized_t, patches)
                     if patches is not None else model(condition, noisy, normalized_t))
        return torch.nn.functional.mse_loss(predicted, noise)

    @torch.no_grad()
    def sample(self, model, condition, steps=8, patches=None):
        if steps < 1 or steps > len(self.alpha_bar):
            raise ValueError(f"steps must be in [1, {len(self.alpha_bar)}]")
        times = torch.linspace(len(self.alpha_bar) - 1, 0, steps,
                               device=condition.device).round().long().unique_consecutive()
        if times[-1] != 0:
            times = torch.cat((times, times.new_zeros(1)))
        x = torch.randn((len(condition), 1), device=condition.device)
        for index, t in enumerate(times):
            a = self.alpha_bar[t]
            batch_t = torch.full((len(condition),), t.item() / (len(self.alpha_bar) - 1),
                                 device=condition.device)
            predicted_noise = (model(condition, x, batch_t, patches)
                               if patches is not None else model(condition, x, batch_t))
            clean = (x - (1 - a).sqrt() * predicted_noise) / a.sqrt()
            if index + 1 == len(times):
                x = clean
            else:
                next_a = self.alpha_bar[times[index + 1]]
                x = next_a.sqrt() * clean + (1 - next_a).sqrt() * predicted_noise
        return x
