"""Condition a small depth denoiser on the candidate pixel's RGB patch."""

import torch
from torch import nn


class ImageDepthDenoiser(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(32, 16), nn.SiLU(),
        )
        self.denoiser = nn.Sequential(
            nn.Linear(28 + 16 + 1 + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, condition, noisy_depth, time, patches):
        if patches.dtype == torch.uint8:
            patches = patches.float().div(255.0)
        visual = self.image_encoder(patches)
        x = torch.cat((condition, visual, noisy_depth, time[:, None]), dim=1)
        return self.denoiser(x)
