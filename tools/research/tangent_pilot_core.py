"""Bounded, inference-only geometry operations for the offline tangent pilot.

Models consume radar/image inputs only. Teacher dictionaries are deliberately
absent from predict(). This module does not change the production generator.
"""
import torch
from torch import nn
from torch.nn import functional as F


def tangent_basis(normal):
    n = F.normalize(normal, dim=-1, eps=1e-8)
    fallback = torch.zeros_like(n)
    fallback[:, 2] = -1
    n = torch.where(normal.norm(dim=-1, keepdim=True) > 1e-6, n, fallback)
    up = torch.zeros_like(n)
    up[:, 1] = 1
    alternate = torch.zeros_like(n)
    alternate[:, 0] = 1
    up = torch.where(n[:, 1:2].abs() > .9, alternate, up)
    t1 = F.normalize(torch.cross(up, n, dim=-1), dim=-1)
    t2 = torch.cross(n, t1, dim=-1)
    return n, torch.stack((t1, t2), dim=-1)


def disk_bound(value, radius):
    return value * (radius / value.norm(dim=-1, keepdim=True).clamp_min(radius))


class PlaneHead(nn.Module):
    def __init__(self, features, width=64, normal_cap=.75):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.normal_cap = normal_cap

    def forward(self, features):
        raw = self.net(features)
        prior = raw.new_tensor([0., 0., -1.])
        normal, basis = tangent_basis(raw[:, :3] + prior)
        distance = self.normal_cap * torch.tanh(raw[:, 3] / self.normal_cap)
        return normal, basis, distance


class TangentHead(nn.Module):
    """Identical parameter count for deterministic and diffusion arms."""
    def __init__(self, features, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features + 3, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, noisy, time, condition):
        return self.net(torch.cat((condition, noisy, time[:, None]), -1))


def alpha_schedule(device):
    return torch.cumprod(1 - torch.linspace(1e-4, .1, 100, device=device), 0)


def sample_tangent(model, features, seed, steps=8, radius=.5):
    generator = torch.Generator(device=features.device).manual_seed(seed)
    alpha = alpha_schedule(features.device)
    times = torch.linspace(99, 0, steps, device=features.device).round().long().unique_consecutive()
    x = torch.randn((len(features), 2), generator=generator, device=features.device)
    for index, t in enumerate(times):
        prediction = model(x, torch.full((len(x),), float(t) / 99, device=x.device), features)
        clean = disk_bound((x - (1-alpha[t]).sqrt() * prediction) / alpha[t].sqrt(), 1.)
        if index + 1 < len(times):
            a = alpha[times[index+1]]
            x = a.sqrt() * clean + (1-a).sqrt() * prediction
        else:
            x = clean
    return radius * x


def physical_backtrack(proposed_camera, inputs):
    """Keep query identity/count; invalid moves retreat to the original point.

    Bounds use only calibration, source radar and original proposal. No label
    selects accepted moves. It enforces the existing 3m/2m physical budget.
    """
    base = inputs['base_radar']
    r2c, p2 = inputs['r2c'], inputs['p2']
    proposed = (proposed_camera - r2c[:3, 3]) @ r2c[:3, :3]
    step = proposed - base
    output = base.clone()
    accepted = torch.zeros(len(base), dtype=torch.bool, device=base.device)
    scale = base.new_ones(len(base))
    pc = inputs['pc_range']
    height, width = inputs['image_shape']
    for _ in range(9):
        candidate = base + scale[:, None] * step
        cam = candidate @ r2c[:3, :3].T + r2c[:3, 3]
        projected = torch.cat((cam, torch.ones_like(cam[:, :1])), 1) @ p2.T
        uv = projected[:, :2] / projected[:, 2:3].clamp_min(1e-6)
        valid = (torch.isfinite(candidate).all(1) & (candidate >= pc[:3]).all(1) &
                 (candidate < pc[3:]).all(1) & (cam[:, 2] > .1) &
                 (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height) &
                 ((candidate - inputs['prior_radar']).norm(dim=1) <= 3.0001) &
                 ((candidate.norm(dim=1) - inputs['source_radar'].norm(dim=1)).abs() <= 2.0001))
        use = valid & ~accepted
        output[use] = candidate[use]
        accepted |= valid
        scale *= .5
    camera = output @ r2c[:3, :3].T + r2c[:3, 3]
    return camera, output, accepted


@torch.no_grad()
def predict(inputs, plane, tangent=None, arm='ray', seed=0, radius=.5):
    if arm == 'ray':
        return inputs['base_camera'].clone(), inputs['base_radar'].clone(), None
    normal, basis, distance = plane(inputs['features'])
    center = inputs['base_camera'] + normal * distance[:, None]
    if arm == 'normal_only':
        proposed = center
    else:
        if arm == 'deterministic':
            z = disk_bound(tangent(torch.zeros((len(center), 2), device=center.device),
                                  torch.zeros(len(center), device=center.device), inputs['features']), 1.) * radius
        else:
            z = sample_tangent(tangent, inputs['features'], seed, radius=radius)
        proposed = center + torch.bmm(basis, z[:, :, None]).squeeze(-1)
    return physical_backtrack(proposed, inputs)
