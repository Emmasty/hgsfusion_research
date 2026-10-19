"""Training-only local LiDAR teachers; no learned layers or dense-map inputs.

Camera-Z and UV are in the original image, before detector augmentation.
Returned support IDs identify original sparse-map pixels, never invented pixels.
"""
import math

import torch


def _window(depth_map, uv, radius_u, radius_v):
    h, w = depth_map.shape
    dx = torch.arange(-radius_u, radius_u + 1, device=uv.device)
    dy = torch.arange(-radius_v, radius_v + 1, device=uv.device)
    yy, xx = torch.meshgrid(dy, dx, indexing='ij')
    center = uv.round().long()
    x = center[:, :1] + xx.reshape(1, -1)
    y = center[:, 1:] + yy.reshape(1, -1)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clamp(0, w - 1), y.clamp(0, h - 1)
    z = depth_map[y, x]
    valid = inside & torch.isfinite(z) & (z > 0.1)
    return z, x.float() - uv[:, :1], y.float() - uv[:, 1:], valid, y * w + x


@torch.no_grad()
def local_depth_teacher(depth_map, uv, prior, lower, upper, method,
                        sigma=(3., 6.), radius=6, max_spread=2., max_std=.5,
                        min_support=3, min_neff=2., min_mass=.05):
    """Return targets, validity, heuristic quality and a sparse support mixture.

    The reachable-first matcher uses only reachable supports before testing
    spread. Gaussian tests the entire local support first, then tests target
    reachability, matching the offline confirmation protocol.
    """
    if method not in ('reachable6', 'gaussian'):
        raise ValueError(f'Unknown weak LiDAR teacher: {method}')
    if len(uv) == 0:
        return dict(target=uv.new_empty(0), valid=uv.new_empty(0, dtype=torch.bool),
                    quality=uv.new_empty(0), support_ids=uv.new_empty((0, 1), dtype=torch.long),
                    support_weights=uv.new_empty((0, 1)), neff=uv.new_empty(0), mass=uv.new_empty(0))
    if method == 'reachable6':
        z, dx, dy, available, ids = _window(depth_map, uv, radius, radius)
        gap = dx.square() + dy.square()
        delta = z - prior[:, None]
        available &= ((gap <= radius ** 2) & (delta >= lower[:, None]) &
                      (delta <= upper[:, None]))
        distance, best = gap.masked_fill(~available, float('inf')).min(1)
        target = z.gather(1, best[:, None]).squeeze(1)
        spread = (z.masked_fill(~available, -float('inf')).max(1).values -
                  z.masked_fill(~available, float('inf')).min(1).values)
        valid = torch.isfinite(distance) & (spread <= max_spread)
        quality = torch.exp(-distance / max(radius ** 2, 1)) * valid
        return dict(target=torch.where(valid, target, torch.zeros_like(target)), valid=valid,
                    quality=quality, support_ids=ids.gather(1, best[:, None]),
                    support_weights=valid.float()[:, None], neff=valid.float(), mass=quality)
    if min(sigma) <= 0 or max_std <= 0:
        raise ValueError('Gaussian sigma and maximum std must be positive')
    z, dx, dy, available, ids = _window(
        depth_map, uv, math.ceil(3 * sigma[0]), math.ceil(3 * sigma[1]))
    distance = (dx / sigma[0]).square() + (dy / sigma[1]).square()
    available &= distance <= 9
    weights = torch.exp(-.5 * distance) * available
    mass = weights.sum(1)
    p = weights / mass.clamp_min(1e-12)[:, None]
    safe_z = torch.where(available, z, torch.ones_like(z))
    mean = (p * safe_z).sum(1)
    variance = (p * (safe_z - mean[:, None]).square()).sum(1)
    neff = mass.square() / weights.square().sum(1).clamp_min(1e-12)
    spread = (z.masked_fill(~available, -float('inf')).max(1).values -
              z.masked_fill(~available, float('inf')).min(1).values)
    target = 1 / (p / safe_z).sum(1).clamp_min(1e-12)
    delta = target - prior
    valid = ((available.sum(1) >= min_support) & (neff >= min_neff) &
             (mass >= min_mass) & (spread <= max_spread) &
             (variance <= max_std ** 2) & (delta >= lower) & (delta <= upper))
    quality = ((1 - torch.exp(-mass)) * ((neff - 1) / 3).clamp(0, 1) *
               torch.exp(-variance / (2 * max_std ** 2)))
    return dict(target=torch.where(valid, target, torch.zeros_like(target)), valid=valid,
                quality=quality * valid, support_ids=ids,
                support_weights=p * valid[:, None], neff=neff, mass=mass)


@torch.no_grad()
def cap_support_mass(quality, support_ids, support_weights, valid,
                     direct_ids=None, direct_weights=None):
    """Cap total direct+weak mass of every measured pixel at one per frame.

    Keep direct weights untouched. Scale each weak query by the tightest
    remaining budget among its supports. This is conservative and returns the
    reduced mass explicitly; it is not a probabilistic confidence calibration.
    """
    weight = quality.detach() * valid
    mixture = support_weights.detach() * valid[:, None]
    used = mixture > 0
    if not used.any():
        return weight * 0, dict(unique_supports=0, positive_queries=0,
                               raw_mass=float(weight.sum()), effective_mass=0., max_pixel_mass=0.)
    weak_ids = support_ids[used]
    if direct_ids is None:
        direct_ids = weak_ids.new_empty(0)
        direct_weights = weight.new_empty(0)
    unique, inverse = torch.unique(torch.cat((weak_ids, direct_ids)), return_inverse=True)
    weak_inverse, direct_inverse = inverse[:len(weak_ids)], inverse[len(weak_ids):]
    direct_load = weight.new_zeros(len(unique))
    direct_load.scatter_add_(0, direct_inverse, direct_weights.detach())
    weak_load = weight.new_zeros(len(unique))
    expanded = (mixture * weight[:, None])[used]
    weak_load.scatter_add_(0, weak_inverse, expanded)
    budget = (1 - direct_load).clamp(0, 1)
    ratio = (budget / weak_load.clamp_min(1e-12)).clamp(max=1)
    per_support = torch.ones_like(mixture)
    per_support[used] = ratio[weak_inverse]
    result = weight * per_support.min(1).values
    final_load = direct_load.clone()
    final_load.scatter_add_(0, weak_inverse, (mixture * result[:, None])[used])
    return result, dict(unique_supports=int(torch.unique(weak_ids).numel()),
                        positive_queries=int((result > 0).sum()), raw_mass=float(weight.sum()),
                        effective_mass=float(result.sum()), max_pixel_mass=float(final_load.max()))
