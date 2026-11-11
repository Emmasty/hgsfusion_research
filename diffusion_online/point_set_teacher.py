"""Training-only measured LiDAR patches, stable assignment and set losses.

All associations are built from candidate priors, before predicting geometry.
No image mask threshold, predicted point, or GT box selects a teacher patch.
Raw camera-frame LiDAR XYZ retain subpixel geometry; no depth interpolation.
"""
import itertools
import torch
from torch.nn import functional as F

from diffusion_online.lidar_teacher import cap_support_mass


@torch.no_grad()
def local_lidar_point_sets(cloud, prior, source, groups, max_displacement, range_tolerance,
                           seed_radius_m=1.5, patch_radius_m=.6, max_support=32,
                           min_support=4, voxel_size_m=.1, chunk_size=32):
    """One connected measured patch per source; fixed FPS + optimal assignment.

    A small ball around the nearest measured seed limits unrelated depth layers
    but cannot guarantee object identity at touching surfaces. Voxel deduplication
    and a per-measurement support-mass cap limit dense/reused teacher dominance.
    """
    if (min(seed_radius_m, patch_radius_m, voxel_size_m) <= 0 or
            min_support < 3 or max_support < max(min_support, groups.valid.shape[1]) or chunk_size < 1):
        raise ValueError('Invalid local LiDAR point-set support configuration')
    if groups.valid.shape[1] > 6:
        raise ValueError('Exact local set assignment supports at most 6 candidates per source')
    packed_prior = groups.pack(prior)
    slots = groups.valid
    count, samples = slots.shape
    result = dict(support=prior.new_zeros(count, max_support, 3),
                  support_valid=torch.zeros(count, max_support, device=prior.device, dtype=torch.bool),
                  support_ids=torch.zeros(count, max_support, device=prior.device, dtype=torch.long),
                  target=packed_prior.detach().clone(), valid=torch.zeros(count, device=prior.device, dtype=torch.bool),
                  weight=prior.new_zeros(count))
    cloud = cloud[torch.isfinite(cloud).all(1)]
    if not count or not len(cloud):
        return result
    _, inverse = torch.unique(torch.floor(cloud / voxel_size_m).long(), dim=0, return_inverse=True)
    first = torch.full((int(inverse.max()) + 1,), len(cloud), device=cloud.device, dtype=torch.long)
    first.scatter_reduce_(0, inverse, torch.arange(len(cloud), device=cloud.device), reduce='amin', include_self=True)
    cloud = cloud[first]
    centers = packed_prior.sum(1) / slots.sum(1).clamp_min(1)[:, None]
    sources = groups.pack(source).sum(1) / slots.sum(1).clamp_min(1)[:, None]
    cloud_range = cloud.norm(dim=1)
    source_range = sources.norm(dim=1)
    k = min(max_support, len(cloud))
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        distances = torch.cdist(centers[start:end], cloud)
        seed_distance, seed_id = distances.min(1)
        connected = torch.cdist(cloud[seed_id], cloud) <= patch_radius_m
        reachable = ((cloud_range[None] - source_range[start:end, None]).abs()
                     <= range_tolerance)
        distances = distances.masked_fill(~(connected & reachable), float('inf'))
        distance, index = distances.topk(k, dim=1, largest=False, sorted=True)
        available = torch.isfinite(distance) & (seed_distance[:, None] <= seed_radius_m)
        result['support'][start:end, :k] = cloud[index]
        result['support_ids'][start:end, :k] = index
        result['support_valid'][start:end, :k] = available
    support, available = result['support'], result['support_valid']
    valid = available.sum(1) >= torch.maximum(slots.sum(1), slots.new_full((count,), min_support, dtype=torch.long))
    # FPS is deterministic and uses only the measured patch and its fixed prior.
    nearest = (support - centers[:, None]).square().sum(-1).masked_fill(~available, float('inf')).argmin(1)
    minimum_distance = prior.new_full(available.shape, float('inf'))
    chosen = torch.zeros_like(available)
    targets = []
    for slot in range(samples):
        point = support[torch.arange(count, device=prior.device), nearest]
        targets.append(point)
        chosen.scatter_(1, nearest[:, None], True)
        minimum_distance = torch.minimum(minimum_distance, (support - point[:, None]).square().sum(-1))
        nearest = minimum_distance.masked_fill(~available | chosen, -1).argmax(1)
    targets = torch.stack(targets, 1)
    target_valid = torch.arange(samples, device=prior.device)[None] < slots.sum(1)[:, None]
    cost = torch.cdist(packed_prior, targets).square()
    allowed = (slots[:, :, None] == target_valid[:, None, :]) & (
        ~slots[:, :, None] | (cost <= max_displacement ** 2 + 1e-5))
    cost = cost.masked_fill(~allowed, float('inf'))
    permutations = torch.tensor(list(itertools.permutations(range(samples))), device=prior.device)
    slot_id = torch.arange(samples, device=prior.device)[None]
    matching_cost = cost[:, slot_id, permutations].sum(-1)
    best_cost, best = matching_cost.min(1)
    assignment = permutations[best]
    valid &= torch.isfinite(best_cost)
    result['target'] = targets.gather(1, assignment[:, :, None].expand(-1, -1, 3))
    result['valid'] = valid
    mixture = available.float() / available.sum(1).clamp_min(1)[:, None]
    weight, _ = cap_support_mass(valid.float(), result['support_ids'], mixture, valid)
    result['weight'] = weight
    return result


def point_set_geometry_loss(generated, groups, teacher, beta=.5):
    """Robust bidirectional distance in metres, averaged per source.

    Both precision (generated -> measured) and coverage (measured -> generated)
    are needed; one-sided nearest-neighbour loss can reward point collapse.
    """
    valid = teacher['valid'] & (teacher['weight'] > 0)
    zero = generated.sum() * 0
    if not valid.any():
        return zero, zero, generated.new_zeros(len(generated))
    packed = groups.pack(generated)
    distance = torch.cdist(packed, teacher['support'])
    forward = distance.masked_fill(~teacher['support_valid'][:, None], float('inf')).min(2).values
    reverse = distance.masked_fill(~groups.valid[:, :, None], float('inf')).min(1).values
    forward = torch.where(groups.valid & valid[:, None], forward, torch.zeros_like(forward))
    reverse = torch.where(teacher['support_valid'] & valid[:, None], reverse, torch.zeros_like(reverse))
    precision = F.smooth_l1_loss(forward, torch.zeros_like(forward), beta=beta, reduction='none').sum(1)
    precision = precision / groups.valid.sum(1).clamp_min(1)
    coverage = F.smooth_l1_loss(reverse, torch.zeros_like(reverse), beta=beta, reduction='none').sum(1)
    coverage = coverage / teacher['support_valid'].sum(1).clamp_min(1)
    weight = teacher['weight'] * valid
    denominator = weight.sum().clamp_min(1e-6)
    return ((precision * weight).sum() / denominator,
            (coverage * weight).sum() / denominator, groups.unpack(forward))
