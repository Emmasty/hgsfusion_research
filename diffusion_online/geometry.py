"""Geometry and measurement-context helpers for radar-conditioned depth diffusion.

All coordinates here precede detector augmentation. Projected velocities are
minimum-norm hypotheses, not newly observed radar returns.
"""

import torch
from torch.nn import functional as F


def camera_rays(uv, radar_to_cam, cam_to_img):
    """Return origin and dXYZ/d(camera Z), including the KITTI P2 translation."""
    expected = cam_to_img.new_tensor([0, 0, 1, 0])
    if not torch.allclose(cam_to_img[2], expected, atol=1e-5):
        raise ValueError('Camera-Z rays require a rectified KITTI projection matrix')
    inv_k = torch.linalg.inv(cam_to_img[:, :3])
    cam_to_radar = torch.linalg.inv(radar_to_cam)
    pixels = torch.cat((uv, torch.ones_like(uv[:, :1])), dim=1)
    direction = (pixels @ inv_k.T) @ cam_to_radar[:3, :3].T
    center_camera = -inv_k @ cam_to_img[:, 3]
    origin = cam_to_radar[:3, :3] @ center_camera + cam_to_radar[:3, 3]
    return origin, direction


def ray_shift_bounds(origin, direction, prior_depth, source_radius,
                     max_displacement, range_tolerance, min_depth=0.1):
    """Connected ray segment containing the prior, within a radar range shell.

The shell tolerance includes allowed object extent; it is not a calibrated
sensor uncertainty. Bounds are camera-Z residuals, not radial distances.
"""
    a = direction.square().sum(1).clamp_min(1e-8)
    b = (direction * origin).sum(1)
    o2 = origin.square().sum()

    def roots(radius):
        discriminant = b.square() - a * (o2 - radius.square())
        root = discriminant.clamp_min(0).sqrt()
        return (-b - root) / a, (-b + root) / a, discriminant >= 0

    outer_lo, outer_hi, intersects = roots(source_radius + range_tolerance)
    inner_lo, inner_hi, crosses_inner = roots((source_radius - range_tolerance).clamp_min(0))
    # Remove the inner sphere, choosing the connected side containing the prior.
    lower = torch.where(crosses_inner & (prior_depth >= inner_hi),
                        torch.maximum(outer_lo, inner_hi), outer_lo)
    upper = torch.where(crosses_inner & (prior_depth <= inner_lo),
                        torch.minimum(outer_hi, inner_lo), outer_hi)
    inside_inner = crosses_inner & (prior_depth > inner_lo) & (prior_depth < inner_hi)
    cap = max_displacement / a.sqrt()
    lower = torch.maximum(lower, torch.full_like(lower, min_depth)) - prior_depth
    upper = upper - prior_depth
    lower, upper = torch.maximum(lower, -cap), torch.minimum(upper, cap)
    valid = (intersects & ~inside_inner & (lower <= 0) & (upper >= 0) &
             torch.isfinite(lower) & torch.isfinite(upper) & (upper > lower))
    return lower, upper, valid


def lidar_depth_targets(depth_map, uv, radius, max_depth_spread):
    """Sparse camera-Z targets, pixel weights and unique target indices.

Depth spread is a conservative boundary/occlusion diagnostic, not proof of
surface identity. Missing and ambiguous labels receive zero loss weight.
"""
    h, w = depth_map.shape
    centers = uv.round().long()
    offsets = torch.arange(-radius, radius + 1, device=uv.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
    px = centers[:, 0:1] + dx.reshape(1, -1)
    py = centers[:, 1:2] + dy.reshape(1, -1)
    in_map = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    px, py = px.clamp(0, w - 1), py.clamp(0, h - 1)
    depths = depth_map[py, px]
    gap2 = (px.float() - uv[:, 0:1]).square() + (py.float() - uv[:, 1:2]).square()
    available = in_map & (depths > 0) & torch.isfinite(depths) & (gap2 <= radius ** 2)
    distances = gap2.masked_fill(~available, float('inf'))
    best_gap, best = distances.min(1)
    target = depths.gather(1, best[:, None]).squeeze(1)
    target = torch.where(torch.isfinite(best_gap), target, torch.zeros_like(target))
    target_index = (py * w + px).gather(1, best[:, None]).squeeze(1)
    minimum = depths.masked_fill(~available, float('inf')).min(1).values
    maximum = depths.masked_fill(~available, -float('inf')).max(1).values
    found = torch.isfinite(best_gap)
    consistent = found & ((maximum - minimum) <= max_depth_spread)
    weight = torch.exp(-best_gap / max(float(radius ** 2), 1.0)) * consistent
    return target, found, consistent, weight, target_index


def normalized_match_weights(weight, target_index, valid):
    """Give one LiDAR pixel at most one unit of supervision mass per frame."""
    result = torch.zeros_like(weight)
    if valid.any():
        _, inverse, counts = torch.unique(target_index[valid], return_inverse=True,
                                          return_counts=True)
        result[valid] = weight[valid] / counts[inverse].to(weight.dtype)
    return result


def project_doppler_context(source_xyz, generated_xyz, attributes,
                            max_angle_deg=10.0, prior_confidence=0.25):
    """Project minimum-norm relative/absolute velocities onto a new direction.

Only current-scan anchors are eligible: historical LOS origins cannot be
recovered from ego-aligned XYZ and a scan id alone. RCS remains source context.
The two velocity estimates each assume zero unobserved tangential component.
"""
    source_direction = F.normalize(source_xyz, dim=1)
    target_direction = F.normalize(generated_xyz, dim=1)
    cosine = (source_direction * target_direction).sum(1).clamp(-1, 1)
    min_cosine = torch.cos(cosine.new_tensor(max_angle_deg * torch.pi / 180))
    valid = ((attributes[:, 3].abs() < 0.5) & (cosine >= min_cosine) &
             (source_xyz.norm(dim=1) > 0.1) & (generated_xyz.norm(dim=1) > 0.1))
    projected = attributes[:, 1:3] * cosine[:, None]
    projected = torch.where(valid[:, None], projected, torch.zeros_like(projected))
    confidence = valid.to(cosine.dtype) * prior_confidence * cosine.clamp_min(0).square()
    return projected, confidence


def select_image_supported_rays(prior, source, samples_per_anchor, proposal_factor,
                                uv, image, mask_score, mask_class,
                                anchor_class, image_weight):
    """Rank oversampled radar proposals using soft image support, retaining a
    radar-only slot per source. No class or segmentation score is a hard gate.

    Proposal order supplies a random radar-only ranking; candidates were drawn
    from the radar angular/range prior. Image support is capped and brightness
    quality suppresses it in saturated patches.
    """
    if proposal_factor == 1:
        return torch.arange(len(prior), device=prior.device)
    h, w = image.shape[-2:]
    grid = torch.stack((2 * uv[:, 0] / max(w - 1, 1) - 1,
                        2 * uv[:, 1] / max(h - 1, 1) - 1), dim=1)
    rgb = F.grid_sample(image[None].float(), grid.reshape(1, -1, 1, 2),
                        align_corners=True)[0, :, :, 0].T
    quality = 1 - ((rgb >= 250 / 255).all(1) | (rgb <= 5 / 255).all(1)).float()
    same_class = (mask_class == anchor_class[source]) & (anchor_class[source] > 0)
    support = quality * mask_score * (0.5 + 0.5 * same_class.float())
    per_anchor = samples_per_anchor * proposal_factor
    # Rank perturbation cannot remove all unsupported proposals: first slot is
    # reserved for the original radar prior, with no image-dependent selection.
    score = -torch.arange(per_anchor, device=prior.device).float() / per_anchor
    score = score.repeat(len(prior) // per_anchor) + image_weight * support
    score = score.reshape(-1, per_anchor)
    score[:, 0] = float('inf')
    selected = score.topk(samples_per_anchor, dim=1).indices.sort(dim=1).values
    starts = torch.arange(len(score), device=prior.device)[:, None] * per_anchor
    return (starts + selected).reshape(-1)
