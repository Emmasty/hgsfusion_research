"""Training-only planes fitted to measured LiDAR XYZ in rectified camera space.

UV is used to find local support; covariance, residuals and connectivity use
actual 3D coordinates. No generated depth or learned confidence chooses labels.
"""

import math

import numpy as np
import torch


def rasterize_depth_and_surface(uv, camera_xyz, image_shape):
    """Nearest-Z rasterization with exact XYZ retained for each winning pixel.

    Surface records are [flattened_pixel_id, camera_x, camera_y, camera_z].
    They are targets only, not detector points. Empty pixels remain zero.
    """
    h, w = map(int, image_shape)
    uv = np.asarray(uv)
    xyz = np.asarray(camera_xyz)
    finite = np.isfinite(uv).all(1) & np.isfinite(xyz).all(1)
    safe_uv = np.where(np.isfinite(uv), uv, -1)
    px = np.rint(safe_uv).astype(np.int64)
    valid = (finite & (xyz[:, 2] > .1) & (px[:, 0] >= 0) & (px[:, 0] < w) &
             (px[:, 1] >= 0) & (px[:, 1] < h))
    px, xyz = px[valid], xyz[valid]
    flat = px[:, 1] * w + px[:, 0]
    order = np.lexsort((xyz[:, 2], flat))
    _, first = np.unique(flat[order], return_index=True)
    selected = order[first]
    ids, xyz = flat[selected], xyz[selected].astype(np.float32)
    depth = np.zeros((h, w), np.float32)
    depth.reshape(-1)[ids] = xyz[:, 2]
    records = np.column_stack((ids, xyz)).astype(np.float32)
    return depth, records


def _plane(xyz, weight, min_support=3):
    """Stable label-only PCA; invalid patches return inf residuals, never labels.

    Tiny 3x3 systems use CPU float64 LAPACK rather than CUDA's batched float32
    eigh. This avoids the convergence failure seen on the training GPU stack.
    Masked/undersupported patches never enter the solver. A rare LAPACK failure
    is isolated per patch so it cannot take down other labels or DDP ranks.
    """
    dtype, device = xyz.dtype, xyz.device
    finite_xyz = torch.isfinite(xyz).all(-1)
    finite_weight = torch.isfinite(weight)
    positive = finite_weight & (weight > 0)
    malformed = ((positive & ~finite_xyz) | ~finite_weight).any(1)
    used = positive & finite_xyz
    safe_xyz = torch.where(used[..., None], xyz, torch.zeros_like(xyz)).double()
    safe_weight = torch.where(used, weight, torch.zeros_like(weight)).double()
    mass = safe_weight.sum(1).clamp_min(1e-12)
    first = used.long().argmax(1)
    reference = safe_xyz.gather(1, first[:, None, None].expand(-1, 1, 3)).squeeze(1)
    local = safe_xyz - reference[:, None]
    local_center = (local * safe_weight[..., None]).sum(1) / mass[:, None]
    center = reference + local_center
    centered = local - local_center[:, None]
    covariance = torch.einsum('nki,nkj,nk->nij', centered, centered, safe_weight) / mass[:, None, None]
    covariance = (covariance + covariance.transpose(1, 2)) * .5
    scale = covariance.abs().amax(dim=(1, 2))
    fit = ((used.sum(1) >= min_support) & ~malformed & torch.isfinite(covariance).flatten(1).all(1) &
           torch.isfinite(center).all(1) & (scale > 0))
    selected = fit.nonzero(as_tuple=True)[0]
    eigenvalues = xyz.new_zeros((len(xyz), 3))
    normal = xyz.new_zeros((len(xyz), 3))
    normal[:, 2] = 1
    if len(selected):
        matrices = (covariance[selected] / scale[selected, None, None]).detach().cpu().numpy()
        try:
            values, vectors = np.linalg.eigh(matrices)
        except np.linalg.LinAlgError:
            values = np.zeros((len(selected), 3), dtype=np.float64)
            vectors = np.zeros((len(selected), 3, 3), dtype=np.float64)
            for index, matrix in enumerate(matrices):
                try:
                    values[index], vectors[index] = np.linalg.eigh(matrix)
                except np.linalg.LinAlgError:
                    values[index] = np.nan
        solved = np.isfinite(values).all(1) & np.isfinite(vectors).all(axis=(1, 2))
        fit[selected] = torch.as_tensor(solved, device=device)
        good = selected[torch.as_tensor(solved, device=device)]
        if len(good):
            eigenvalues[good] = (torch.as_tensor(values[solved], device=device) * scale[good, None]).to(dtype)
            normal[good] = torch.as_tensor(vectors[solved, :, 0], device=device, dtype=dtype)
    residual = (centered * normal.double()[:, None]).sum(-1)
    rmse = ((safe_weight * residual.square()).sum(1) / mass).clamp_min(0).sqrt().to(dtype)
    center = center.to(dtype)
    fit &= (torch.isfinite(eigenvalues).all(1) & torch.isfinite(center).all(1) & torch.isfinite(rmse))
    residual = torch.where(fit[:, None] & used, residual.to(dtype), torch.full_like(weight, float('inf')))
    rmse = torch.where(fit, rmse, torch.full_like(rmse, float('inf')))
    center = torch.where(fit[:, None], center, torch.zeros_like(center))
    eigenvalues = torch.where(fit[:, None], eigenvalues, torch.zeros_like(eigenvalues))
    return center, normal, residual, rmse, eigenvalues


def _surrounded(offset, valid):
    """A query is inside the convex hull iff support has no angular gap > pi."""
    count = valid.sum(1)
    angles = torch.atan2(offset[..., 1], offset[..., 0]).masked_fill(~valid, float('inf')).sort(1).values
    difference = angles[:, 1:] - angles[:, :-1]
    use = torch.arange(difference.shape[1], device=offset.device)[None] < (count - 1)[:, None]
    difference = torch.where(use, difference, torch.zeros_like(difference))
    last = angles.gather(1, (count - 1).clamp_min(0)[:, None]).squeeze(1)
    wrap = angles[:, 0] + 2 * math.pi - last
    largest = torch.maximum(difference.max(1).values, wrap)
    return (count >= 3) & (largest <= math.pi + 1e-5)


@torch.no_grad()
def local_surface_teacher(records, image_shape, uv, prior_depth, lower, upper, projection,
                          radius_u=12, radius_v=24, max_support=32, min_support=6,
                          cluster_depth_m=1.5, cluster_radius_m=2.5,
                          max_rmse_m=.08, max_point_residual_m=.15,
                          min_inlier_fraction=.8, min_incidence=.05,
                          max_depth_uncertainty_m=.35, max_support_distance_m=1.0,
                          max_nearest_plane_residual_m=.15,
                          min_tangent_variance_m2=1e-4, max_planarity_ratio=.05,
                          chunk_size=128):
    """Return bounded camera-Z intersections and confidence-weighted support IDs.

    Fits a depth/3D-connected cluster around the nearest reachable support,
    trims point-plane outliers once, then refits. Rejects extrapolation,
    collinear/curved support, grazing rays and uncertain depth intersections.
    Confidence is heuristic; accepted intersections remain weak labels.
    """
    if min(radius_u, radius_v, chunk_size) < 1 or not 3 <= min_support <= max_support:
        raise ValueError('Invalid surface window, chunk size or support budget')
    if min(cluster_depth_m, cluster_radius_m, max_rmse_m, max_point_residual_m,
           max_depth_uncertainty_m, max_support_distance_m, max_nearest_plane_residual_m, min_tangent_variance_m2,
           max_planarity_ratio) <= 0 or not 0 < min_inlier_fraction <= 1 or not 0 < min_incidence < 1:
        raise ValueError('Invalid surface geometry/quality thresholds')
    n = len(uv)
    k = min(max_support, (2 * radius_u + 1) * (2 * radius_v + 1))
    output = dict(target=uv.new_zeros(n), valid=torch.zeros(n, dtype=torch.bool, device=uv.device),
                  quality=uv.new_zeros(n), support_ids=torch.zeros((n, k), dtype=torch.long, device=uv.device),
                  support_weights=uv.new_zeros(n, k), rmse=uv.new_zeros(n),
                  depth_uncertainty=uv.new_zeros(n), incidence=uv.new_zeros(n),
                  support_count=torch.zeros(n, dtype=torch.long, device=uv.device))
    if not n or not len(records):
        return output
    h, w = map(int, image_shape)
    records = records.float()
    good = (torch.isfinite(records).all(1) & (records[:, 0] >= 0) &
            (records[:, 0] < h * w) & (records[:, 3] > .1))
    records = records[good]
    if not len(records):
        return output
    order = records[:, 0].argsort()
    ids, xyz = records[order, 0].long(), records[order, 1:4]
    if len(ids) > 1 and (ids[1:] == ids[:-1]).any():
        raise ValueError('Surface records must contain one measured point per rasterized pixel')
    expected = projection.new_tensor([0., 0., 1., 0.])
    if not torch.allclose(projection[2], expected, atol=1e-5):
        raise ValueError('Surface teacher requires rectified camera-Z projection')
    inv_k = torch.linalg.inv(projection[:, :3].float())
    origin = -inv_k @ projection[:, 3].float()
    projected = torch.cat((xyz, torch.ones_like(xyz[:, :1])), 1) @ projection.float().T
    support_uv = projected[:, :2] / xyz[:, 2:3]
    yy, xx = torch.meshgrid(torch.arange(-radius_v, radius_v + 1, device=uv.device),
                            torch.arange(-radius_u, radius_u + 1, device=uv.device), indexing='ij')
    offsets = torch.stack((xx.flatten(), yy.flatten()), 1)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        query = uv[start:end].float()
        pixels = query.round().long()[:, None] + offsets[None]
        in_map = ((pixels >= 0) & (pixels < pixels.new_tensor([w, h]))).all(-1)
        flat = pixels[..., 1].clamp(0, h - 1) * w + pixels[..., 0].clamp(0, w - 1)
        index = torch.searchsorted(ids, flat.contiguous()).clamp_max(len(ids) - 1)
        present = in_map & (ids[index] == flat)
        delta = support_uv[index] - query[:, None]
        distance = (delta[..., 0] / radius_u).square() + (delta[..., 1] / radius_v).square()
        nearest_any_distance, nearest_any = distance.masked_fill(~(present & (distance <= 1)), float('inf')).min(1)
        nearest_any_xyz = xyz[index.gather(1, nearest_any[:, None]).squeeze(1)]
        depth_shift = xyz[index, 2] - prior_depth[start:end, None]
        reachable = (depth_shift >= lower[start:end, None]) & (depth_shift <= upper[start:end, None])
        seed_distance, seed = distance.masked_fill(~(present & reachable & (distance <= 1)), float('inf')).min(1)
        seed_xyz = xyz[index.gather(1, seed[:, None]).squeeze(1)]
        cluster = (present & (distance <= 1) &
                   ((xyz[index, 2] - seed_xyz[:, None, 2]).abs() <= cluster_depth_m) &
                   ((xyz[index] - seed_xyz[:, None]).norm(dim=2) <= cluster_radius_m))
        selected_distance, selected = distance.masked_fill(~cluster, float('inf')).topk(k, largest=False, sorted=True)
        selected_index = index.gather(1, selected)
        support = xyz[selected_index]
        support_delta = support_uv[selected_index] - query[:, None]
        base_weight = torch.exp(-2 * selected_distance)
        observed = torch.isfinite(selected_distance)
        center, normal, residual, _, _ = _plane(support, base_weight, min_support=min_support)
        inlier = observed & (residual.abs() <= max_point_residual_m)
        weight = base_weight * inlier
        center, normal, residual, rmse, eigenvalues = _plane(support, weight, min_support=min_support)
        inlier_count = inlier.sum(1)
        ray = torch.cat((query, torch.ones_like(query[:, :1])), 1) @ inv_k.T
        denominator = (normal * ray).sum(1)
        incidence = denominator.abs() / ray.norm(dim=1).clamp_min(1e-8)
        safe_denominator = torch.where(denominator.abs() > 1e-8, denominator, torch.ones_like(denominator))
        target = (normal * (center - origin)).sum(1) / safe_denominator
        target_xyz = origin + ray * target[:, None]
        uncertainty = rmse / denominator.abs().clamp_min(1e-8)
        nearest = (support - target_xyz[:, None]).norm(dim=2).masked_fill(~inlier, float('inf')).min(1).values
        # A reachable plane must not override a closer measured point on an
        # incompatible (possibly unreachable) depth layer at an occlusion edge.
        nearest_plane_residual = ((nearest_any_xyz - center) * normal).sum(1).abs()
        residual_shift = target - prior_depth[start:end]
        valid = (torch.isfinite(seed_distance) & (inlier_count >= min_support) &
                 (inlier_count >= min_inlier_fraction * observed.sum(1)) &
                 (eigenvalues[:, 1] >= min_tangent_variance_m2) &
                 (eigenvalues[:, 0].clamp_min(0) <= max_planarity_ratio * eigenvalues[:, 1].clamp_min(1e-12)) &
                 (rmse <= max_rmse_m) & (incidence >= min_incidence) &
                 (uncertainty <= max_depth_uncertainty_m) & _surrounded(support_delta, inlier) &
                 torch.isfinite(nearest_any_distance) & (nearest_plane_residual <= max_nearest_plane_residual_m) &
                 (nearest <= max_support_distance_m) & torch.isfinite(target) & (target > .1) &
                 (residual_shift >= lower[start:end]) & (residual_shift <= upper[start:end]))
        mixture = weight / weight.sum(1).clamp_min(1e-12)[:, None]
        neff = weight.sum(1).square() / weight.square().sum(1).clamp_min(1e-12)
        quality = ((neff / min_support).clamp(max=1) *
                   torch.exp(-.5 * (rmse / max_rmse_m).square()) *
                   torch.exp(-.5 * (uncertainty / max_depth_uncertainty_m).square()) *
                   torch.exp(-.5 * (nearest / max_support_distance_m).square()))
        output['target'][start:end] = torch.where(valid, target, torch.zeros_like(target))
        output['valid'][start:end] = valid
        output['quality'][start:end] = quality * valid
        output['support_ids'][start:end] = ids[selected_index]
        output['support_weights'][start:end] = mixture * valid[:, None]
        for key, value in [('rmse', rmse), ('depth_uncertainty', uncertainty), ('incidence', incidence)]:
            output[key][start:end] = torch.where(valid, value, torch.zeros_like(value))
        output['support_count'][start:end] = inlier_count * valid
    return output
