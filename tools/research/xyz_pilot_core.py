"""Local XYZ geometry pilot. Prediction has no LiDAR/GT input.

The production network is deliberately unchanged. Raw LiDAR association is a
training/evaluation operation, not a rule for moving or accepting test points.
"""
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F


def ray_basis(direction):
    radial = F.normalize(direction, dim=-1)
    up = torch.zeros_like(radial)
    up[:, 2] = 1
    up[radial[:, 2].abs() > .9] = up.new_tensor([0., 1., 0.])
    lateral = F.normalize(torch.cross(up, radial, dim=-1), dim=-1)
    vertical = torch.cross(radial, lateral, dim=-1)
    return torch.stack((radial, lateral, vertical), dim=-1)


def bounded(vector, radius):
    return vector * (radius / vector.norm(dim=-1, keepdim=True).clamp_min(radius))


def measured_split(xyz, seed, fraction=.2, voxel=.1):
    """Keep duplicate/near-identical voxel measurements in the same partition."""
    cells = np.floor(np.asarray(xyz) / voxel).astype(np.int64)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    held = np.random.default_rng(seed).random(int(inverse.max()) + 1) < fraction if len(xyz) else np.zeros(0, bool)
    return held[inverse]


def local_teacher(prior, source, cloud, query_object, cloud_object, *,
                  radius=1.5, patch_radius=.6, support_count=32, min_support=3,
                  max_displacement=3., range_tolerance=2.):
    """Fixed pre-prediction measured-XYZ patches, preserving point identities.

    Object IDs (including -1/background) are labels only. GT associations never
    enter the model. No nearest-image-pixel or predicted-plane seed is used.
    """
    prior, source, cloud = [np.asarray(x, np.float32) for x in (prior, source, cloud)]
    n, k = len(prior), support_count
    result = dict(support=np.zeros((n, k, 3), np.float32),
                  mixture=np.zeros((n, k), np.float32), ids=np.full((n, k), -1, np.int64),
                  valid=np.zeros(n, bool), plane_valid=np.zeros(n, bool),
                  normal=np.zeros((n, 3), np.float32), center=np.zeros((n, 3), np.float32),
                  weight=np.zeros(n, np.float32))
    for obj in np.unique(query_object):
        qi = np.flatnonzero(query_object == obj)
        ci = np.flatnonzero(cloud_object == obj)
        if not len(ci):
            continue
        tree = cKDTree(cloud[ci])
        seed_distance, seeds = tree.query(prior[qi], k=1, distance_upper_bound=radius)
        for query, distance, seed in zip(qi, seed_distance, seeds):
            if not np.isfinite(distance):
                continue
            # Connectivity around a measured seed limits mixing of nearby faces.
            indices = ci[tree.query_ball_point(cloud[ci[seed]], patch_radius)]
            delta = cloud[indices] - prior[query]
            good = ((np.linalg.norm(delta, axis=1) <= max_displacement) &
                    (np.abs(np.linalg.norm(cloud[indices], axis=1) - np.linalg.norm(source[query])) <= range_tolerance))
            indices = indices[good]
            if not len(indices):
                continue
            order = np.argsort(np.linalg.norm(cloud[indices] - prior[query], axis=1), kind='stable')[:k]
            indices = indices[order]
            m = len(indices)
            result['ids'][query, :m] = indices
            result['support'][query, :m] = cloud[indices]
            # Correct local measurement density before sampling a target.
            _, inv, counts = np.unique(np.floor(cloud[indices] / .1).astype(np.int64),
                                       axis=0, return_inverse=True, return_counts=True)
            weights = 1. / counts[inv]
            weights /= weights.sum()
            result['mixture'][query, :m] = weights
            result['valid'][query] = m >= min_support
            center = (cloud[indices] * weights[:, None]).sum(0)
            result['center'][query] = center
            centered = cloud[indices] - center
            values, vectors = np.linalg.eigh((centered * weights[:, None]).T @ centered)
            normal = vectors[:, 0]
            result['normal'][query] = normal
            result['plane_valid'][query] = (m >= 6 and values[1] >= 1e-4 and
                                            values[0] <= .05 * values[1] and
                                            np.sqrt(max(values[0], 0)) <= .08)
    # Expected supervision load per physical measured point is capped at one.
    mixture = result['mixture'] * result['valid'][:, None]
    used = mixture > 0
    if used.any():
        load = np.bincount(result['ids'][used], weights=mixture[used], minlength=len(cloud))
        ratio = np.ones_like(mixture)
        ratio[used] = np.minimum(1., 1. / load[result['ids'][used]].clip(1e-8))
        result['weight'] = ratio.min(1) * result['valid']
    return {key: torch.from_numpy(value) for key, value in result.items()}


def camera_points(points, inputs):
    transform = inputs['r2c']
    return points @ transform[:3, :3].T + transform[:3, 3]


def box_contains(camera, boxes):
    """KITTI camera boxes [bottom XYZ, length, width, height, yaw]."""
    delta = camera - boxes[:, :3]
    cosine, sine = boxes[:, 6].cos(), boxes[:, 6].sin()
    x = delta[:, 0] * cosine - delta[:, 2] * sine
    z = delta[:, 0] * sine + delta[:, 2] * cosine
    return ((x.abs() <= boxes[:, 3] / 2) & (z.abs() <= boxes[:, 4] / 2) &
            (delta[:, 1] >= -boxes[:, 5]) & (delta[:, 1] <= 0))


def project(points, inputs):
    camera = camera_points(points, inputs)
    projected = torch.cat((camera, torch.ones_like(camera[:, :1])), -1) @ inputs['p2'].T
    denominator = projected[:, 2:3]
    safe = torch.where(denominator.abs() > 1e-5, denominator, torch.ones_like(denominator))
    uv = projected[:, :2] / safe
    h, w = inputs['image_shape']
    valid = ((camera[:, 2] > .1) & torch.isfinite(uv).all(1) &
             (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h))
    return uv, valid


def physical_backtrack(proposed, inputs, max_displacement=3., range_tolerance=2.):
    """Retreat invalid moves without deleting queries or consulting teachers."""
    prior = inputs['prior']
    output = prior.clone()
    accepted = torch.zeros(len(prior), dtype=torch.bool, device=prior.device)
    fraction = prior.new_zeros(len(prior))
    pc = inputs['pc_range']
    for iteration in range(10):
        step_fraction = .5 ** iteration
        candidate = prior + step_fraction * (proposed - prior)
        _, in_image = project(candidate, inputs)
        valid = (in_image & torch.isfinite(candidate).all(1) & (candidate >= pc[:3]).all(1) &
                 (candidate < pc[3:]).all(1) & ((candidate - prior).norm(dim=1) <= max_displacement + 1e-4) &
                 ((candidate.norm(dim=1) - inputs['source'].norm(dim=1)).abs() <= range_tolerance + 1e-4))
        use = valid & ~accepted
        output[use] = candidate[use]
        fraction[use] = step_fraction
        accepted |= valid
    return output, fraction


class GeometryDenoiser(nn.Module):
    """Same parameter shapes for ray diffusion, XYZ diffusion and regression.

    Camera Q/K/V are trainable. The current checkpoint's image and radar
    encoders are frozen cached evidence; this is not end-to-end detection.
    """
    def __init__(self, condition_channels, image_channels=(64, 64, 64, 64), width=64):
        super().__init__()
        self.condition = nn.Sequential(nn.Linear(condition_channels, width), nn.SiLU(), nn.LayerNorm(width))
        self.query = nn.Linear(width + 3 + 16, width)
        self.image_projection = nn.ModuleList(nn.Linear(c, width) for c in image_channels)
        self.position = nn.Linear(2, width, bias=False)
        self.level = nn.Parameter(torch.randn(len(image_channels), width) * .02)
        self.key, self.value, self.output = (nn.Linear(width, width) for _ in range(3))
        self.norm = nn.LayerNorm(width)
        self.base_head = nn.Sequential(nn.Linear(width + 3 + 16, width), nn.SiLU(), nn.Linear(width, 3))
        self.image_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.register_buffer('frequencies', torch.exp(torch.linspace(0, np.log(1000), 8)))
        dy, dx = torch.meshgrid(torch.arange(-1, 2), torch.arange(-1, 2), indexing='ij')
        self.register_buffer('offsets', torch.stack((dx.flatten(), dy.flatten()), -1).float())

    def forward(self, state, time, inputs, *, scale=2., max_displacement=3.):
        condition = self.condition(inputs['condition'])
        phase = time[:, None] * self.frequencies[None]
        embedded = torch.cat((condition, state, phase.sin(), phase.cos()), -1)
        query = self.query(embedded)
        # Only lookup positions are bounded; the Gaussian diffusion state is not.
        displacement = torch.bmm(inputs['basis'], bounded(state * scale, max_displacement)[:, :, None]).squeeze(-1)
        uv, center_valid = project(inputs['prior'] + displacement, inputs)
        h, w = inputs['image_shape']
        tokens, masks = [], []
        for index, (feature, projection) in enumerate(zip(inputs['image_features'], self.image_projection)):
            fh, fw = feature.shape[-2:]
            stride = uv.new_tensor([float(w - 1) / max(fw - 1, 1), float(h - 1) / max(fh - 1, 1)])
            pixels = uv[:, None] + self.offsets[None] * stride
            valid = (center_valid[:, None] & (pixels[..., 0] >= 0) & (pixels[..., 0] < w) &
                     (pixels[..., 1] >= 0) & (pixels[..., 1] < h))
            grid = 2 * pixels / torch.stack((w - 1, h - 1)) - 1
            grid = torch.nan_to_num(grid, nan=2., posinf=2., neginf=-2.)
            sampled = F.grid_sample(feature[None].float(), grid[None], align_corners=True,
                                    padding_mode='zeros', mode='bilinear')[0].permute(1, 2, 0)
            tokens.append(projection(sampled) + self.position(self.offsets)[None] + self.level[index])
            masks.append(valid)
        tokens, valid = torch.cat(tokens, 1), torch.cat(masks, 1)
        count, length, width = tokens.shape
        q = query.reshape(count, 4, 1, width // 4)
        k = self.key(tokens).reshape(count, length, 4, width // 4).transpose(1, 2)
        v = self.value(tokens).reshape(count, length, 4, width // 4).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / (width // 4) ** .5
        mask = valid[:, None, None]
        weights = logits.masked_fill(~mask, torch.finfo(logits.dtype).min).softmax(-1).masked_fill(~mask, 0)
        attended = (weights @ v).reshape(count, width)
        image_update = self.image_head(self.norm(query + self.output(attended)))
        return self.base_head(embedded) + .1 * valid.any(1)[:, None] * image_update


def select_queries(inputs, indices):
    per_query = {'condition', 'prior', 'source', 'basis', 'baseline', 'query_id', 'source_index', 'ray_limits'}
    return {key: value[indices] if key in per_query else value for key, value in inputs.items()}


def alpha_schedule(device):
    return torch.cumprod(1 - torch.linspace(1e-4, .1, 100, device=device), 0)


@torch.no_grad()
def predict(model, inputs, arm, seed=0, steps=8, scale=2., max_displacement=3., range_tolerance=2.):
    if arm == 'baseline':
        return inputs['baseline'].clone(), inputs['prior'].new_ones(len(inputs['prior']))
    rng = torch.Generator(device=inputs['prior'].device).manual_seed(seed)
    state = torch.randn((len(inputs['prior']), 3), generator=rng, device=inputs['prior'].device)
    if arm == 'ray_diffusion':
        state[:, 1:] = 0
    alpha = alpha_schedule(state.device)
    times = torch.linspace(99, 0, steps, device=state.device).round().long().unique_consecutive()
    if arm == 'xyz_regression':
        state = bounded(model(torch.zeros_like(state), state.new_zeros(len(state)), inputs,
                              scale=scale, max_displacement=max_displacement), max_displacement / scale)
    else:
        for index, t in enumerate(times):
            epsilon = model(state, state.new_full((len(state),), float(t) / 99), inputs,
                            scale=scale, max_displacement=max_displacement)
            clean = bounded((state - (1 - alpha[t]).sqrt() * epsilon) / alpha[t].sqrt(), max_displacement / scale)
            if arm == 'ray_diffusion':
                clean[:, 1:] = 0
                epsilon[:, 1:] = 0
                if 'ray_limits' in inputs:
                    clean[:, 0] = torch.maximum(torch.minimum(clean[:, 0], inputs['ray_limits'][:, 1] / scale),
                                                inputs['ray_limits'][:, 0] / scale)
            if index + 1 == len(times):
                state = clean
            else:
                a = alpha[times[index + 1]]
                state = a.sqrt() * clean + (1 - a).sqrt() * epsilon
    proposed = inputs['prior'] + scale * torch.bmm(inputs['basis'], state[:, :, None]).squeeze(-1)
    return physical_backtrack(proposed, inputs, max_displacement, range_tolerance)
