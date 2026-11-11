"""Source-local XYZ diffusion. Neither the denoiser nor sampling accepts LiDAR.

Candidate order is arbitrary: self-attention mixes candidates only within the
same radar source, with padding masked out. An optional state-driven sampler
refreshes image K/V from a detached clean prediction at low noise levels.
"""
import math
from typing import NamedTuple

import torch
from torch import nn

from diffusion_online.image_cross_attention import LocalImageDepthDenoiser


class PointGroups(NamedTuple):
    index: torch.Tensor
    valid: torch.Tensor
    sources: torch.Tensor

    def pack(self, tensor):
        shape = (*self.valid.shape, *tensor.shape[1:])
        return tensor.new_zeros((self.valid.numel(), *tensor.shape[1:])).index_copy(
            0, self.index, tensor).reshape(shape)

    def unpack(self, tensor):
        return tensor.reshape(self.valid.numel(), *tensor.shape[2:])[self.index]


def group_candidates(source_index, samples_per_anchor):
    """Pack even partial/OOB-filtered source groups without mixing sources."""
    sources, inverse, counts = torch.unique(source_index, sorted=True,
                                            return_inverse=True, return_counts=True)
    if len(counts) and counts.max() > samples_per_anchor:
        raise ValueError('More candidates than SAMPLES_PER_ANCHOR for a radar source')
    order = inverse.argsort(stable=True)
    starts = counts.cumsum(0) - counts
    ordered_slots = torch.arange(len(source_index), device=source_index.device) - starts[inverse[order]]
    slots = torch.empty_like(ordered_slots).scatter(0, order, ordered_slots)
    index = inverse * samples_per_anchor + slots
    valid = torch.zeros(len(sources) * samples_per_anchor, device=source_index.device, dtype=torch.bool)
    valid[index] = True
    return PointGroups(index, valid.reshape(-1, samples_per_anchor), sources)


def bound_displacement(vector, radius):
    """Euclidean bound, not three independent axis clamps."""
    return vector * (radius / vector.norm(dim=-1, keepdim=True).clamp_min(radius))


class LocalImagePointSetDenoiser(LocalImageDepthDenoiser):
    """Radar + noisy XYZ queries, within-source attention, local image K/V."""
    def __init__(self, image_channels, hidden_dim=64, num_heads=4, window_size=3, gain_init=.1):
        super().__init__(image_channels, hidden_dim, num_heads, window_size, gain_init)
        # Reuse the camera token encoder, not the inherited scalar-depth heads.
        del self.net
        self.query_projection = nn.Sequential(
            nn.Linear(65 + 3 + 3 + 16, hidden_dim), nn.SiLU(), nn.LayerNorm(hidden_dim))
        self.group_attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=0.)
        self.group_norm = nn.LayerNorm(hidden_dim)
        self.group_ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.SiLU(),
                                       nn.Linear(hidden_dim * 2, hidden_dim))
        self.group_output_norm = nn.LayerNorm(hidden_dim)
        self.radar_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3))
        self.image_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3))

    def forward(self, noisy, normalized_time, condition, image_context, groups, prior_offset):
        if noisy.shape != (len(condition), 3):
            raise ValueError('Point-set noisy state must be [candidates, 3]')
        phase = normalized_time[:, None] * self.time_frequencies[None]
        query = self.query_projection(torch.cat((condition, noisy, prior_offset,
                                                 phase.sin(), phase.cos()), dim=1))
        packed = groups.pack(query)
        update, _ = self.group_attention(packed, packed, packed,
                                         key_padding_mask=~groups.valid, need_weights=False)
        packed = self.group_norm(packed + update)
        packed = self.group_output_norm(packed + self.group_ffn(packed))
        query = groups.unpack(packed)
        count, length = image_context.valid.shape
        head_width = self.hidden_dim // self.num_heads
        q = query.reshape(count, self.num_heads, 1, head_width)
        k = image_context.key.reshape(count, length, self.num_heads, head_width).transpose(1, 2)
        v = image_context.value.reshape(count, length, self.num_heads, head_width).transpose(1, 2)
        valid = image_context.valid[:, None, None, :]
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(head_width)
        weights = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(-1)
        weights = weights.masked_fill(~valid, 0)
        attended = (weights @ v).reshape(count, self.hidden_dim)
        image_update = self.image_head(self.output_norm(query + self.output_projection(attended)))
        available = image_context.valid.any(1).to(query.dtype) * image_context.quality
        return self.radar_head(query) + self.image_gain * available[:, None] * image_update


def predict_point_set_noise(denoiser, state, normalized_time, alpha, condition,
                            context, groups, prior_offset, max_normalized_displacement,
                            image_sampler=None, branch='sampling'):
    """Shared training/inference predictor-corrector; no teacher input.

    Low-noise rows first estimate clean XYZ with the original context, then
    predict epsilon again at the SAME noisy state/time with refreshed K/V.
    High-noise rows use the original prediction. Coordinate selection is
    detached, but the final epsilon and resampled features remain trainable.
    """
    active = image_sampler.eligible(normalized_time) if image_sampler is not None else None
    refresh = active is not None and bool(active.any())
    # DDIM uses a common t: a preview that only chooses a grid needs no graph.
    # Random-time supervision can mix t across groups, so preserve its high-t
    # prediction graph rather than detaching the whole mixed batch.
    with torch.set_grad_enabled(torch.is_grad_enabled() and not (refresh and bool(active.all()))):
        first = denoiser(state, normalized_time, condition, context, groups, prior_offset)
    if not refresh:
        return first
    with torch.no_grad():
        clean = bound_displacement((state.detach() - (1 - alpha).sqrt() * first.detach()) / alpha.sqrt(),
                                   max_normalized_displacement)
    refreshed = image_sampler.refresh(clean, active, branch)
    corrected = denoiser(state, normalized_time, condition, refreshed, groups, prior_offset)
    return torch.where(active[:, None], corrected, first)


def sample_point_set(denoiser, alpha_bar, condition, context, groups, prior_offset,
                     steps, scale_m, max_displacement, generator=None, image_sampler=None):
    """Differentiable bounded DDIM; training/eval use the same joint denoiser."""
    times = torch.linspace(len(alpha_bar) - 1, 0, steps, device=condition.device).round().long()
    state = torch.randn((len(condition), 3), device=condition.device, generator=generator)
    for index, time in enumerate(times):
        alpha = alpha_bar[time]
        normalized_time = state.new_full((len(state),), float(time) / (len(alpha_bar) - 1))
        epsilon = predict_point_set_noise(denoiser, state, normalized_time, alpha,
            condition, context, groups, prior_offset, max_displacement / scale_m, image_sampler)
        clean = bound_displacement((state - (1 - alpha).sqrt() * epsilon) / alpha.sqrt(),
                                   max_displacement / scale_m)
        if index + 1 == len(times):
            state = clean
        else:
            next_alpha = alpha_bar[times[index + 1]]
            state = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * epsilon
    return state * scale_m


def constrain_generated_points(prior, displacement, source, radar_to_cam, projection,
                               augmentation, pc_range, image_shape, max_displacement,
                               range_tolerance):
    """Backtrack XYZ moves into FOV/range bounds, without consulting a teacher.

    The fallback is the original candidate; invalid fallback points are marked
    invalid rather than silently advertised as physically valid.
    """
    displacement = bound_displacement(displacement, max_displacement)
    output = prior
    accepted = torch.zeros(len(prior), device=prior.device, dtype=torch.bool)
    fraction = prior.new_zeros(len(prior))
    height, width = image_shape
    source_range = source.norm(dim=1)
    for iteration in range(11):
        factor = .5 ** iteration if iteration < 10 else 0.
        candidate = prior + factor * displacement
        homogeneous = torch.cat((candidate, torch.ones_like(candidate[:, :1])), 1)
        camera = homogeneous @ radar_to_cam.T
        projected = camera @ projection.T
        uv = projected[:, :2] / camera[:, 2:3].clamp_min(1e-4)
        augmented = (homogeneous @ augmentation.T)[:, :3]
        valid = (torch.isfinite(candidate).all(1) & torch.isfinite(uv).all(1) &
                 (camera[:, 2] > .1) & (uv[:, 0] >= 0) & (uv[:, 0] < width) &
                 (uv[:, 1] >= 0) & (uv[:, 1] < height) &
                 (augmented >= pc_range[:3]).all(1) & (augmented < pc_range[3:]).all(1) &
                 ((candidate.norm(dim=1) - source_range).abs() <= range_tolerance + 1e-5))
        use = valid & ~accepted
        output = torch.where(use[:, None], candidate, output)
        fraction = torch.where(use, torch.full_like(fraction, factor), fraction)
        accepted = accepted | valid
        # Accepted points never change in later passes; keep every fallback
        # factor for unresolved points, but stop once the entire frame is valid.
        if bool(accepted.all()):
            break
    return output, accepted, fraction
