"""Small, independent data/model helpers for the VoD diffusion pilot."""

from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn


REPO = Path(__file__).resolve().parents[1]
RADAR_ROOT = REPO / "data/vod_radar_5frames"
LIDAR_ROOT = REPO / "data/vod_lidar"
RHGM_DIR = RADAR_ROOT / "training/mask_maskformer_with_label_k_1_gauss_k_4_uniform"
POINT_RANGE = np.array([0, -25.6, -3, 51.2, 25.6, 2], dtype=np.float32)


def frame_ids(split, radar_root=RADAR_ROOT):
    path = Path(radar_root) / "ImageSets" / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_real(frame_id, source=RHGM_DIR):
    path = Path(source) / f"{frame_id}.pkl.npy"
    if not path.is_file():
        raise FileNotFoundError(path)
    # Existing project files are dictionaries serialized by numpy/pickle.
    record = np.load(path, allow_pickle=True).item()
    real = np.asarray(record["real_points"], dtype=np.float32)
    if real.ndim != 2 or real.shape[1] != 15:
        raise ValueError(f"{path}: expected real_points with 15 columns, got {real.shape}")
    return real


def read_calib(path):
    fields = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            name, values = line.split(":", 1)
            fields[name] = np.fromstring(values, sep=" ", dtype=np.float64)
    rect = np.eye(4, dtype=np.float64)
    velo = np.eye(4, dtype=np.float64)
    rect[:3, :3] = fields["R0_rect"].reshape(3, 3)
    velo[:3, :] = fields["Tr_velo_to_cam"].reshape(3, 4)
    return rect @ velo


def lidar_in_radar(frame_id, radar_root=RADAR_ROOT, lidar_root=LIDAR_ROOT):
    radar_root, lidar_root = Path(radar_root), Path(lidar_root)
    lidar_file = lidar_root / "training/velodyne" / f"{frame_id}.bin"
    points = np.fromfile(lidar_file, dtype=np.float32).reshape(-1, 4)[:, :3]
    radar_to_rect = read_calib(radar_root / "training/calib" / f"{frame_id}.txt")
    lidar_to_rect = read_calib(lidar_root / "training/calib" / f"{frame_id}.txt")
    lidar_to_radar = np.linalg.solve(radar_to_rect, lidar_to_rect)
    return (points @ lidar_to_radar[:3, :3].T + lidar_to_radar[:3, 3]).astype(np.float32)


def in_range(xyz):
    return np.all((xyz >= POINT_RANGE[:3]) & (xyz < POINT_RANGE[3:]), axis=-1)


def make_pairs(frame_id, source=RHGM_DIR, radar_root=RADAR_ROOT,
               lidar_root=LIDAR_ROOT, k=8, radius=2.0, max_seeds=64, rng=None):
    """Use the k nearest training LiDAR points as a local offset target."""
    rng = np.random.default_rng() if rng is None else rng
    seeds = load_real(frame_id, source)
    seeds = seeds[in_range(seeds[:, :3]) & (seeds[:, 7:15].sum(axis=1) > 0)]
    if len(seeds) > max_seeds:
        seeds = seeds[rng.choice(len(seeds), max_seeds, replace=False)]
    if not len(seeds):
        return np.empty((0, 15), np.float32), np.empty((0, k, 3), np.float32)
    lidar = lidar_in_radar(frame_id, radar_root, lidar_root)
    lidar = lidar[in_range(lidar)]
    if len(lidar) < k:
        return np.empty((0, 15), np.float32), np.empty((0, k, 3), np.float32)
    distances, indices = cKDTree(lidar).query(seeds[:, :3], k=k, workers=1)
    good = np.asarray(distances)[:, -1] <= radius
    seeds = seeds[good]
    offsets = lidar[np.asarray(indices)[good]] - seeds[:, None, :3]
    return seeds.astype(np.float32), offsets.astype(np.float32)


def condition(seeds):
    """Normalize radar coordinates and attributes; preserve 8 class indicators."""
    scale = seeds.new_tensor([50, 25, 3, 20, 10, 10, 1] + [1] * 8)
    return torch.clamp(seeds / scale, -5, 5)


class OffsetNet(nn.Module):
    def __init__(self, k=8, hidden=256, diffusion=False):
        super().__init__()
        self.k, self.diffusion = k, diffusion
        width = 15 + (3 * k + 1 if diffusion else 0)
        self.net = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 3 * k),
        )

    def forward(self, seeds, noisy=None, t=None):
        x = condition(seeds)
        if self.diffusion:
            x = torch.cat((x, noisy.reshape(len(seeds), -1), t[:, None]), dim=1)
        return self.net(x).reshape(-1, self.k, 3)


class Schedule(nn.Module):
    def __init__(self, timesteps=100):
        super().__init__()
        # alpha_bar[-1] is close to zero, so sampling starts near the
        # Gaussian distribution used for training's final noisy state.
        beta = torch.linspace(1e-4, 0.1, timesteps)
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, dim=0))

    def loss(self, model, seeds, target):
        batch = len(seeds)
        t = torch.randint(len(self.alpha_bar), (batch,), device=seeds.device)
        a = self.alpha_bar[t, None, None]
        noise = torch.randn_like(target)
        noisy = a.sqrt() * target + (1 - a).sqrt() * noise
        prediction = model(seeds, noisy, t.float() / (len(self.alpha_bar) - 1))
        return torch.nn.functional.mse_loss(prediction, noise)

    @torch.no_grad()
    def sample(self, model, seeds, steps=8):
        """DDIM sampling with eta=0; initial Gaussian noise provides diversity."""
        if steps < 1 or steps > len(self.alpha_bar):
            raise ValueError(f"steps must be between 1 and {len(self.alpha_bar)}")
        sequence = torch.linspace(len(self.alpha_bar) - 1, 0, steps,
                                  device=seeds.device).round().long().unique_consecutive()
        if sequence[-1] != 0:
            sequence = torch.cat((sequence, sequence.new_zeros(1)))
        x = torch.randn((len(seeds), model.k, 3), device=seeds.device)
        for index, t in enumerate(sequence):
            a = self.alpha_bar[t]
            t_batch = torch.full((len(seeds),), t.item() / (len(self.alpha_bar) - 1),
                                 device=seeds.device)
            eps = model(seeds, x, t_batch)
            clean = (x - (1 - a).sqrt() * eps) / a.sqrt()
            if index + 1 == len(sequence):
                x = clean
            else:
                next_a = self.alpha_bar[sequence[index + 1]]
                x = next_a.sqrt() * clean + (1 - next_a).sqrt() * eps
        return x
