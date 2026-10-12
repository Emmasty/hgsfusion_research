"""Image-pixel candidates with LiDAR depth supervision (VoD camera 2)."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, RADAR_ROOT, RHGM_DIR, in_range, read_calib


def calibration(path):
    fields = {key: np.fromstring(value, sep=" ", dtype=np.float64)
              for line in Path(path).read_text().splitlines() if ":" in line
              for key, value in [line.split(":", 1)]}
    return read_calib(path), fields["P2"].reshape(3, 4)


def project(xyz, to_camera, p2):
    camera = xyz @ to_camera[:3, :3].T + to_camera[:3, 3]
    homogeneous = camera @ p2[:, :3].T + p2[:, 3]
    depth = camera[:, 2]
    valid = (depth > 0.1) & (homogeneous[:, 2] > 0.1)
    uv = np.zeros((len(xyz), 2), dtype=np.float64)
    uv[valid] = homogeneous[valid, :2] / homogeneous[valid, 2, None]
    return uv, depth, valid


def unproject(uv, depth, radar_to_camera, p2):
    # VoD P2 has third row [0, 0, 1, 0]. Check this assumption explicitly.
    if not np.allclose(p2[2], [0, 0, 1, 0], atol=1e-5):
        raise ValueError("Expected KITTI-style P2 third row [0, 0, 1, 0]")
    rays = np.column_stack((uv * depth[:, None], depth)) - p2[:, 3]
    camera = rays @ np.linalg.inv(p2[:, :3]).T
    camera_to_radar = np.linalg.inv(radar_to_camera)
    return (camera @ camera_to_radar[:3, :3].T + camera_to_radar[:3, 3]).astype(np.float32)


def _record(source, frame_id):
    path = Path(source) / f"{frame_id}.pkl.npy"
    record = np.load(path, allow_pickle=True).item()
    for key in ("real_points", "virtual_points"):
        value = np.asarray(record[key], dtype=np.float32)
        if value.ndim != 2 or value.shape[1] != 15:
            raise ValueError(f"{path}: {key} must have 15 columns")
        record[key] = value
    return record


def make_candidates(frame_id, source=RHGM_DIR, radar_root=RADAR_ROOT,
                    lidar_root=LIDAR_ROOT, max_candidates=0, rng=None,
                    return_indices=False):
    """Use RHGM only for candidate pixel UV/class, never its predicted depth."""
    radar_root, lidar_root = Path(radar_root), Path(lidar_root)
    record = _record(source, frame_id)
    real, virtual = record["real_points"], record["virtual_points"]
    virtual_indices = np.arange(len(virtual), dtype=np.int64)
    if max_candidates and len(virtual) > max_candidates:
        rng = np.random.default_rng() if rng is None else rng
        virtual_indices = rng.choice(len(virtual), max_candidates, replace=False)
        virtual = virtual[virtual_indices]
    radar_to_camera, p2 = calibration(radar_root / "training/calib" / f"{frame_id}.txt")
    image_file = lidar_root / "training/image_2" / f"{frame_id}.jpg"
    with Image.open(image_file) as image:
        width, height = image.size
    if not len(real) or not len(virtual):
        empty = np.empty((0, 28), np.float32)
        result = (record, empty, np.empty((0, 2)), np.empty((0,)),
                  np.empty((0, 15)), radar_to_camera, p2)
        return result + (np.empty(0, np.int64), np.empty(0, np.int64)) if return_indices else result

    candidate_uv, _, candidate_ok = project(virtual[:, :3], radar_to_camera, p2)
    radar_uv, radar_depth, radar_ok = project(real[:, :3], radar_to_camera, p2)
    candidate_ok &= ((candidate_uv[:, 0] >= 0) & (candidate_uv[:, 0] < width)
                     & (candidate_uv[:, 1] >= 0) & (candidate_uv[:, 1] < height))
    radar_ok &= ((radar_uv[:, 0] >= 0) & (radar_uv[:, 0] < width)
                 & (radar_uv[:, 1] >= 0) & (radar_uv[:, 1] < height))
    candidate_ok &= virtual[:, 7:15].sum(axis=1) > 0
    radar_ok &= real[:, 7:15].sum(axis=1) > 0
    candidate_classes = np.argmax(virtual[:, 7:15], axis=1)
    radar_classes = np.argmax(real[:, 7:15], axis=1)
    selected = []
    anchors = []
    for category in range(8):
        candidate_idx = np.flatnonzero(candidate_ok & (candidate_classes == category))
        radar_idx = np.flatnonzero(radar_ok & (radar_classes == category))
        if not len(candidate_idx) or not len(radar_idx):
            continue
        _, near = cKDTree(radar_uv[radar_idx]).query(candidate_uv[candidate_idx], k=1)
        selected.append(candidate_idx)
        anchors.append(radar_idx[near])
    if not selected:
        empty = np.empty((0, 28), np.float32)
        result = (record, empty, np.empty((0, 2)), np.empty((0,)),
                  np.empty((0, 15)), radar_to_camera, p2)
        return result + (np.empty(0, np.int64), np.empty(0, np.int64)) if return_indices else result
    selected = np.concatenate(selected)
    anchors = np.concatenate(anchors)
    candidate = virtual[selected]
    seed = real[anchors]
    uv = candidate_uv[selected]
    anchor_uv = radar_uv[anchors]
    anchor_depth = radar_depth[anchors]
    seed_scale = np.array([50, 25, 3, 20, 10, 10, 1] + [1] * 8)
    seed_features = np.clip(seed / seed_scale, -5, 5)
    norm_uv = np.array([width, height])
    features = np.concatenate((seed_features,
                               uv / norm_uv,
                               (uv - anchor_uv) / norm_uv,
                               anchor_depth[:, None] / 50,
                               candidate[:, 7:15]), axis=1).astype(np.float32)
    result = (record, features, uv, anchor_depth, candidate, radar_to_camera, p2)
    return result + (virtual_indices[selected], anchors) if return_indices else result


def supervised_pairs(frame_id, source=RHGM_DIR, radar_root=RADAR_ROOT,
                     lidar_root=LIDAR_ROOT, max_candidates=512,
                     pixel_radius=3.0, max_log_ratio=0.4, rng=None):
    record, features, uv, anchor_depth, _, _, p2 = make_candidates(
        frame_id, source, radar_root, lidar_root, max_candidates, rng)
    if not len(features):
        return features, np.empty((0, 1), np.float32)
    lidar_root = Path(lidar_root)
    xyz = np.fromfile(lidar_root / "training/velodyne" / f"{frame_id}.bin",
                      dtype=np.float32).reshape(-1, 4)[:, :3]
    lidar_to_camera = read_calib(lidar_root / "training/calib" / f"{frame_id}.txt")
    lidar_uv, lidar_depth, valid = project(xyz, lidar_to_camera, p2)
    lidar_uv, lidar_depth = lidar_uv[valid], lidar_depth[valid]
    if not len(lidar_uv):
        return features[:0], np.empty((0, 1), np.float32)
    distance, nearest = cKDTree(lidar_uv).query(uv, k=1)
    depth = lidar_depth[nearest]
    log_ratio = np.log(depth / anchor_depth)
    good = (distance <= pixel_radius) & (np.abs(log_ratio) <= max_log_ratio)
    return features[good], log_ratio[good, None].astype(np.float32)
