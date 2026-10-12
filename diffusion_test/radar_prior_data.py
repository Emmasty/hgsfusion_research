"""Radar anchored spherical candidates. LiDAR is accessed only by match_lidar()."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, RADAR_ROOT, in_range, read_calib
from depth_data import calibration, project


RAW_SCALE = np.array([50, 25, 3, 20, 10, 10, 4], np.float32)
FEATURE_DIM = 23


def spherical(xyz):
    distance = np.linalg.norm(xyz, axis=1)
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
    elevation = np.arctan2(xyz[:, 2], np.linalg.norm(xyz[:, :2], axis=1))
    return distance, azimuth, elevation


def xyz_from_spherical(distance, azimuth, elevation):
    flat = distance * np.cos(elevation)
    return np.column_stack((flat * np.cos(azimuth), flat * np.sin(azimuth),
                            distance * np.sin(elevation))).astype(np.float32)


def soft_mask_proxy(mask_file, height, width):
    """Instance score times binary support; not a calibrated pixel probability."""
    if mask_file is None:
        return np.zeros((height, width), np.float32)
    record = np.load(mask_file)
    masks = np.asarray(record["masks"], dtype=bool)
    scores = np.asarray(record["scores"], dtype=np.float32)
    if masks.ndim != 3 or masks.shape[1:] != (height, width) or len(masks) != len(scores):
        raise ValueError(f"{mask_file}: invalid mask dimensions")
    proxy = np.zeros((height, width), np.float32)
    for mask, score in zip(masks, scores):
        np.maximum(proxy, mask.astype(np.float32) * float(score), out=proxy)
    return proxy


def make_candidates(frame, radar_root=RADAR_ROOT, image_root=LIDAR_ROOT,
                    mask_file=None, samples_per_anchor=8, sigma_range=0.4,
                    sigma_az_deg=1.0, sigma_el_deg=0.5, patch_size=9,
                    max_anchors=0, seed=42):
    """Sample a radar-only prior; camera pixels supply conditions, never a gate."""
    if samples_per_anchor < 1 or patch_size < 3 or patch_size % 2 != 1:
        raise ValueError("samples_per_anchor >= 1 and odd patch_size >= 3 required")
    if min(sigma_range, sigma_az_deg, sigma_el_deg) <= 0 or max_anchors < 0:
        raise ValueError("prior sigmas must be positive and max_anchors nonnegative")
    radar_root, image_root = Path(radar_root), Path(image_root)
    image = cv2.imread(str(image_root / "training/image_2" / f"{frame}.jpg"))
    if image is None:
        raise FileNotFoundError(image_root / "training/image_2" / f"{frame}.jpg")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    raw = np.fromfile(radar_root / "training/velodyne" / f"{frame}.bin",
                      dtype=np.float32).reshape(-1, 7)
    r2c, p2 = calibration(radar_root / "training/calib" / f"{frame}.txt")
    anchor_uv, anchor_depth, camera_front = project(raw[:, :3], r2c, p2)
    usable = np.isfinite(raw).all(axis=1) & in_range(raw[:, :3])
    anchor_ids = np.flatnonzero(usable)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(frame)]))
    if max_anchors and len(anchor_ids) > max_anchors:
        anchor_ids = np.sort(rng.choice(anchor_ids, max_anchors, replace=False))
    if not len(anchor_ids):
        raise ValueError(f"frame {frame} has no radar returns in detector range")
    anchors = raw[anchor_ids]
    range0, az0, el0 = spherical(anchors[:, :3])
    count = len(anchor_ids) * samples_per_anchor
    repeated = np.repeat(np.arange(len(anchor_ids)), samples_per_anchor)
    dr = rng.normal(0, sigma_range, count)
    da = rng.normal(0, np.deg2rad(sigma_az_deg), count)
    de = rng.normal(0, np.deg2rad(sigma_el_deg), count)
    prior_xyz = xyz_from_spherical(np.maximum(0.1, range0[repeated] + dr),
                                   az0[repeated] + da, el0[repeated] + de)
    candidate_uv, prior_depth, candidate_ok = project(prior_xyz, r2c, p2)
    candidate_ok &= np.isfinite(prior_xyz).all(axis=1)
    prior_xyz = prior_xyz[candidate_ok]
    candidate_uv = candidate_uv[candidate_ok]
    prior_depth = prior_depth[candidate_ok].astype(np.float32)
    repeated = repeated[candidate_ok]
    source_index = anchor_ids[repeated]
    # All usable radar returns, including returns with no segmentation mask,
    # participate in local geometry encoding.
    visible_xyz = raw[np.flatnonzero(usable), :3]
    tree = cKDTree(visible_xyz)
    _, near = tree.query(anchors[:, :3], k=min(8, len(visible_xyz)))
    near = np.atleast_2d(near)
    if near.shape[0] != len(anchors):
        near = near.T
    rel = visible_xyz[near] - anchors[:, None, :3]
    local_mean = rel.mean(axis=1).astype(np.float32)
    local_std = rel.std(axis=1).astype(np.float32)
    px = np.rint(candidate_uv).astype(np.int64)
    px[:, 0] = np.clip(px[:, 0], 0, width - 1)
    px[:, 1] = np.clip(px[:, 1], 0, height - 1)
    image_visible = (candidate_uv[:, 0] >= 0) & (candidate_uv[:, 0] < width)
    image_visible &= (candidate_uv[:, 1] >= 0) & (candidate_uv[:, 1] < height)
    image_visible &= prior_depth > 0.1
    score_map = soft_mask_proxy(mask_file, height, width)
    mask_score = np.where(image_visible, score_map[px[:, 1], px[:, 0]], 0)
    radius = patch_size // 2
    padded = cv2.copyMakeBorder(image, radius, radius, radius, radius,
                                cv2.BORDER_REFLECT_101)
    patches = np.empty((len(px), 3, patch_size, patch_size), np.uint8)
    quality = np.empty(len(px), np.float32)
    for k, (x, y) in enumerate(px):
        if not image_visible[k]:
            patches[k] = 0
            quality[k] = 0
            continue
        patch = padded[y:y + patch_size, x:x + patch_size]
        patches[k] = patch.transpose(2, 0, 1)
        saturated = np.all(patch >= 250, axis=2) | np.all(patch <= 5, axis=2)
        quality[k] = 1.0 - saturated.mean()
    uv_scale = np.array([width, height], np.float32)
    features = np.concatenate((
        np.clip(anchors[repeated] / RAW_SCALE, -5, 5),
        local_mean[repeated] / 5, local_std[repeated] / 5,
        (prior_xyz - anchors[repeated, :3]) / 2,
        anchor_depth[anchor_ids[repeated], None].astype(np.float32) / 50,
        np.clip(candidate_uv.astype(np.float32) / uv_scale, -1, 2),
        (candidate_uv - anchor_uv[source_index]).astype(np.float32) / uv_scale,
        mask_score[:, None], quality[:, None]), axis=1).astype(np.float32)
    assert features.shape[1] == FEATURE_DIM
    camera_origin = np.linalg.inv(r2c)[:3, 3]
    ray_radar = ((prior_xyz - camera_origin) / prior_depth[:, None]).astype(np.float32)
    return {"frame": frame, "raw_radar": raw, "source_index": source_index,
            "prior_xyz": prior_xyz, "prior_depth": prior_depth,
            "uv": candidate_uv, "features": features, "patches": patches,
            "ray_radar": ray_radar,
            "mask_score": mask_score, "image_quality": quality,
            "image_visible": image_visible,
            "radar_to_camera": r2c, "p2": p2, "image_shape": (height, width),
            "valid_anchor_count": len(anchor_ids),
            "image_visible_anchor_count": int(np.count_nonzero(
                camera_front[anchor_ids] &
                (anchor_uv[anchor_ids, 0] >= 0) & (anchor_uv[anchor_ids, 0] < width) &
                (anchor_uv[anchor_ids, 1] >= 0) & (anchor_uv[anchor_ids, 1] < height)))}


def match_lidar(data, lidar_root=LIDAR_ROOT, pixel_radius=2.0):
    """Evaluation/training only: match nearest projected LiDAR return by pixels."""
    if pixel_radius <= 0:
        raise ValueError("pixel_radius must be positive")
    frame = data["frame"]
    lidar_root = Path(lidar_root)
    xyz = np.fromfile(lidar_root / "training/velodyne" / f"{frame}.bin",
                      dtype=np.float32).reshape(-1, 4)[:, :3]
    l2c = read_calib(lidar_root / "training/calib" / f"{frame}.txt")
    uv, depth, valid = project(xyz, l2c, data["p2"])
    height, width = data["image_shape"]
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] < width)
    valid &= (uv[:, 1] >= 0) & (uv[:, 1] < height)
    uv, depth = uv[valid], depth[valid]
    if not len(uv):
        return np.zeros(len(data["uv"]), bool), np.zeros(len(data["uv"]), np.float32)
    gap, nearest = cKDTree(uv).query(data["uv"], k=1)
    matched = (gap <= pixel_radius) & data["image_visible"]
    return matched, depth[nearest].astype(np.float32)
