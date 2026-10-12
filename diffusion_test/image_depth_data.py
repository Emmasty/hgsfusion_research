"""Per-instance foreground pixels, radar anchors and local RGB patches."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, RADAR_ROOT, read_calib
from depth_data import calibration, project


def make_image_candidates(frame_id, mask_file,
                          radar_root=RADAR_ROOT, lidar_root=LIDAR_ROOT,
                          points_per_mask=128, max_candidates=0,
                          patch_size=11, rng=None):
    """Sample pixels only inside segmented instances containing same-class radar."""
    if patch_size % 2 != 1 or patch_size < 3:
        raise ValueError("patch_size must be odd and at least 3")
    rng = np.random.default_rng() if rng is None else rng
    raw_path = Path(radar_root) / "training/velodyne" / f"{frame_id}.bin"
    raw = np.fromfile(raw_path, dtype=np.float32).reshape(-1, 7)
    data = np.load(mask_file)
    masks = np.asarray(data["masks"], dtype=bool)
    classes = np.asarray(data["classes"], dtype=np.int64)
    if masks.ndim != 3 or masks.shape[0] != len(classes):
        raise ValueError("mask file must contain masks[N,H,W] and classes[N]")
    image_path = Path(lidar_root) / "training/image_2" / f"{frame_id}.jpg"
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    if masks.shape[1:] != (height, width):
        raise ValueError(f"mask/image size mismatch: {masks.shape[1:]} vs {(height, width)}")
    radar_to_camera, p2 = calibration(Path(radar_root) / "training/calib" / f"{frame_id}.txt")
    if len(raw):
        radar_uv, radar_depth, radar_ok = project(raw[:, :3], radar_to_camera, p2)
        radar_ok &= ((radar_uv[:, 0] >= 0) & (radar_uv[:, 0] < width)
                     & (radar_uv[:, 1] >= 0) & (radar_uv[:, 1] < height))
    else:
        radar_uv, radar_depth = np.empty((0, 2)), np.empty((0,))
        radar_ok = np.empty((0,), bool)
    radar_px = np.rint(radar_uv).astype(np.int64)
    radar_px[:, 0] = np.clip(radar_px[:, 0], 0, width - 1)
    radar_px[:, 1] = np.clip(radar_px[:, 1], 0, height - 1)
    scores = np.asarray(data["scores"], dtype=np.float32) if "scores" in data else np.ones(len(masks))
    if len(scores) != len(masks):
        raise ValueError("mask scores must align with masks")
    assigned_class = np.full(len(raw), -1, dtype=np.int64)
    assigned_score = np.full(len(raw), -np.inf, dtype=np.float32)
    eligible = []
    for mask, category, score in zip(masks, classes, scores):
        if category < 0 or category >= 8 or not mask.any():
            eligible.append(np.empty(0, dtype=np.int64))
            continue
        inside = np.flatnonzero(radar_ok & mask[radar_px[:, 1], radar_px[:, 0]])
        eligible.append(inside)
        better = score > assigned_score[inside]
        assigned_class[inside[better]] = category
        assigned_score[inside[better]] = score
    foreground = np.flatnonzero(assigned_class >= 0)
    onehot = np.eye(8, dtype=np.float32)[assigned_class[foreground]]
    real = np.concatenate((raw[foreground], onehot), axis=1).astype(np.float32)
    record = {"real_points": real}
    rows = []
    anchors = []
    categories = []
    for mask, category, inside in zip(masks, classes, eligible):
        if category < 0 or category >= 8 or not mask.any():
            continue
        inside = inside[assigned_class[inside] == category]
        if not len(inside):
            continue
        ys, xs = np.nonzero(mask)
        count = min(points_per_mask, len(xs))
        chosen = rng.choice(len(xs), count, replace=False)
        uv = np.column_stack((xs[chosen], ys[chosen])).astype(np.float64)
        _, nearest = cKDTree(radar_uv[inside]).query(uv, k=1)
        rows.append(uv)
        anchors.append(inside[nearest])
        categories.append(np.full(count, category, np.int64))
    if not rows:
        empty = np.empty((0, 28), np.float32)
        return (record, empty, np.empty((0, 2)), np.empty((0,)),
                np.empty((0, 12), np.float32), np.empty((0, 3, patch_size, patch_size), np.uint8),
                radar_to_camera, p2)
    uv = np.concatenate(rows)
    anchor_idx = np.concatenate(anchors)
    category = np.concatenate(categories)
    if max_candidates and len(uv) > max_candidates:
        selected = rng.choice(len(uv), max_candidates, replace=False)
        uv, anchor_idx, category = uv[selected], anchor_idx[selected], category[selected]
    seed = np.concatenate((raw[anchor_idx],
                           np.eye(8, dtype=np.float32)[category]), axis=1)
    anchor_uv = radar_uv[anchor_idx]
    anchor_depth = radar_depth[anchor_idx]
    class_onehot = np.eye(8, dtype=np.float32)[category]
    seed_scale = np.array([50, 25, 3, 20, 10, 10, 1] + [1] * 8)
    seed_features = np.clip(seed / seed_scale, -5, 5)
    norm_uv = np.array([width, height])
    features = np.concatenate((seed_features, uv / norm_uv,
                               (uv - anchor_uv) / norm_uv,
                               anchor_depth[:, None] / 50,
                               class_onehot), axis=1).astype(np.float32)
    attributes = np.concatenate((seed[:, 3:7], class_onehot), axis=1).astype(np.float32)
    radius = patch_size // 2
    padded = cv2.copyMakeBorder(image, radius, radius, radius, radius,
                                cv2.BORDER_REFLECT_101)
    patches = np.empty((len(uv), 3, patch_size, patch_size), dtype=np.uint8)
    for index, (x, y) in enumerate(uv.astype(np.int64)):
        patches[index] = padded[y:y + patch_size, x:x + patch_size].transpose(2, 0, 1)
    return record, features, uv, anchor_depth, attributes, patches, radar_to_camera, p2


def supervised_image_pairs(frame_id, mask_file,
                           radar_root=RADAR_ROOT, lidar_root=LIDAR_ROOT,
                           points_per_mask=128, max_candidates=0,
                           patch_size=11, pixel_radius=3.0,
                           max_log_ratio=0.4, rng=None):
    _, features, uv, anchor_depth, _, patches, _, p2 = make_image_candidates(
        frame_id, mask_file, radar_root, lidar_root,
        points_per_mask, max_candidates, patch_size, rng)
    if not len(features):
        return features, patches, np.empty((0, 1), np.float32)
    lidar_root = Path(lidar_root)
    xyz = np.fromfile(lidar_root / "training/velodyne" / f"{frame_id}.bin",
                      dtype=np.float32).reshape(-1, 4)[:, :3]
    lidar_to_camera = read_calib(lidar_root / "training/calib" / f"{frame_id}.txt")
    lidar_uv, lidar_depth, valid = project(xyz, lidar_to_camera, p2)
    lidar_uv, lidar_depth = lidar_uv[valid], lidar_depth[valid]
    if not len(lidar_uv):
        return features[:0], patches[:0], np.empty((0, 1), np.float32)
    distance, nearest = cKDTree(lidar_uv).query(uv, k=1)
    log_ratio = np.log(lidar_depth[nearest] / anchor_depth)
    good = (distance <= pixel_radius) & (np.abs(log_ratio) <= max_log_ratio)
    return features[good], patches[good], log_ratio[good, None].astype(np.float32)
