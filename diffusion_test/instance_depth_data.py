"""Independent instance groups: every assigned radar return conditions joint depth diffusion."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from common import LIDAR_ROOT, RADAR_ROOT, read_calib
from depth_data import calibration, project


RADAR_SCALE = np.array([50, 25, 3, 20, 10, 10, 1], dtype=np.float32)


def load_instance_groups(frame_id, mask_file, radar_root=RADAR_ROOT,
                         image_root=LIDAR_ROOT, points_per_mask=128,
                         patch_size=11, rng=None):
    """Return groups and all foreground real points; no RHGM files are read."""
    if points_per_mask < 1 or patch_size < 3 or patch_size % 2 != 1:
        raise ValueError("points_per_mask must be positive; patch_size must be odd >= 3")
    rng = np.random.default_rng() if rng is None else rng
    data = np.load(mask_file)
    masks = np.asarray(data["masks"], dtype=bool)
    classes = np.asarray(data["classes"], dtype=np.int64)
    scores = (np.asarray(data["scores"], dtype=np.float32) if "scores" in data
              else np.ones(len(classes), dtype=np.float32))
    if masks.ndim != 3 or len(masks) != len(classes) or len(scores) != len(classes):
        raise ValueError("mask file must have aligned masks[N,H,W], classes and scores")
    image_path = Path(image_root) / "training/image_2" / f"{frame_id}.jpg"
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    if masks.shape[1:] != (height, width):
        raise ValueError(f"mask size {masks.shape[1:]} != image size {(height, width)}")
    # Give each pixel to one instance; higher-confidence masks win overlaps.
    owner = np.full((height, width), -1, dtype=np.int32)
    for index in np.argsort(scores, kind="stable"):
        if 0 <= classes[index] < 8:
            owner[masks[index]] = index
    raw_path = Path(radar_root) / "training/velodyne" / f"{frame_id}.bin"
    raw = np.fromfile(raw_path, dtype=np.float32).reshape(-1, 7)
    r2c, p2 = calibration(Path(radar_root) / "training/calib" / f"{frame_id}.txt")
    radar_uv, radar_depth, radar_ok = project(raw[:, :3], r2c, p2)
    radar_ok &= ((radar_uv[:, 0] >= 0) & (radar_uv[:, 0] < width)
                 & (radar_uv[:, 1] >= 0) & (radar_uv[:, 1] < height))
    radar_px = np.rint(radar_uv).astype(np.int64)
    radar_px[:, 0] = np.clip(radar_px[:, 0], 0, width - 1)
    radar_px[:, 1] = np.clip(radar_px[:, 1], 0, height - 1)
    radar_owner = np.full(len(raw), -1, dtype=np.int32)
    radar_owner[radar_ok] = owner[radar_px[radar_ok, 1], radar_px[radar_ok, 0]]
    foreground = np.flatnonzero(radar_owner >= 0)
    real = np.concatenate((raw[foreground],
                           np.eye(8, dtype=np.float32)[classes[radar_owner[foreground]]]),
                          axis=1).astype(np.float32)
    radius = patch_size // 2
    padded = cv2.copyMakeBorder(image, radius, radius, radius, radius,
                                cv2.BORDER_REFLECT_101)
    groups = []
    for mask_index, category in enumerate(classes):
        radar_idx = np.flatnonzero(radar_owner == mask_index)
        ys, xs = np.nonzero(owner == mask_index)
        if not len(radar_idx) or not len(xs):
            continue
        chosen = rng.choice(len(xs), min(points_per_mask, len(xs)), replace=False)
        uv = np.column_stack((xs[chosen], ys[chosen])).astype(np.float64)
        _, nearest = cKDTree(radar_uv[radar_idx]).query(uv, k=1)
        anchor_idx = radar_idx[nearest]
        anchor_depth = radar_depth[anchor_idx]
        onehot = np.eye(8, dtype=np.float32)[category]
        seed = np.concatenate((raw[anchor_idx],
                               np.broadcast_to(onehot, (len(uv), 8))), axis=1)
        seed_scale = np.concatenate((RADAR_SCALE, np.ones(8, np.float32)))
        uv_scale = np.array([width, height], dtype=np.float32)
        features = np.concatenate((np.clip(seed / seed_scale, -5, 5), uv / uv_scale,
                                   (uv - radar_uv[anchor_idx]) / uv_scale,
                                   anchor_depth[:, None] / 50,
                                   np.broadcast_to(onehot, (len(uv), 8))), axis=1).astype(np.float32)
        radar_features = np.concatenate((np.clip(raw[radar_idx] / RADAR_SCALE, -5, 5),
                                         radar_uv[radar_idx] / uv_scale,
                                         radar_depth[radar_idx, None] / 50), axis=1).astype(np.float32)
        patches = np.empty((len(uv), 3, patch_size, patch_size), dtype=np.uint8)
        for n, (x, y) in enumerate(uv.astype(np.int64)):
            patches[n] = padded[y:y + patch_size, x:x + patch_size].transpose(2, 0, 1)
        groups.append({"frame": frame_id, "mask_index": mask_index, "class_id": int(category),
                       "radar_index": radar_idx, "radar_features": radar_features,
                       "features": features, "patches": patches, "uv": uv,
                       "anchor_depth": anchor_depth,
                       "attributes": np.concatenate((raw[anchor_idx, 3:7],
                                                     np.broadcast_to(onehot, (len(uv), 8))),
                                                    axis=1).astype(np.float32),
                       "radar_to_camera": r2c, "p2": p2})
    return groups, real, owner


def supervised_groups(frame_id, mask_file, radar_root=RADAR_ROOT,
                      lidar_root=LIDAR_ROOT, points_per_mask=512,
                      patch_size=11, pixel_radius=3.0, group_size=128, rng=None,
                      class_pixel_radii=None):
    """Only same-instance LiDAR pixels supervise each group; no depth-ratio gate."""
    if pixel_radius <= 0 or group_size < 1:
        raise ValueError("pixel_radius and group_size must be positive")
    class_pixel_radii = {} if class_pixel_radii is None else dict(class_pixel_radii)
    if any(category not in range(8) or radius <= 0
           for category, radius in class_pixel_radii.items()):
        raise ValueError("class pixel radii must map IDs 0-7 to positive radii")
    groups, _, owner = load_instance_groups(frame_id, mask_file, radar_root,
                                            lidar_root, points_per_mask, patch_size, rng)
    lidar_path = Path(lidar_root) / "training/velodyne" / f"{frame_id}.bin"
    lidar = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)[:, :3]
    l2c = read_calib(Path(lidar_root) / "training/calib" / f"{frame_id}.txt")
    _, p2 = calibration(Path(radar_root) / "training/calib" / f"{frame_id}.txt")
    lidar_uv, lidar_depth, lidar_ok = project(lidar, l2c, p2)
    height, width = owner.shape
    lidar_ok &= ((lidar_uv[:, 0] >= 0) & (lidar_uv[:, 0] < width)
                 & (lidar_uv[:, 1] >= 0) & (lidar_uv[:, 1] < height))
    lidar_px = np.rint(lidar_uv).astype(np.int64)
    lidar_px[:, 0] = np.clip(lidar_px[:, 0], 0, width - 1)
    lidar_px[:, 1] = np.clip(lidar_px[:, 1], 0, height - 1)
    lidar_owner = np.full(len(lidar), -1, dtype=np.int32)
    lidar_owner[lidar_ok] = owner[lidar_px[lidar_ok, 1], lidar_px[lidar_ok, 0]]
    examples = []
    counts = {"candidates": 0, "matched": 0, "instances": len(groups),
              "matched_by_class": {}}
    for group in groups:
        counts["candidates"] += len(group["uv"])
        lidar_idx = np.flatnonzero(lidar_owner == group["mask_index"])
        if not len(lidar_idx):
            continue
        distance, nearest = cKDTree(lidar_uv[lidar_idx]).query(group["uv"], k=1)
        radius = class_pixel_radii.get(group["class_id"], pixel_radius)
        selected = np.flatnonzero(distance <= radius)
        counts["matched"] += len(selected)
        category = group["class_id"]
        counts["matched_by_class"][category] = (counts["matched_by_class"].get(category, 0)
                                                + len(selected))
        if not len(selected):
            continue
        z_lidar = lidar_depth[lidar_idx[nearest[selected]]].astype(np.float32)
        z_anchor = group["anchor_depth"][selected].astype(np.float32)
        target = np.log(z_lidar / z_anchor).astype(np.float32)
        for start in range(0, len(selected), group_size):
            ids = selected[start:start + group_size]
            examples.append({"radar": group["radar_features"],
                             "features": group["features"][ids],
                             "patches": group["patches"][ids],
                             "target": target[start:start + group_size, None],
                             "anchor_depth": z_anchor[start:start + group_size, None],
                             "lidar_depth": z_lidar[start:start + group_size, None]})
    return examples, counts


def collate_groups(examples):
    """Pad variable-size radar sets and candidate groups for one batch."""
    import torch

    batch = len(examples)
    n_radar = max(len(item["radar"]) for item in examples)
    n_candidate = max(len(item["features"]) for item in examples)
    patch_size = examples[0]["patches"].shape[-1]
    radar = torch.zeros((batch, n_radar, 10), dtype=torch.float32)
    radar_mask = torch.zeros((batch, n_radar), dtype=torch.bool)
    features = torch.zeros((batch, n_candidate, 28), dtype=torch.float32)
    patches = torch.zeros((batch, n_candidate, 3, patch_size, patch_size), dtype=torch.uint8)
    candidate_mask = torch.zeros((batch, n_candidate), dtype=torch.bool)
    target = torch.zeros((batch, n_candidate, 1), dtype=torch.float32)
    anchor_depth = torch.zeros_like(target)
    lidar_depth = torch.zeros_like(target)
    for i, item in enumerate(examples):
        nr, nc = len(item["radar"]), len(item["features"])
        radar[i, :nr] = torch.from_numpy(item["radar"])
        radar_mask[i, :nr] = True
        features[i, :nc] = torch.from_numpy(item["features"])
        patches[i, :nc] = torch.from_numpy(item["patches"])
        candidate_mask[i, :nc] = True
        if "target" in item:
            target[i, :nc] = torch.from_numpy(item["target"])
            anchor_depth[i, :nc] = torch.from_numpy(item["anchor_depth"])
            lidar_depth[i, :nc] = torch.from_numpy(item["lidar_depth"])
    return (radar, radar_mask, features, patches, candidate_mask,
            target, anchor_depth, lidar_depth)
