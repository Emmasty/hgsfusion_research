import argparse
import pickle
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pcdet.utils.calibration_kitti import Calibration

parser = argparse.ArgumentParser(description="Compare validation AP and 3D detection boxes")
parser.add_argument("--frame", default="00000", help="VoD validation frame ID")
parser.add_argument("--score-threshold", type=float, default=0.15,
                    help="Visualization threshold only; does not change AP")
args = parser.parse_args()

root = Path("output/cfgs/hgsfusion")
base = root / "hgsfusion_vod/vod_hgsfusion_4gpu"
diff = root / "hgsfusion_vod_online_diffusion_full/online_diffusion_swinL_full_syncbn_4gpu"
out = Path("diffusion_debug01/plots/current_comparison")
out.mkdir(parents=True, exist_ok=True)

def ap_series(path):
    text = path.read_text()
    pattern = re.compile(
        r"Performance of EPOCH (\d+).*?"
        r"Entire annotated area:.*?mAP: ([\d.]+).*?"
        r"Driving corridor area:.*?mAP: ([\d.]+)", re.S
    )
    return [(int(e), float(entire), float(corridor))
            for e, entire, corridor in pattern.findall(text)]

fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for label, folder, log_name in [
    ("RHGM", base, "train_20261002-220140.log"),
    ("Online Diffusion", diff, "train_20261011-172922.log"),
]:
    rows = ap_series(folder / log_name)
    for ax, column in zip(axes, (1, 2)):
        ax.plot([r[0] for r in rows], [r[column] for r in rows],
                marker="o", label=label)
for ax, title in zip(axes, ("Entire annotated area", "Driving corridor")):
    ax.set(xlabel="Epoch", ylabel="mAP", title=title)
    ax.grid(alpha=0.25)
    ax.legend()
fig.savefig(out / "ap_by_epoch.png", dpi=180)
plt.close(fig)

def predictions(path):
    with path.open("rb") as f:
        return {str(row["frame_id"]): row for row in pickle.load(f)}

rhgm = predictions(base / "eval/eval_with_train/epoch_25/val/result.pkl")
online = predictions(diff / "eval/eval_with_train/epoch_23/val/result.pkl")
frame = args.frame
if frame not in rhgm or frame not in online:
    parser.error(f"{frame} must be a frame in both validation prediction files")
data_root = Path("data/vod_radar_5frames/training")
image = np.asarray(Image.open(data_root / "image_2" / f"{frame}.jpg").convert("RGB"))
calib = Calibration(str(data_root / "calib" / f"{frame}.txt"))
with Path("data/vod_radar_5frames/kitti_infos_val.pkl").open("rb") as handle:
    info = next((item for item in pickle.load(handle)
                 if str(item["image"]["image_idx"]) == frame), None)
if info is None:
    parser.error(f"{frame} has no validation ground truth")
gt = info["annos"]
classes = {"Car", "Pedestrian", "Cyclist"}
gt_boxes = [(name, box) for name, box in zip(gt["name"], gt["gt_boxes_lidar"])
            if name in classes]
other_gt_boxes = [(name, box) for name, box in zip(gt["name"], gt["gt_boxes_lidar"])
                  if name not in classes]
radar = np.fromfile(data_root / "velodyne" / f"{frame}.bin",
                    dtype=np.float32).reshape(-1, 7)[:, :3]

def box_corners(box):
    x, y, z, dx, dy, dz, heading = np.asarray(box, dtype=float)[:7]
    half = np.array([dx, dy, dz]) / 2
    signs = np.array([[1, 1, -1], [1, -1, -1], [-1, -1, -1],
                      [-1, 1, -1], [1, 1, 1], [1, -1, 1],
                      [-1, -1, 1], [-1, 1, 1]], dtype=float)
    corners = signs * half
    c, s = np.cos(heading), np.sin(heading)
    corners[:, :2] = corners[:, :2] @ np.array([[c, s], [-s, c]])
    return corners + np.array([x, y, z])

edges = [(0, 1), (1, 2), (2, 3), (3, 0),
         (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]

def draw_image_box(ax, box, color, label=None):
    uv, depth = calib.lidar_to_img(box_corners(box))
    if np.any(depth <= 0.1) or not np.all(np.isfinite(uv)):
        return
    for a, b in edges:
        ax.plot(uv[[a, b], 0], uv[[a, b], 1], color=color, linewidth=1.5)
    if label:
        ax.text(np.median(uv[:, 0]), np.min(uv[:, 1]), label, color=color,
                fontsize=8, bbox={"facecolor": "black", "alpha": 0.45, "pad": 1})

def draw_bev_box(ax, box, color):
    xy = box_corners(box)[:4, :2]
    xy = np.vstack([xy, xy[0]])
    ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=1.6)

fig, axes = plt.subplots(2, 2, figsize=(18, 11), constrained_layout=True)
for col, (title, record, color) in enumerate([
    ("RHGM, epoch 25", rhgm[frame], "orange"),
    ("Online Diffusion, epoch 23", online[frame], "dodgerblue"),
]):
    image_ax, bev_ax = axes[:, col]
    image_ax.imshow(image)
    bev_ax.scatter(radar[:, 0], radar[:, 1], s=1, color="0.45", alpha=0.3)
    for name, box in other_gt_boxes:
        draw_image_box(image_ax, box, "0.65", f"GT {name}" if name == "truck" else None)
        draw_bev_box(bev_ax, box, "0.65")
    for _, box in gt_boxes:
        draw_image_box(image_ax, box, "lime")
        draw_bev_box(bev_ax, box, "lime")
    shown = 0
    for name, box, score in zip(record["name"], record["boxes_lidar"], record["score"]):
        if score < args.score_threshold:
            continue
        draw_image_box(image_ax, box, color, f"{name} {score:.2f}")
        draw_bev_box(bev_ax, box, color)
        shown += 1
    image_ax.set_title(f"{title}: {shown}/{len(record['score'])} predictions shown")
    image_ax.set_xlim(0, image.shape[1])
    image_ax.set_ylim(image.shape[0], 0)
    image_ax.axis("off")
    bev_ax.set_xlim(0, 51.2)
    bev_ax.set_ylim(-25.6, 25.6)
    bev_ax.set_aspect("equal")
    bev_ax.set(xlabel="Radar forward x (m)", ylabel="Radar lateral y (m)")
    bev_ax.grid(alpha=0.2)
fig.suptitle(f"Frame {frame} | green: target GT, gray: other GT, "
             f"orange: RHGM, blue: online Diffusion "
             f"| score >= {args.score_threshold:.2f} (display only)")
fig.savefig(out / f"{frame}_detections_3d.png", dpi=160)
plt.close(fig)
print(f"Saved figures to {out}")
