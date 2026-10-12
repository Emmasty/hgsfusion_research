"""Save one-frame foreground masks from Mask2Former or a manual GrabCut ROI."""

import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

from common import LIDAR_ROOT


CLASS_NAMES = ("person", "rider", "car", "truck", "bus", "train",
               "motorcycle", "bicycle")
REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "segmentation_model/mask2former_r50/maskformer2_R50_bs16_90k.yaml"
DEFAULT_WEIGHTS = REPO / "segmentation_model/mask2former_r50/model_final_01a8ed.pkl"


def class_overrides(parser, specs, label, upper):
    result = {}
    for spec in specs:
        name, separator, value = spec.partition("=")
        if not separator or name not in CLASS_NAMES:
            parser.error(f"invalid {label} {spec!r}; expected CLASS=VALUE, CLASS in {CLASS_NAMES}")
        try:
            number = float(value)
        except ValueError:
            parser.error(f"invalid {label} value {value!r}")
        if not np.isfinite(number) or not 0 < number <= upper:
            parser.error(f"{label} value must be in (0, {upper}]")
        if name in result:
            parser.error(f"duplicate {label} for {name}")
        result[name] = number
    return result


def check_checkpoint(path, cfg):
    """Reject a checkpoint whose key head/backbone shapes disagree with config."""
    with path.open("rb") as handle:
        checkpoint = pickle.load(handle, encoding="latin1")
    model = checkpoint.get("model", checkpoint)
    hidden = cfg.MODEL.MASK_FORMER.HIDDEN_DIM
    expected = {
        "sem_seg_head.predictor.class_embed.weight":
            (cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES + 1, hidden),
        "sem_seg_head.predictor.query_embed.weight":
            (cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES, hidden),
    }
    if cfg.MODEL.BACKBONE.NAME == "build_resnet_backbone":
        expected["backbone.stem.conv1.weight"] = (cfg.MODEL.RESNETS.STEM_OUT_CHANNELS, 3, 7, 7)
    elif cfg.MODEL.BACKBONE.NAME == "D2SwinTransformer":
        patch = cfg.MODEL.SWIN.PATCH_SIZE
        expected["backbone.patch_embed.proj.weight"] = (cfg.MODEL.SWIN.EMBED_DIM, 3, patch, patch)
    else:
        raise ValueError(f"unsupported Mask2Former backbone {cfg.MODEL.BACKBONE.NAME}")
    for key, shape in expected.items():
        actual = getattr(model.get(key), "shape", None)
        if actual is None or tuple(actual) != shape:
            raise ValueError(f"{path}: {key} has shape {actual}, expected {shape}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--backend", choices=("mask2former", "grabcut"),
                        default="mask2former")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="Mask2Former Cityscapes instance config YAML")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--bbox", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Manual foreground ROI for weight-free GrabCut smoke test")
    parser.add_argument("--inference-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Crop Mask2Former inference, then save masks at full image size")
    parser.add_argument("--class-id", type=int, choices=range(8),
                        help="Class of the manual ROI (0-7)")
    parser.add_argument("--grabcut-iterations", type=int, default=5)
    parser.add_argument("--image-root", type=Path, default=LIDAR_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--class-threshold", action="append", default=[],
                        metavar="CLASS=SCORE",
                        help="Override the instance score threshold for one class")
    parser.add_argument("--class-max-area-ratio", action="append", default=[],
                        metavar="CLASS=FRACTION",
                        help="Discard masks of this class covering more than the image fraction")
    parser.add_argument("--min-size", type=int, default=1024)
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    class_thresholds = class_overrides(parser, args.class_threshold, "class threshold", 1)
    class_area_limits = class_overrides(parser, args.class_max_area_ratio,
                                        "class max area ratio", 1)
    if args.backend == "mask2former":
        for path in (args.config, args.weights):
            if not path.is_file():
                parser.error(f"missing {path}")
    image_path = args.image_root / "training/image_2" / f"{args.frame}.jpg"
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"cannot read {image_path}")
    inference_image = image
    if args.inference_roi is not None:
        if args.backend != "mask2former":
            parser.error("--inference-roi requires the mask2former backend")
        roi_x, roi_y, roi_w, roi_h = args.inference_roi
        if (roi_x < 0 or roi_y < 0 or roi_w < 2 or roi_h < 2 or
                roi_x + roi_w > image.shape[1] or roi_y + roi_h > image.shape[0]):
            parser.error("--inference-roi must lie inside the image")
        inference_image = image[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]
    if args.backend == "grabcut":
        if args.bbox is None or args.class_id is None:
            parser.error("grabcut requires --bbox X Y W H and --class-id")
        x, y, width, height = args.bbox
        if (x < 0 or y < 0 or width < 2 or height < 2
                or x + width > image.shape[1] or y + height > image.shape[0]):
            parser.error("--bbox must lie inside the image")
        state = np.zeros(image.shape[:2], np.uint8)
        background = np.zeros((1, 65), np.float64)
        foreground = np.zeros((1, 65), np.float64)
        cv2.grabCut(image, state, tuple(args.bbox), background, foreground,
                    args.grabcut_iterations, cv2.GC_INIT_WITH_RECT)
        masks = np.isin(state, (cv2.GC_FGD, cv2.GC_PR_FGD))[None]
        classes = np.array([args.class_id], dtype=np.int64)
        scores = np.array([1.0], dtype=np.float32)
    else:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        try:
            import torch
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
            from detectron2.projects.deeplab import add_deeplab_config
            from mask2former import add_maskformer2_config
        except ImportError as exc:
            parser.error(f"Mask2Former environment is unavailable: {exc}")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable; use --device cpu or a CUDA-enabled environment")
        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_maskformer2_config(cfg)
        cfg.merge_from_file(str(args.config))
        try:
            check_checkpoint(args.weights, cfg)
        except (ValueError, KeyError, pickle.UnpicklingError) as exc:
            parser.error(str(exc))
        cfg.MODEL.WEIGHTS = str(args.weights.resolve())
        cfg.MODEL.DEVICE = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        cfg.INPUT.MIN_SIZE_TEST = args.min_size
        cfg.INPUT.MAX_SIZE_TEST = args.max_size
        if cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES != len(CLASS_NAMES):
            parser.error(f"expected Cityscapes 8 classes, got {cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES}")
        if not cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
            parser.error("config must enable instance segmentation output")
        cfg.freeze()
        result = DefaultPredictor(cfg)(inference_image)["instances"].to("cpu")
        masks = result.pred_masks.numpy().astype(bool)
        classes = result.pred_classes.numpy().astype(np.int64)
        scores = result.scores.numpy().astype(np.float32)
        valid_class = (classes >= 0) & (classes < len(CLASS_NAMES))
        thresholds = np.full(len(CLASS_NAMES), args.threshold, dtype=np.float32)
        max_areas = np.ones(len(CLASS_NAMES), dtype=np.float32)
        for name, value in class_thresholds.items():
            thresholds[CLASS_NAMES.index(name)] = value
        for name, value in class_area_limits.items():
            max_areas[CLASS_NAMES.index(name)] = value
        safe_class = np.clip(classes, 0, len(CLASS_NAMES) - 1)
        area_ratio = masks.sum(axis=(1, 2)) / (image.shape[0] * image.shape[1])
        keep = (valid_class & (scores >= thresholds[safe_class])
                & (area_ratio <= max_areas[safe_class]))
        for category, score, area in zip(classes[~keep], scores[~keep], area_ratio[~keep]):
            if 0 <= category < len(CLASS_NAMES) and score >= thresholds[category]:
                print(f"  filtered {CLASS_NAMES[category]} score={score:.3f} "
                      f"area_ratio={area:.3f} > {max_areas[category]:.3f}")
        masks, classes, scores = masks[keep], classes[keep], scores[keep]
        if args.inference_roi is not None:
            full_masks = np.zeros((len(masks), *image.shape[:2]), dtype=bool)
            full_masks[:, roi_y:roi_y + roi_h, roi_x:roi_x + roi_w] = masks
            masks = full_masks
    output = args.output or Path("diffusion_test/masks") / f"{args.frame}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, masks=masks, classes=classes, scores=scores)
    print(f"saved {len(masks)} instance masks to {output.resolve()}")
    for category, score in zip(classes, scores):
        print(f"  {CLASS_NAMES[category]} score={score:.3f}")
    if args.preview:
        palette = np.array([[225, 55, 50], [255, 180, 60], [45, 115, 225],
                            [150, 75, 220], [70, 180, 80], [120, 120, 120],
                            [50, 200, 200], [230, 90, 160]], dtype=np.uint8)
        preview = image.copy()
        for mask, category in zip(masks, classes):
            color = palette[category].astype(np.float32)
            preview[mask] = (0.55 * preview[mask] + 0.45 * color).astype(np.uint8)
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.preview), preview)
        print(f"saved overlay {args.preview.resolve()}")


if __name__ == "__main__":
    main()
