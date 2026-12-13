"""Single-GPU Lite D validation. Run from the repository root with PYTHONPATH=."""
import argparse
import csv
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou_bev
from pcdet.utils import common_utils
from pcdet.utils import vod_utils as ev
from audit_car_saved_predictions import match

RUN = Path('output/cfgs/hgsfusion/hgsfusion_vod_online_mask_semantic/'
           'lite_D_scratch_2gpu_bs2_acc2_20261211-173749')
MODES = ('N0', 'N1', 'N2', 'N3')


def greedy(iou, labels, mode, limit=500):
    """Inputs sorted by descending confidence. Labels are one-based."""
    removed = np.zeros(len(labels), dtype=bool)
    keep = []
    for i, label in enumerate(labels):
        if removed[i]:
            continue
        keep.append(i)
        if len(keep) == limit:
            break
        other = labels[i+1:]
        conflict = iou[i, i+1:] > .01
        if mode == 'N1':
            conflict &= other == label
        elif mode in ('N2', 'N3') and label in (2, 3):
            # Only the Pedestrian / Cyclist pair changes. Keep Car rules.
            pair = other == 5 - label
            conflict[pair] = (iou[i, i+1:][pair] > .30) if mode == 'N3' else False
        removed[i+1:] |= conflict
    return keep


def variants(batch, baseline):
    logits = batch['batch_cls_preds'][0]
    probs = logits if batch['cls_preds_normalized'] else logits.sigmoid()
    scores, labels = probs.max(-1)
    ids = torch.where(scores >= .1)[0]
    if not len(ids):
        assert not len(baseline['pred_scores'])
        return dict.fromkeys(MODES, baseline)
    # Match both topk in class_agnostic_nms and the second sort in nms_gpu.
    ids = ids[scores[ids].topk(min(4096, len(ids))).indices]
    ids = ids[scores[ids].sort(descending=True).indices]
    boxes = batch['batch_box_preds'][0, ids]
    scores, labels = scores[ids], labels[ids] + 1
    iou = boxes_iou_bev(boxes[:, :7].contiguous(), boxes[:, :7].contiguous()).cpu().numpy()
    classes = labels.cpu().numpy()
    result = {}
    for mode in MODES:
        keep = greedy(iou, classes, mode)
        pred = dict(pred_boxes=boxes[keep], pred_scores=scores[keep], pred_labels=labels[keep])
        if mode == 'N0':
            for key in pred:
                torch.testing.assert_close(pred[key], baseline[key], rtol=0, atol=0)
        result[mode] = pred
    return result


def evaluate(ds, predictions, folder):
    gt = [item['annos'] for item in ds.kitti_infos]
    limits = np.tile([.5, .25, .25], (1, 3, 1))
    rows = []
    for mode, det in predictions.items():
        overlaps = ev.calculate_iou_partly(det, gt, 2, num_parts=len(gt))[0]
        for area, method in [('EAA', 0), ('ROI', 3)]:
            # One part per frame avoids unnecessary cross-frame IoU calculations.
            result = ev.eval_class(gt, det, [0, 1, 2], [0], 2, limits,
                                   num_parts=len(gt), custom_method=method)
            precision = result['precision'][:, 0, 0]
            row = dict(mode=mode, area=area, mAP11=ev.get_m_ap(precision).mean(),
                       mAP40=ev.get_m_ap_r40(precision).mean())
            for c, (name, p) in enumerate(zip(cfg.CLASS_NAMES, precision)):
                tp = fp = total = 0
                for g, d, ov in zip(gt, det, overlaps):
                    n, ig, ip, _ = ev.clean_data(g, d, c, 0, roi_clean=method == 3)
                    hits, _, false = match(ov, np.asarray(ig), np.asarray(ip), d['score'],
                                           .1, limits[0, 2, c])
                    total += n
                    tp += len(hits)
                    fp += len(false)
                row[name + '_GT'] = total
                row[name + '_hits'] = tp
                row[name + '_FP'] = fp
                row[name + '_AP11'] = ev.get_m_ap(p)
                row[name + '_AP40'] = ev.get_m_ap_r40(p)
                row[name + '_bins'] = np.count_nonzero(p)
            rows.append(row)
            print(mode, area, row, flush=True)
    with (folder / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    parser.add_argument('--smoke', action='store_true', help='Check 3 frames only, no AP')
    args = parser.parse_args()
    common_utils.set_random_seed(666)
    cfg_from_yaml_file(str(RUN / 'hgsfusion_vod_online_mask_semantic.yaml'), cfg)
    cfg.LOCAL_RANK = 0
    fusion = cfg.MODEL.FusionVFE
    # Apply the Lite D train log overrides missing from the saved YAML.
    fusion.OnlineDiffusion.ANCHOR_SELECTION.ENABLED = False
    fusion.RadarBackbone.READER.ONLINE_MASK_SEMANTIC.update(
        ENABLED=True, MIN_SCORE=.5, USE_SOFT_SCORE=False, DUAL_AMAX=True, SWEEP_MODE='all')
    fusion.ImageVFE.FFN.DDN.ARGS.pretrained_path = './checkpoints/deeplabv3_resnet101_coco-586e9e4e.pth'
    post = cfg.MODEL.POST_PROCESSING
    nms = post.NMS_CONFIG
    assert (post.SCORE_THRESH, nms.NMS_THRESH, nms.NMS_PRE_MAXSIZE, nms.NMS_POST_MAXSIZE,
            nms.MULTI_CLASSES_NMS, fusion.OnlineDiffusion.STEPS_EVAL) == (.1, .01, 4096, 500, False, 8)
    assert cfg.CLASS_NAMES == ['Car', 'Pedestrian', 'Cyclist']
    ds = build_dataloader(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                          batch_size=1, dist=False, workers=0, training=False,
                          logger=logging.getLogger('nms'))[0]
    path = RUN / 'ckpt' / f'checkpoint_epoch_{args.epoch}.pth'
    ckpt = torch.load(path, map_location='cpu')
    assert ckpt['epoch'] == args.epoch
    model = build_network(model_cfg=cfg.MODEL, num_class=3, dataset=ds)
    model.load_state_dict(ckpt['model_state'], strict=True)
    del ckpt
    model.cuda().eval()
    saved = RUN / 'eval/eval_with_train' / f'epoch_{args.epoch}' / 'val/result.pkl'
    with saved.open('rb') as stream:
        reference = pickle.load(stream)
    assert len(reference) == len(ds) == 1296
    args.out.mkdir(parents=True, exist_ok=False)
    frames = ['00168', '04824', '05076']
    indices = ([i for i, d in enumerate(reference) if d['frame_id'] in frames]
               if args.smoke else range(len(ds)))
    if args.smoke:
        assert len(indices) == 3
    predictions = {key: [] for key in MODES}
    mismatch = []
    for i in tqdm(indices):
        batch = ds.collate_batch([ds[i]])
        load_data_to_gpu(batch)
        baseline = model(batch)[0][0]
        for mode, pred in variants(batch, baseline).items():
            ann = ds.generate_prediction_dicts(batch, [pred], cfg.CLASS_NAMES)[0]
            assert ann['frame_id'] == reference[i]['frame_id']
            predictions[mode].append(ann)
        a, b = predictions['N0'][-1], reference[i]
        if not (np.array_equal(a['name'], b['name']) and
                np.allclose(a['score'], b['score'], atol=1e-4) and
                np.allclose(a['boxes_lidar'], b['boxes_lidar'], atol=1e-3)):
            mismatch.append(str(a['frame_id']))
        del batch, baseline
    for mode, det in predictions.items():
        with (args.out / f'{mode}.pkl').open('wb') as stream:
            pickle.dump(det, stream)
    report = dict(checkpoint=str(path), frames=len(indices), historical_mismatches=mismatch,
                  boxes={m: sum(len(d['score']) for d in det) for m, det in predictions.items()})
    (args.out / 'check.json').write_text(json.dumps(report, indent=2))
    print('N0 matches native NMS. Historical mismatches:', len(mismatch), report['boxes'], flush=True)
    if not args.smoke:
        evaluate(ds, predictions, args.out)


if __name__ == '__main__':
    main()
