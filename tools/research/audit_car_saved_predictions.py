"""CPU diagnosis of saved VoD predictions against a fixed reference.

Does not run a model or change predictions. Matching/counts use the repository's
VoD ignore rules. Component replacement is a fixed-pair oracle, never new AP.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pcdet.utils import vod_utils as ev


def match(overlap, ignored_gt, ignored_pred, scores, cutoff, threshold):
    assigned = np.zeros(len(ignored_pred), dtype=bool)
    matches, misses = {}, []
    for g in range(len(ignored_gt)):
        if ignored_gt[g] == -1:
            continue
        eligible = (~assigned & (ignored_pred >= 0) & (scores >= cutoff)
                    & (overlap[:, g] > threshold))
        regular = np.flatnonzero(eligible & (ignored_pred == 0))
        ignored = np.flatnonzero(eligible & (ignored_pred == 1))
        p = (int(regular[np.argmax(overlap[regular, g])]) if len(regular)
             else int(ignored[0]) if len(ignored) else -1)
        if p < 0:
            if ignored_gt[g] == 0:
                misses.append(g)
        else:
            assigned[p] = True
            if ignored_gt[g] == 0 and ignored_pred[p] == 0:
                matches[g] = p
    false_positives = np.flatnonzero(~assigned & (ignored_pred == 0) & (scores >= cutoff))
    return matches, misses, false_positives


def box_array(ann):
    # VoD camera format: bottom center, length/height/width, camera yaw.
    return np.concatenate((ann['location'], ann['dimensions'], ann['rotation_y'][:, None]), 1)


def errors(gt, pred, g, p, overlap):
    gd, pd = gt['dimensions'][g], pred['dimensions'][p]
    gc, pc = gt['location'][g].copy(), pred['location'][p].copy()
    gc[1] -= gd[1] / 2
    pc[1] -= pd[1] / 2
    delta = pc - gc
    yaw = abs(float(np.arctan2(np.sin(pred['rotation_y'][p] - gt['rotation_y'][g]),
                              np.cos(pred['rotation_y'][p] - gt['rotation_y'][g]))))
    return dict(iou=float(overlap[p, g]), score=float(pred['score'][p]),
                x=float(delta[0]), y=float(delta[1]), z=float(delta[2]),
                center=float(np.linalg.norm(delta)), length=float(pd[0] - gd[0]),
                height=float(pd[1] - gd[1]), width=float(pd[2] - gd[2]),
                volume_relative=float(np.prod(pd) / np.prod(gd) - 1),
                yaw_deg=yaw * 180 / np.pi,
                yaw_axis_deg=min(yaw, np.pi - yaw) * 180 / np.pi,
                heading_over_90_deg=float(yaw > np.pi / 2))


def summarize(rows):
    result = {'n': len(rows)}
    if rows:
        for key in rows[0]:
            values = np.array([r[key] for r in rows], dtype=float)
            result[key] = dict(mean=float(values.mean()), mae=float(abs(values).mean()),
                               median_abs=float(np.median(abs(values))),
                               p90_abs=float(np.quantile(abs(values), .9)))
    return result


def regions(gt, g):
    x, _, z = gt['location'][g]
    return ['all', 'corridor' if -4 <= x <= 4 and z <= 25 else 'outside',
            'z0_15' if z < 15 else 'z15_30' if z < 30 else 'z30_plus']


def replace_component(pred, gt, mode):
    pred = pred.copy()
    pc, gc = pred[:3].copy(), gt[:3].copy()
    pc[1] -= pred[4] / 2
    gc[1] -= gt[4] / 2
    if mode == 'center':
        pc = gc
    if mode in ('x', 'y', 'z'):
        axis = ('x', 'y', 'z').index(mode)
        pc[axis] = gc[axis]
    if mode == 'dimensions':
        pred[3:6] = gt[3:6]
    if mode in ('length', 'height', 'width'):
        axis = ('length', 'height', 'width').index(mode) + 3
        pred[axis] = gt[axis]
    if mode == 'yaw':
        pred[6] = gt[6]
    pred[:3] = pc
    pred[1] += pred[4] / 2
    return pred


def analyze(gt, pred):
    overlaps, *_ = ev.calculate_iou_partly(pred, gt, 2, num_parts=len(gt))
    counts, strata = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    associations, strict_ids = {}, {}
    for i, (gta, pta, overlap) in enumerate(zip(gt, pred, overlaps)):
        for area, method in [('EAA', 0), ('ROI', 3)]:
            gd, pd, igs, ips, dc, _, valid_gt = ev._prepare_data([gta], [pta], 0, 0, method)
            ig, ip = igs[0], ips[0]
            for cutoff in (.1, .3, .5):
                good, fn, fp = match(overlap, ig, ip, pta['score'], cutoff, .5)
                actual = ev.compute_statistics_jit(overlap, gd[0], pd[0], ig, ip, dc[0],
                    2, min_overlap=.5, thresh=cutoff, compute_fp=True)
                assert (len(good), len(fp), len(fn)) == tuple(actual[:3]), (i, area, cutoff)
                result = counts[f'{area}_score{cutoff}']
                for k, v in dict(gt=valid_gt, tp=len(good), fn=len(fn), fp=len(fp)).items():
                    result[k] += v
                result['gt_absorbed_by_ignored_prediction'] += valid_gt - len(good) - len(fn)
            if area != 'EAA':
                continue
            strict, fn, _ = match(overlap, ig, ip, pta['score'], .1, .5)
            for g, p in strict.items():
                strict_ids[(i, g)] = errors(gta, pta, g, p, overlap)
            valid_pred = np.flatnonzero((ip == 0) & (pta['score'] >= .1))
            for g in np.flatnonzero(ig == 0):
                best = float(overlap[valid_pred, g].max()) if len(valid_pred) else 0.
                for region in regions(gta, g):
                    c = strata[region]
                    c['gt'] += 1
                    c['tp'] += g in strict
                    c['fn'] += g in fn
                    c['fn_candidate_iou_01_05'] += g in fn and .1 < best <= .5
                    c['fn_no_candidate_iou_gt01'] += g in fn and best <= .1
            # Sensitivity: preserve independent one-to-one matches at both cutoffs.
            for threshold in (.1, .25):
                loose, _, _ = match(overlap, ig, ip, pta['score'], .1, threshold)
                for g, p in loose.items():
                    associations[(i, g, threshold)] = (p, errors(gta, pta, g, p, overlap))
        if i % 300 == 0:
            print('matched', i, flush=True)
    return dict(counts=counts, regions=strata), associations, strict_ids


def plot_report(report, output):
    """Standalone figure; optional dependency, no model imports or inference."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'reference': '#52677f', 'current': '#d46b43'}
    labels = {'reference': 'Official HGSFusion', 'current': 'Spatial evidence e21'}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for ax, area in zip(axes[0, :2], ('EAA', 'ROI')):
        for run in colors:
            curve = report['runs'][run]['ap'][area]
            ax.step(np.arange(41) / 40, curve['precision'][0], where='post', color=colors[run],
                    label=f"{labels[run]} (AP11 {curve['AP11'][0]:.2f})")
        ax.set(title=f'Car: {area}', xlabel='Recall sampling grid (41 slots)', ylabel='Precision',
               xlim=(0, 1), ylim=(0, 1.03))
        ax.legend(fontsize=8)
    metrics = ['x', 'y', 'z', 'length', 'width', 'height']
    x = np.arange(len(metrics))
    for run, offset in [('reference', -.18), ('current', .18)]:
        paired = report['paired']['0.1'][run]
        axes[0, 2].bar(x + offset, [paired['all'][k]['mae'] for k in metrics], .36,
                       color=colors[run], label=labels[run])
        regions_ = ['all', 'corridor', 'z30_plus']
        axes[1, 0].bar(np.arange(3) + offset,
            [paired[r]['yaw_axis_deg']['mae'] for r in regions_], .36, color=colors[run])
        strata = report['runs'][run]['regions']
        bins = ['z0_15', 'z15_30', 'z30_plus']
        axes[1, 1].bar(np.arange(3) + offset,
            [100 * strata[r]['tp'] / strata[r]['gt'] for r in bins], .36, color=colors[run])
    pair_count = report['paired']['0.1']['current']['all']['n']
    axes[0, 2].set(title=f'Same {pair_count:,} GT: box errors', ylabel='MAE (m)', xticks=x,
                   xticklabels=['X', 'Y', 'Z', 'Length', 'Width', 'Height'])
    axes[1, 0].set(title='Same GT: axial yaw errors (mod pi)', ylabel='MAE (degrees)',
                   xticks=np.arange(3), xticklabels=['EAA', 'Corridor GT', 'Z >=30m'])
    axes[1, 1].set(title='EAA Car recall, score >=0.1', ylabel='Recall (%)',
                   xticks=np.arange(3), xticklabels=['Z <15m', '15-30m', 'Z >=30m'])
    oracle = report['lost_oracle']['all']
    modes = ['center', 'x', 'y', 'z', 'yaw', 'dimensions']
    values = [oracle['recovered'][m] for m in modes]
    axes[1, 2].bar(np.arange(len(modes)), values, color='#6b9c8e')
    axes[1, 2].set(title=f'Fixed-pair GT replacement: {oracle["n"]} lost cars',
        ylabel='Boxes crossing IoU >0.5 (nonadditive)', xticks=np.arange(len(modes)),
        xticklabels=['XYZ', 'X', 'Y', 'Z', 'Yaw', 'LWH'])
    for i, v in enumerate(values):
        axes[1, 2].text(i, v + 2, str(v), ha='center', fontsize=9)
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        fig.savefig(output.with_suffix(suffix), dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--infos', type=Path, default=ROOT / 'data/vod_radar_5frames/kitti_infos_val.pkl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot_output', type=Path, help='Optional PNG/PDF output stem')
    args = parser.parse_args()
    with args.infos.open('rb') as f:
        infos = pickle.load(f)
    gt = [i['annos'] for i in infos]
    ids = [str(i['point_cloud']['lidar_idx']) for i in infos]
    report = dict(frames=len(gt), files={}, runs={}, paired={}, lost_oracle={})
    report['definitions'] = dict(center='camera geometric center, bottom Y - height/2; X lateral Y vertical Z forward',
        pair='same valid GT, score>=0.1, independent VoD one-to-one matches in each model',
        oracle='fixed current relaxed pair on reference TP -> current FN, one GT component replacement; not AP; nonadditive',
        limitation='saved post-NMS predictions cannot resolve pre-NMS scores or causal model components')
    predictions, pairs, strict = {}, {}, {}
    for run, path in [('reference', args.reference), ('current', args.current)]:
        report['files'][run] = dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with path.open('rb') as f:
            pred = pickle.load(f)
        assert [str(p['frame_id']) for p in pred] == ids, 'Frame IDs must agree exactly'
        predictions[run] = pred
        report['runs'][run], pairs[run], strict[run] = analyze(gt, pred)
        print(run, 'AP evaluation', flush=True)
        report['runs'][run]['ap'] = {}
        overlaps = np.array([[[.7, .5, .5], [.5, .25, .25], [.5, .25, .25]]])
        for area, method in [('EAA', 0), ('ROI', 3)]:
            curve = ev.eval_class(gt, pred, [0, 1, 2], [0], 2, overlaps,
                                  num_parts=len(gt), custom_method=method)
            precision = curve['precision'][:, 0, 0]
            report['runs'][run]['ap'][area] = dict(AP11=ev.get_m_ap(precision).tolist(),
                AP40=ev.get_m_ap_r40(precision).tolist(), precision=precision.tolist(),
                recall=curve['recall'][:, 0, 0].tolist())
            bev = ev.eval_class(gt, pred, [0], [0], 1, overlaps[:, :, :1],
                                num_parts=len(gt), custom_method=method)
            report['runs'][run]['ap'][area]['car_BEV_AP11'] = float(ev.get_m_ap(bev['precision'])[0, 0, 0])
    for threshold in (.1, .25):
        common = sorted(set(pairs['current']) & set(pairs['reference']))
        common = [k for k in common if k[2] == threshold]
        group = {}
        for run in pairs:
            buckets = defaultdict(list)
            for key in common:
                for region in regions(gt[key[0]], key[1]):
                    buckets[region].append(pairs[run][key][1])
            group[run] = {k: summarize(v) for k, v in buckets.items()}
        report['paired'][str(threshold)] = group
    lost = set(strict['reference']) - set(strict['current'])
    report['transitions'] = dict(reference_tp_lost=len(lost),
        current_new_tp=len(set(strict['current']) - set(strict['reference'])))
    modes = ('center', 'x', 'y', 'z', 'dimensions', 'length', 'height', 'width', 'yaw')
    oracle_rows = []
    for i, g in sorted(lost):
        key = (i, g, .1)
        if key not in pairs['current']:
            continue
        p, current_error = pairs['current'][key]
        reference_error = strict['reference'][(i, g)]
        pb, gb = box_array(predictions['current'][i])[p], box_array(gt[i])[g]
        row = dict(frame=ids[i], gt_index=int(g), regions=regions(gt[i], g),
                   current=current_error, reference=reference_error)
        row['replacement_iou'] = {mode: float(ev.d3_box_overlap(
            replace_component(pb, gb, mode)[None].astype(np.float32), gb[None].astype(np.float32))[0, 0])
            for mode in modes}
        oracle_rows.append(row)
    for region in ('all', 'corridor', 'outside', 'z0_15', 'z15_30', 'z30_plus'):
        selected = [r for r in oracle_rows if region in r['regions']]
        report['lost_oracle'][region] = dict(n=len(selected),
            recovered={mode: sum(r['replacement_iou'][mode] > .5 for r in selected) for mode in modes},
            errors={run: summarize([r[run] for r in selected]) for run in predictions})
    report['lost_cases'] = oracle_rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=lambda x: x.item()) + '\n')
    if args.plot_output:
        plot_report(report, args.plot_output)
    print('saved', args.output, flush=True)


if __name__ == '__main__':
    main()
