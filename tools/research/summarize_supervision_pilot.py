"""Compare completed pilot arms on matched candidates and fixed validation IDs."""
import argparse
import json
from pathlib import Path

import numpy as np

from supervision_pilot import ARMS, dump, error_metrics


def compare_rows(left, right):
    if left.shape != right.shape:
        raise AssertionError('Candidate counts differ; inspect generation before comparing errors')
    # Frame/index, UV, source class/range/scan and physical bounds are fixed.
    for columns in [[0, 1], [2, 3], [8, 9, 10], [15, 16]]:
        np.testing.assert_allclose(left[:, columns], right[:, columns], rtol=0, atol=2e-5)
    output = {}
    for col, radius in [(4, 2), (5, 6)]:
        common = np.isfinite(left[:, col]) & np.isfinite(right[:, col])
        groups = dict(all=np.ones(len(left), bool), Car=left[:, 8] == 1,
                      Pedestrian=left[:, 8] == 2, Cyclist=left[:, 8] == 3)
        comparison = {}
        for group, mask in groups.items():
            a, b = left[common & mask, col], right[common & mask, col]
            comparison[group] = dict(baseline=error_metrics(a), variant=error_metrics(b),
                paired_error_delta_m=float((b - a).mean()) if len(a) else None)
        output[f'reference_{radius}px'] = comparison
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=['generator', 'joint'], required=True)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    if 'S0' not in args.arms:
        parser.error('Include S0 for a baseline comparison')
    paths = {arm:args.root / f'{args.stage}_{arm}' for arm in args.arms}
    metadata = {arm:json.loads((path / 'metadata.json').read_text()) for arm,path in paths.items()}
    for arm,path in paths.items():
        if not (path / 'complete.json').is_file():
            raise ValueError(f'Pilot has not completed: {path}')
    baseline = metadata['S0']
    fields = ['stage', 'manifest_sha256', 'initial_checkpoint_sha256', 'seed', 'world_size',
              'effective_batch', 'accumulate', 'steps', 'lr', 'betas', 'weight_decay', 'amp',
              'amp_initial_scale', 'source_hashes']
    for arm, row in metadata.items():
        for key in fields:
            if row[key] != baseline[key]:
                raise AssertionError(f'{arm} differs from S0 in {key}')
        for rank in range(baseline['world_size']):
            left = [json.loads(x) for x in (paths['S0'] / f'train_rank{rank}.jsonl').read_text().splitlines()]
            right = [json.loads(x) for x in (paths[arm] / f'train_rank{rank}.jsonl').read_text().splitlines()]
            if [(x['update'],x['frames']) for x in left] != [(x['update'],x['frames']) for x in right]:
                raise AssertionError(f'{arm}: successful-update sample sequence differs from S0')
    checkpoints = {p.name for p in (paths['S0'] / 'eval').iterdir() if p.is_dir()}
    for path in paths.values():
        checkpoints &= {p.name for p in (path / 'eval').iterdir() if p.is_dir()}
    if not checkpoints:
        raise ValueError('No common evaluated checkpoints')
    results, markdown = {}, ['| Step | Arm | 2px MAE (m) | Delta vs S0 (m) | >1m | EAA mAP | Corridor mAP |',
                            '|---|---|---:|---:|---:|---:|---:|']
    for checkpoint in sorted(checkpoints):
        with np.load(paths['S0'] / 'eval' / checkpoint / 'normal_geometry.npz') as data:
            baseline_rows = data['rows']
        results[checkpoint] = {}
        for arm,path in paths.items():
            location = path / 'eval' / checkpoint
            with np.load(location / 'normal_geometry.npz') as data:
                rows = data['rows']
            summary = json.loads((location / 'normal_summary.json').read_text())
            comparison = compare_rows(baseline_rows, rows)
            if checkpoint == 'step_0000':
                np.testing.assert_allclose(rows, baseline_rows, rtol=0, atol=2e-5, equal_nan=True)
            result = dict(summary=summary, common_candidates_vs_S0=comparison)
            ablation = location / 'image_condition_off_summary.json'
            if ablation.is_file():
                result['image_condition_off'] = json.loads(ablation.read_text())
            if 'ap' in summary:
                base_ap = json.loads((paths['S0'] / 'eval' / checkpoint / 'normal_summary.json').read_text())['ap']
                result['ap_delta_vs_S0'] = {key:value - base_ap[key] for key,value in summary['ap'].items()}
            results[checkpoint][arm] = result
            metrics = comparison['reference_2px']['all']
            mae, delta = metrics['variant']['mae_m'], metrics['paired_error_delta_m']
            bad = metrics['variant']['over_1m_fraction']
            show = lambda value: 'NA' if value is None else f'{value:.4f}'
            ap = summary.get('ap', {})
            markdown.append(f"| {checkpoint} | {arm} | {show(mae)} | {show(delta)} | "
                f"{show(100*bad if bad is not None else None)}% | {show(ap.get('eaa_map'))} | "
                f"{show(ap.get('corridor_map'))} |")
    output = dict(stage=args.stage, arms=args.arms, protocol_checks='passed', checkpoints=results)
    dump(args.root / f'{args.stage}_comparison.json', output)
    (args.root / f'{args.stage}_comparison.md').write_text('\n'.join(markdown) + '\n')
    print('\n'.join(markdown))


if __name__ == '__main__':
    main()
