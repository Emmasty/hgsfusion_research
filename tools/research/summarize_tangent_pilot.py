"""Summarize the paired, fixed-query tangent geometry pilot (not AP)."""
import argparse
import json
import os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('output/test/1021/tangent_surface_pilot'))
    args=p.parse_args()
    result=json.loads((args.root/'results.json').read_text())
    data=np.load(args.root/'predictions.npz')
    baseline=data['ray_seed0_metrics']
    for name in result['arms']:
        a=data[name+'_metrics']
        assert len(a)==len(baseline)
        np.testing.assert_array_equal(a[:,[0,1,6]],baseline[:,[0,1,6]])
        assert np.isfinite(data[name]).all()
    groups={'ray':['ray_seed0'],'normal_only':['normal_only_seed0'],
            'deterministic':['deterministic_seed0'],
            'diffusion':[f'diffusion_seed{i}' for i in range(3)],
            'surface_diffusion':[f'surface_diffusion_seed{i}' for i in range(3)]}
    fields={'plane_m':lambda r:r['plane_distance_m']['mean'],
            'nearest_support_m':lambda r:r['nearest_support_distance_m']['mean'],
            'support_coverage_m':lambda r:r['support_to_generated_nn_m']['mean'],
            'outside_hull':lambda r:r['outside_support_hull_fraction'],
            'source_fg_outside_box':lambda r:r['source_foreground_outside_box_fraction']}
    summary={}
    for group,names in groups.items():
        summary[group]={k:dict(mean=float(np.mean([f(result['arms'][n]) for n in names])),
                             sampling_std=float(np.std([f(result['arms'][n]) for n in names]))) for k,f in fields.items()}
        for cls in range(4):
            values=[result['arms'][n]['by_source_class'][str(cls)]['plane_distance_m']['mean'] for n in names]
            summary[group][f'class{cls}_plane_m']=None if values[0] is None else float(np.mean(values))
    rng=np.random.default_rng(1021)
    draws=rng.integers(0,result['val_frames'],size=(2000,result['val_frames']))
    paired={}
    for key in ['normal_only_seed0','deterministic_seed0','diffusion_seed0','surface_diffusion_seed0']:
        a=data[key+'_metrics'];use=baseline[:,1]>0
        delta=a[use,2]-baseline[use,2];frames=baseline[use,0].astype(int)
        sums=np.bincount(frames,weights=delta,minlength=result['val_frames'])
        counts=np.bincount(frames,minlength=result['val_frames'])
        sample=sums[draws].sum(1)/counts[draws].sum(1).clip(1)
        paired[key]=dict(plane_distance_delta_m=float(delta.mean()),
            frame_bootstrap_95_ci_m=np.quantile(sample,[.025,.975]).tolist())
    checks=dict(fixed_query_identity='passed',fixed_reference_mask='passed',finite_generated_xyz='passed',
                independent_sampling_seeds=3,training_seeds=1,ap_evaluated=False)
    output=dict(summary=summary,paired_vs_ray=paired,checks=checks,
        normal_angle_degrees=result['normal_angle_degrees'])
    (args.root/'comparison.json').write_text(json.dumps(output,indent=2)+'\n')
    lines=['| Arm | Point-to-plane (m) | Foreground point-to-plane (m) | Support→generated NN (m) | Outside support hull | Source-object box outside |',
           '|---|---:|---:|---:|---:|---:|']
    for group,names in groups.items():
        a=data[names[0]+'_metrics'];use=(a[:,1]>0)&(a[:,6]>0)
        fg=[data[n+'_metrics'][use,2].mean() for n in names] if use.any() else []
        row=summary[group]
        fg_text=f'{np.mean(fg):.4f}' if fg else 'NA'
        lines.append(f"| {group} | {row['plane_m']['mean']:.4f} | {fg_text} | "
                     f"{row['support_coverage_m']['mean']:.4f} | {100*row['outside_hull']['mean']:.2f}% | "
                     f"{100*row['source_fg_outside_box']['mean']:.2f}% |")
    lines += ['', 'All arms use the same measured reference patches and query identities. Lower distances are better.',
        'NN/hull metrics describe finite sparse support, not a complete surface. Foreground is defined by the source anchor GT box.',
        'Three diffusion sampling seeds share ONE trained model; they are not independent training seeds.',
        'This geometry-only pilot does not evaluate or establish detection AP gains.',
        '', 'Normal angular error: '+json.dumps(result['normal_angle_degrees'])]
    (args.root/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    os.environ.setdefault('MPLCONFIGDIR','/tmp/hgsfusion-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['Ray','Normal','Det. tangent','Diff. tangent','Diff.+surface']
    x=np.arange(5)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for ax,field,title in zip(axes,['plane_m','support_coverage_m','source_fg_outside_box'],
        ['Fixed-reference point-to-plane','Fixed support to generated points','Source-object box outside']):
        values=[summary[g][field]['mean'] for g in groups]
        errors=[summary[g][field]['sampling_std'] for g in groups]
        ax.bar(x,values,yerr=errors,color=['#777','#3989a8','#68a56a','#cf973a','#b5614a'],capsize=3)
        ax.set_xticks(x,labels,rotation=25,ha='right');ax.set_title(title)
        ax.set_ylabel('meters' if field!='source_fg_outside_box' else 'fraction')
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Geometry pilot: 256 train / 64 val frames; frozen detector; no AP claim')
    fig.savefig(args.root/'comparison.png',dpi=150)


if __name__=='__main__':main()
