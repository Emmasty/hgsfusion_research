"""Small frozen-generator geometry pilot; no detection/AP claim.

Cached model inputs are radar/image only. LiDAR and boxes are loaded AFTER
generation into a separate targets dictionary. Validation targets never enter
predict(). All arms preserve query identities and apply identical bounds.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools/research'))

import numpy as np
import torch
from torch.nn import functional as F
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.utils.calibration_kitti import Calibration
from pcdet.utils.object3d_kitti import get_objects_from_label
from audit_surface_supervision import load_frame
from audit_diffusion_supervision import object_ids
from diffusion_online.surface_teacher import local_surface_teacher, rasterize_depth_and_surface, _plane, _surrounded
from diffusion_online.lidar_teacher import cap_support_mass
from tangent_pilot_core import PlaneHead, TangentHead, alpha_schedule, disk_bound, predict, tangent_basis

DEFAULT_RUN = 'output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_quality/s1_surface_quality_full_20261020-002334'
ARMS = ['deterministic','diffusion','surface_diffusion']


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def device_dict(value, device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in value.items()}


def load_generator(config, checkpoint, device):
    spec = importlib.util.spec_from_file_location('tangent_frozen_generator', ROOT/'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.OnlineRadarDiffusion(config.MODEL.FusionVFE.OnlineDiffusion, config.DATA_CONFIG.POINT_CLOUD_RANGE)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model_state']
    prefix = 'fusion_vfe.online_diffusion.'
    model.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}, strict=True)
    model.collect_pilot_diagnostics = True
    return model.to(device).eval().requires_grad_(False)


def frame_ids(config, split, count):
    ids = []
    for name in config.DATA_CONFIG.INFO_PATH[split]:
        with (ROOT/config.DATA_CONFIG.DATA_PATH/name).open('rb') as stream:
            ids += [str(x['point_cloud']['lidar_idx']) for x in pickle.load(stream)]
    ids = sorted(set(ids))
    return [ids[int(i)] for i in np.linspace(0,len(ids)-1,min(count,len(ids))).round()]


def prepare(args):
    cfg_path = args.run/Path(json.loads((args.run/'run_manifest.json').read_text())['config']).name
    config = cfg_from_yaml_file(str(cfg_path), EasyDict())
    checkpoint = args.run/f'ckpt/checkpoint_epoch_{args.epoch}.pth'
    train_ids, val_ids = frame_ids(config,'train',args.train_frames), frame_ids(config,'test',args.val_frames)
    assert not set(train_ids)&set(val_ids)
    manifest = dict(protocol='tangent_geometry_v1',config=str(cfg_path),checkpoint=str(checkpoint),
        checkpoint_sha256=digest(checkpoint),train_ids=train_ids,val_ids=val_ids,
        seed=args.seed,teacher='same measured-XYZ local surface teacher; all queries; separate targets',
        inference_inputs='frozen radar/image condition + baseline geometry + source context',
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),
            ROOT/'tools/research/tangent_pilot_core.py',ROOT/'diffusion_online/surface_teacher.py',
            ROOT/'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py']})
    manifest_path=args.output/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Output belongs to another protocol; use a new output directory')
    dump(manifest_path,manifest)
    model=load_generator(config,checkpoint,args.device)
    kwargs={k.lower():v for k,v in model.surface_cfg.items() if k not in ('ENABLED','WEIGHT','WARMUP_STEPS')}
    records=[]
    with torch.no_grad():
        for split,ids in [('train',train_ids),('val',val_ids)]:
            for index,frame in enumerate(ids):
                path=args.output/f'cache/{split}_{frame}.pt'
                if path.exists():
                    saved=torch.load(path,map_location='cpu',weights_only=False)
                    records.append(saved['summary']);continue
                batch,lidar_root,shape=load_frame(config,frame)
                batch=device_dict(batch,args.device)
                captured=[]
                hook=model.base.register_forward_hook(lambda mod,inp,out:captured.append(
                    torch.cat((out[0],(out[2]/5)[:,None]),1)))
                model(batch)
                hook.remove()
                rec,meta=model.pilot_frames[0],batch['diffusion_groups'][0]
                inside=rec['inside']; n=int(inside.sum())
                base=rec['generated_xyz_original'][inside]
                r2c,p2=batch['trans_lidar_to_cam'][0],batch['trans_cam_to_img'][0]
                base_cam=base@r2c[:3,:3].T+r2c[:3,3]
                source=rec['source_xyz'][inside]
                features=torch.cat((captured[0][inside],base/50,
                    meta['anchor_attributes'][meta['source_index']]/base.new_tensor([20,10,10,4]),
                    meta['offset_xyz']/3,meta['mask_score'][:,None],meta['image_quality'][:,None]),1)
                inputs=dict(features=features,base_camera=base_cam,base_radar=base,
                    prior_radar=base-meta['ray_direction']*rec['shift'][inside,None],
                    source_radar=source,r2c=r2c,p2=p2,image_shape=base.new_tensor(shape),
                    pc_range=base.new_tensor(config.DATA_CONFIG.POINT_CLOUD_RANGE),source_index=meta['source_index'])
                assert all(torch.isfinite(v).all() for v in inputs.values())
                # Privileged data begins here, after all inference inputs exist.
                lc=Calibration(lidar_root/'calib'/f'{frame}.txt')
                xyz=np.fromfile(lidar_root/'velodyne'/f'{frame}.bin',np.float32).reshape(-1,4)[:,:3]
                luv,_=lc.lidar_to_img(xyz)
                _,raw_records=rasterize_depth_and_surface(luv,lc.lidar_to_rect(xyz),shape)
                raw_records=torch.from_numpy(raw_records).to(args.device)
                teacher=local_surface_teacher(raw_records,shape,rec['uv'][inside],rec['prior_depth'][inside],
                    rec['lower'][inside],rec['upper'][inside],p2,**kwargs)
                ids_sorted=raw_records[:,0].long()
                support_index=torch.searchsorted(ids_sorted,teacher['support_ids']).clamp_max(len(ids_sorted)-1)
                support=raw_records[support_index,1:4]
                center,normal,_,_,_=_plane(support,teacher['support_weights'],min_support=6)
                origin=-torch.linalg.solve(p2[:,:3],p2[:,3])
                normal=torch.where(((normal*(center-origin)).sum(1)>0)[:,None],-normal,normal)
                weight,stats=cap_support_mass(teacher['quality'],teacher['support_ids'],
                    teacher['support_weights'],teacher['valid'],ids_sorted[:0],base.new_empty(0))
                radar_root=ROOT/config.DATA_CONFIG.DATA_PATH/'training'
                objs=[o for o in get_objects_from_label(radar_root/'label_2'/f'{frame}.txt')
                      if o.cls_type in ('Car','Pedestrian','Cyclist')]
                source_cam=(source@r2c[:3,:3].T+r2c[:3,3]).cpu().numpy()
                obj=object_ids(source_cam,objs)
                classes=np.array([0 if i<0 else {'Car':1,'Pedestrian':2,'Cyclist':3}[objs[i].cls_type] for i in obj])
                boxes=np.zeros((n,7),np.float32)
                for j,o in enumerate(objs):boxes[obj==j]=np.r_[o.loc,o.l,o.w,o.h,o.ry]
                targets=dict(valid=teacher['valid'],normal=normal,center=center,support=support,
                    support_weights=teacher['support_weights'],weight=weight,
                    source_class=torch.from_numpy(classes).to(args.device),source_box=torch.from_numpy(boxes).to(args.device))
                summary=dict(frame=frame,split=split,generated=n,surface=int(teacher['valid'].sum()),
                    positive=int((weight>0).sum()),effective_mass=stats['effective_mass'])
                payload=dict(inputs={k:v.cpu() for k,v in inputs.items()},
                    targets={k:v.cpu() for k,v in targets.items()},summary=summary)
                path.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,path)
                records.append(summary)
                if index==0 or (index+1)%16==0:
                    print('cache',split,index+1,'/',len(ids),summary,flush=True)
    dump(args.output/'cache_summary.json',records)


def weighted(value,weight):
    return (value*weight).sum()/weight.sum().clamp_min(1e-8)


def finite_step(loss,model,optimizer):
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite pilot loss')
    optimizer.zero_grad();loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
    if not torch.isfinite(norm):raise FloatingPointError('Nonfinite pilot gradient')
    optimizer.step()
    return float(norm)


def train(args):
    manifest=json.loads((args.output/'manifest.json').read_text())
    rows=[]
    for frame in manifest['train_ids']:
        row=torch.load(args.output/f'cache/train_{frame}.pt',map_location='cpu',weights_only=False)
        i,t=row['inputs'],row['targets'];use=t['valid']&(t['weight']>0)
        if not use.any():continue
        weight=t['weight'][use];weight=weight/weight.sum()
        rows.append(dict(features=i['features'][use],base=i['base_camera'][use],normal=t['normal'][use],
            center=t['center'][use],support=t['support'][use],mixture=t['support_weights'][use],
            weight=weight,source_class=t['source_class'][use]))
    if not rows:raise ValueError('No train surface labels')
    data={k:torch.cat([r[k] for r in rows]).to(args.device) for k in rows[0]}
    mean,std=data['features'].mean(0),data['features'].std(0).clamp_min(.05)
    data['features']=((data['features']-mean)/std).clamp(-8,8)
    torch.manual_seed(args.seed)
    plane=PlaneHead(len(mean)).to(args.device)
    optimizer=torch.optim.Adam(plane.parameters(),lr=args.lr)
    rng=torch.Generator(device=args.device).manual_seed(args.seed+1)
    logs=[]
    for step in range(1,args.steps+1):
        index=torch.randint(len(data['features']),(args.batch,),generator=rng,device=args.device)
        x={k:v[index] for k,v in data.items()}
        normal,_,distance=plane(x['features'])
        target_distance=((x['center']-x['base'])*x['normal']).sum(1)
        angle=1-(normal*x['normal']).sum(1)
        loss=weighted(angle+F.smooth_l1_loss(distance,target_distance,beta=.1,reduction='none'),x['weight'])
        grad=finite_step(loss,plane,optimizer)
        if step==1 or step%50==0 or step==args.steps:
            row=dict(stage='plane',step=step,loss=float(loss),grad=grad);logs.append(row);print(row,flush=True)
    plane.eval().requires_grad_(False)
    with torch.no_grad():
        normal,basis,distance=plane(data['features'])
        center=data['base']+normal*distance[:,None]
    normal_queries=len(data['features'])
    # A separate bounded-support control avoids projecting distant supports
    # onto an artificial circle. It is not a validation-time label gate.
    if args.target_policy=='bounded':
        projected=torch.bmm(data['support']-center[:,None],basis).norm(dim=2)
        mixture=data['mixture']*(projected<=args.radius)
        eligible=mixture.sum(1)>0
        if not eligible.any():raise ValueError('No support lies inside the tangent budget')
        data={k:v[eligible] for k,v in data.items()}
        data['mixture']=mixture[eligible]/mixture[eligible].sum(1,keepdim=True)
        normal,basis,center=normal[eligible],basis[eligible],center[eligible]
    states={}
    for arm in ARMS:
        torch.manual_seed(args.seed+2)
        model=TangentHead(len(mean)).to(args.device)
        optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
        rng=torch.Generator(device=args.device).manual_seed(args.seed+3)
        alpha=alpha_schedule(args.device)
        for step in range(1,args.steps+1):
            index=torch.randint(len(data['features']),(args.batch,),generator=rng,device=args.device)
            x={k:v[index] for k,v in data.items()}
            selected=torch.multinomial(x['mixture'],1,generator=rng).squeeze(1)
            target=x['support'][torch.arange(len(index),device=args.device),selected]
            tangent=torch.bmm(basis[index].transpose(1,2),(target-center[index])[:,:,None]).squeeze(-1)
            clean=disk_bound(tangent/args.radius,1.)
            t=torch.randint(100,(len(index),),generator=rng,device=args.device)
            noise=torch.randn(clean.shape,generator=rng,device=args.device)
            a=alpha[t,None]
            if arm=='deterministic':
                estimate=model(torch.zeros_like(clean),torch.zeros_like(t,dtype=torch.float),x['features'])
                raw=(estimate-clean).square().mean(1)
            else:
                noisy=a.sqrt()*clean+(1-a).sqrt()*noise
                estimate=model(noisy,t.float()/99,x['features'])
                raw=(estimate-noise).square().mean(1)
                if arm=='surface_diffusion':
                    reconstruction=disk_bound((noisy-(1-a).sqrt()*estimate)/a.sqrt(),1.)
                    position=center[index]+args.radius*torch.bmm(basis[index],reconstruction[:,:,None]).squeeze(-1)
                    plane_error=((position-x['center'])*x['normal']).sum(1)
                    raw=raw+.5*a[:,0]*F.smooth_l1_loss(plane_error,torch.zeros_like(plane_error),beta=.1,reduction='none')
            loss=weighted(raw,x['weight']);grad=finite_step(loss,model,optimizer)
            if step==1 or step%50==0 or step==args.steps:
                row=dict(stage=arm,step=step,loss=float(loss),grad=grad);logs.append(row);print(row,flush=True)
        states[arm]={k:v.detach().cpu() for k,v in model.state_dict().items()}
    torch.save(dict(plane=plane.cpu().state_dict(),tangent=states,mean=mean.cpu(),std=std.cpu(),
        features=len(mean),steps=args.steps,radius=args.radius,seed=args.seed,
        target_policy=args.target_policy),args.output/'pilot_models.pt')
    dump(args.output/'train_log.json',logs)
    dump(args.output/'training_metadata.json',dict(steps_per_arm=args.steps,plane_steps=args.steps,batch=args.batch,
        lr=args.lr,seed=args.seed,train_queries=len(data['features']),normal_train_queries=normal_queries,
        target_policy=args.target_policy,radius=args.radius,train_frames=len(rows),
        training_entry_sha256=digest(__file__),
        parameters_plane=sum(p.numel() for p in plane.parameters()),
        parameters_tangent=sum(p.numel() for p in model.parameters()),manifest_sha256=digest(args.output/'manifest.json'),
        caveat='Frozen production generator; new heads only; no detector updates; not AP evaluation'))


def stats(values):
    x=np.asarray(values,float)
    return dict(count=len(x),mean=float(x.mean()) if len(x) else None,
        median=float(np.median(x)) if len(x) else None,p95=float(np.quantile(x,.95)) if len(x) else None)


def source_box_inside(camera,boxes):
    delta=camera-boxes[:,:3];co,si=boxes[:,6].cos(),boxes[:,6].sin()
    x=delta[:,0]*co-delta[:,2]*si;z=delta[:,0]*si+delta[:,2]*co
    return ((x.abs()<=boxes[:,3]/2)&(z.abs()<=boxes[:,4]/2)&
            (delta[:,1]>=-boxes[:,5])&(delta[:,1]<=0))


def evaluate(args):
    state=torch.load(args.output/'pilot_models.pt',map_location='cpu',weights_only=False)
    manifest=json.loads((args.output/'manifest.json').read_text())
    plane=PlaneHead(state['features']).to(args.device).eval();plane.load_state_dict(state['plane'])
    mean,std=state['mean'].to(args.device),state['std'].to(args.device)
    models={}
    for arm in ARMS:
        model=TangentHead(state['features']).to(args.device).eval();model.load_state_dict(state['tangent'][arm]);models[arm]=model
    arms=[('ray',0),('normal_only',0),('deterministic',0)]+[(a,s) for a in ['diffusion','surface_diffusion'] for s in range(3)]
    output={};predictions={};frame_offsets=[];label_rows=[]
    for arm,seed in arms:
        key=f'{arm}_seed{seed}';records=[];points=[];support_distances=[]
        for frame_index,frame in enumerate(manifest['val_ids']):
            row=torch.load(args.output/f'cache/val_{frame}.pt',map_location='cpu',weights_only=False)
            inputs=device_dict(row['inputs'],args.device);targets=device_dict(row['targets'],args.device)
            inputs['features']=((inputs['features']-mean)/std).clamp(-8,8)
            camera,radar,accepted=predict(inputs,plane,models.get(arm),arm,seed=state['seed']+1009*int(frame)+seed,
                radius=state['radius'])
            assert len(camera)==len(inputs['base_camera']) and torch.isfinite(camera).all()
            valid=targets['valid']
            normal,basis=tangent_basis(targets['normal'])
            plane_distance=((camera-targets['center'])*normal).sum(1).abs()
            nearest=(camera[:,None]-targets['support']).norm(dim=2).masked_fill(targets['support_weights']<=0,float('inf')).min(1).values
            offset=torch.bmm(targets['support']-camera[:,None],basis)
            hull=_surrounded(offset,targets['support_weights']>0)
            move=(radar-inputs['base_radar']).norm(dim=1)
            src_class=targets['source_class']
            inside=source_box_inside(camera,targets['source_box'])
            packed=torch.stack((torch.full_like(move,frame_index),valid.float(),plane_distance,nearest,
                hull.float(),move,src_class.float(),inside.float()),1).cpu().numpy()
            records.append(packed);points.append(radar.cpu().numpy())
            # Matched, fixed support sets for all candidates of each source.
            src=inputs['source_index'].cpu().numpy();support=targets['support'].cpu().numpy()
            mix=targets['support_weights'].cpu().numpy();cam=camera.cpu().numpy();v=valid.cpu().numpy()
            for source in np.unique(src[v]):
                use=(src==source)&v
                cloud=np.unique(support[use][mix[use]>0],axis=0)
                pred=cam[src==source]
                distances=np.linalg.norm(cloud[:,None]-pred[None],axis=2).min(1)
                support_distances.append(float(distances.mean()))
            if arm=='ray':frame_offsets.append(len(camera))
        a=np.concatenate(records);use=a[:,1]>0
        output[key]=dict(generated=len(a),fixed_reference_queries=int(use.sum()),
            plane_distance_m=stats(a[use,2]),nearest_support_distance_m=stats(a[use,3]),
            outside_support_hull_fraction=float((a[use,4]<.5).mean()),
            movement_m=stats(a[:,5]),support_to_generated_nn_m=stats(support_distances),
            source_foreground_outside_box_fraction=float((a[a[:,6]>0,7]<.5).mean()),
            by_source_class={str(c):dict(plane_distance_m=stats(a[use&(a[:,6]==c),2]),
                nearest_support_distance_m=stats(a[use&(a[:,6]==c),3])) for c in range(4)})
        predictions[key]=np.concatenate(points)
        predictions[key+'_metrics']=a
        print(key,json.dumps(output[key]),flush=True)
    normal_angles=[]
    for frame in manifest['val_ids']:
        row=torch.load(args.output/f'cache/val_{frame}.pt',map_location='cpu',weights_only=False)
        x=((row['inputs']['features'].to(args.device)-mean)/std).clamp(-8,8)
        with torch.no_grad():n,_,_=plane(x)
        valid=row['targets']['valid'];truth=row['targets']['normal'][valid].to(args.device)
        angle=(n[valid.to(args.device)]*truth).sum(1).abs().clamp(0,1).acos()*180/torch.pi
        normal_angles.extend(angle.cpu().tolist())
    dump(args.output/'results.json',dict(arms=output,normal_angle_degrees=stats(normal_angles),
        train_frames=len(manifest['train_ids']),val_frames=len(manifest['val_ids']),
        reference='fixed pre-move LiDAR surface patches, scored after prediction; same queries across arms',
        caveats=['Geometry pilot only, not detection AP','Nearest-neighbor metrics depend on LiDAR sampling',
                 'Missing surface labels remain unknown','Local planar supports do not establish a globally correct surface',
                 'All valid candidates retained; physical violations backtrack without reading labels']))
    np.savez_compressed(args.output/'predictions.npz',**predictions,frame_lengths=np.array(frame_offsets),
        frame_ids=np.array(manifest['val_ids']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','train','evaluate','all'])
    parser.add_argument('--run',type=Path,default=Path(DEFAULT_RUN))
    parser.add_argument('--epoch',type=int,default=19)
    parser.add_argument('--output',type=Path,default=Path('output/test/1021/tangent_surface_pilot'))
    parser.add_argument('--train_frames',type=int,default=256)
    parser.add_argument('--val_frames',type=int,default=64)
    parser.add_argument('--steps',type=int,default=500)
    parser.add_argument('--batch',type=int,default=512)
    parser.add_argument('--lr',type=float,default=3e-4)
    parser.add_argument('--radius',type=float,default=.5)
    parser.add_argument('--target_policy',choices=['clip','bounded'],default='bounded')
    parser.add_argument('--seed',type=int,default=1021)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if min(args.train_frames,args.val_frames,args.steps,args.batch)<1 or args.radius<=0:parser.error('Budgets must be positive')
    torch.set_num_threads(2)
    for name in ['prepare','train','evaluate']:
        if args.stage in (name,'all'):
            print('Starting',name,flush=True)
            if name=='evaluate':
                with torch.no_grad():evaluate(args)
            else:globals()[name](args)
    if args.stage in ('all','evaluate'):
        dump(args.output/'complete.json',dict(status='completed',results=str(args.output/'results.json')))


if __name__=='__main__':
    main()
