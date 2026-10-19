"""Offline Gaussian LiDAR teacher pilot; no detector training or model edits.

Coverage uses actual fixed runtime queries, including physical depth bounds.
Quality hides LiDAR before constructing teachers; no withheld depth or GT is
used to select supports. Random and image-row-band holes are separate tests.
"""
import importlib.util
import argparse
import json
from pathlib import Path
import sys
import time
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.utils.calibration_kitti import Calibration
from pcdet.utils.object3d_kitti import get_objects_from_label
from diffusion_online.geometry import lidar_depth_targets,camera_rays,ray_shift_bounds,normalized_match_weights
from diffusion_online.lidar_teacher import local_depth_teacher,cap_support_mass

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
A=load('gaussian_existing_audit','tools/research/audit_diffusion_supervision.py')
Generator=load('gaussian_pilot_generator','pcdet/models/backbones_3d/vfe/online_radar_diffusion.py').OnlineRadarDiffusion

METHODS={
 'gauss_iso_z':dict(sigma=(2.,2.),guard=False,inverse=False,enclose=False),
 'gauss_aniso_z':dict(sigma=(2.,4.),guard=False,inverse=False,enclose=False),
 'gauss_wide_z':dict(sigma=(3.,6.),guard=False,inverse=False,enclose=False),
 'guard_aniso_z':dict(sigma=(2.,4.),guard=True,inverse=False,enclose=False),
 'guard_aniso_inverse':dict(sigma=(2.,4.),guard=True,inverse=True,enclose=False),
 'guard_enclosed_inverse':dict(sigma=(2.,4.),guard=True,inverse=True,enclose=True),
 'guard_wide_inverse':dict(sigma=(3.,6.),guard=True,inverse=True,enclose=False),
}

def gaussian(pixels,depths,queries,*,sigma,guard,inverse,enclose):
    sigma=np.array(sigma);tree=cKDTree(pixels/sigma)
    neighborhoods=tree.query_ball_point(queries/sigma,3.)
    output=np.zeros(len(queries));valid=np.zeros(len(queries),bool);neff=np.zeros(len(queries))
    for j,ids in enumerate(neighborhoods):
        if not ids:continue
        ids=np.asarray(ids);offset=pixels[ids]-queries[j];z=depths[ids].astype(float)
        weights=np.exp(-.5*((offset/sigma)**2).sum(1));mass=weights.sum();p=weights/mass
        effective=mass**2/(weights**2).sum();neff[j]=effective
        mean=(p*z).sum();std=np.sqrt((p*(z-mean)**2).sum())
        if guard and (len(ids)<3 or effective<2 or mass<.05 or np.ptp(z)>2. or std>.5):continue
        if enclose:
            # Refuse extrapolation outside the support hull, and degenerate
            # one-line support. Angular enclosure is a 2D hull membership test.
            if np.linalg.norm(offset,axis=1).min()>1e-7:
                angles=np.sort(np.arctan2(offset[:,1],offset[:,0]))
                gap=np.diff(np.r_[angles,angles[0]+2*np.pi]).max()
                if gap>np.pi+1e-8:continue
            centered=offset-(p[:,None]*offset).sum(0)
            covariance=(centered*p[:,None]).T@centered
            if np.linalg.eigvalsh(covariance)[0]<.05:continue
        output[j]=1/(p/z).sum() if inverse else mean
        valid[j]=True
    return output,valid,neff

def build_teachers(pixels,depths,queries,shape,prior=None,lower=None,upper=None):
    depth_map=np.zeros(shape,np.float32);depth_map[pixels[:,1],pixels[:,0]]=depths
    predictions={}
    for radius in (2,6):
        target,_,valid,_,_=lidar_depth_targets(torch.from_numpy(depth_map),torch.from_numpy(queries.astype(np.float32)),radius,2.)
        predictions[f'nearest{radius}']=(target.numpy(),valid.numpy())
    if prior is not None:
        target,valid,_=A.feasible_first_targets(depth_map,queries,prior,lower,upper,6)
        predictions['reachable_first6']=(target,valid)
    for name,kwargs in METHODS.items():
        target,valid,_=gaussian(pixels.astype(float),depths,queries,**kwargs)
        predictions[name]=(target,valid)
    return predictions

def metrics(errors):
    x=np.asarray(errors)
    return dict(count=len(x),mae_m=float(x.mean()) if len(x) else None,p95_m=float(np.quantile(x,.95)) if len(x) else None,over_1m_fraction=float((x>1).mean()) if len(x) else None)


def support_details(pixels, depths, query, width):
    offset = (pixels - query) / np.array([3., 6.])
    selected = np.flatnonzero((offset ** 2).sum(1) <= 9.)
    weight = np.exp(-.5 * (offset[selected] ** 2).sum(1))
    weight = weight / weight.sum() if len(weight) else weight
    return dict(uv=pixels[selected].tolist(), pixel_id=(pixels[selected,1]*width+pixels[selected,0]).tolist(),
                depth=depths[selected].tolist(),
                weight=weight.tolist())


def save_crop(image, query, supports, path, text):
    h,w = image.shape[:2]
    u,v = np.rint(query).astype(int)
    left,top,right,bottom = max(0,u-70),max(0,v-55),min(w,u+71),min(h,v+56)
    crop = Image.fromarray(np.uint8(np.clip(image[top:bottom,left:right] * 255,0,255))).resize(
        ((right-left)*3,(bottom-top)*3))
    draw = ImageDraw.Draw(crop)
    for x,y in supports['uv']:
        x,y=(x-left)*3,(y-top)*3
        draw.ellipse((x-3,y-3,x+3,y+3),outline='lime',width=2)
    x,y=(query[0]-left)*3,(query[1]-top)*3
    draw.ellipse((x-6,y-6,x+6,y+6),outline='red',width=2)
    draw.rectangle((0,0,crop.width,25),fill='black')
    draw.text((3,3),text,fill='white')
    crop.save(path)

def self_checks():
    pixels=np.array([[-1.,-1.],[1.,-1.],[-1.,1.],[1.,1.]])
    pred,valid,_=gaussian(pixels,np.full(4,10.),np.array([[0.,0.],[100.,100.]]),**METHODS['guard_enclosed_inverse'])
    assert valid.tolist()==[True,False] and abs(pred[0]-10)<1e-9
    z=np.array([10.,20.,10.,20.]);pred,valid,_=gaussian(pixels,z,np.array([[0.,0.]]),**METHODS['gauss_aniso_z'])
    assert valid[0] and abs(pred[0]-15)<1e-9
    assert not gaussian(pixels,z,np.array([[0.,0.]]),**METHODS['guard_aniso_z'])[1][0]
    assert not gaussian(pixels[:1],np.array([10.]),np.array([[0.,0.]]),**METHODS['guard_aniso_z'])[1][0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',type=int,default=16)
    parser.add_argument('--output_dir',type=Path,required=True)
    parser.add_argument('--exclude_ids_json',type=Path)
    parser.add_argument('--frames_json',type=Path,help='Reuse exact frame_ids from an existing audit result')
    parser.add_argument('--ckpt',type=Path,default=ROOT/'output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_source_pillars/source_pillars_swinL_full/ckpt/checkpoint_epoch_19.pth')
    args=parser.parse_args()
    if args.frames<1:parser.error('--frames must be positive')
    self_checks();torch.set_num_threads(2);started=time.time()
    config=cfg_from_yaml_file(str(ROOT/'tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_source_pillars.yaml'),EasyDict())
    ckpt=args.ckpt
    state=torch.load(ckpt,map_location='cpu',weights_only=False)['model_state'];prefix='fusion_vfe.online_diffusion.'
    model=Generator(config.MODEL.FusionVFE.OnlineDiffusion,config.DATA_CONFIG.POINT_CLOUD_RANGE).eval()
    model.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True);del state
    radar_root=ROOT/config.DATA_CONFIG.DATA_PATH/'training';lidar_root=ROOT/config.DATA_CONFIG.DATA_LIDAR_PATH/'training'
    ids=(ROOT/config.DATA_CONFIG.DATA_PATH/'ImageSets/train.txt').read_text().split()
    if args.exclude_ids_json:
        excluded=set(json.loads(args.exclude_ids_json.read_text())['frame_ids']);ids=[frame for frame in ids if frame not in excluded]
    if args.frames_json:
        requested=json.loads(args.frames_json.read_text())['frame_ids']
        if len(set(requested))!=len(requested) or set(requested)-set(ids):
            raise ValueError('frames_json contains duplicate or unavailable official train IDs')
        ids=requested;selected=np.arange(len(ids))
    else:
        selected=np.linspace(0,len(ids)-1,min(args.frames,len(ids))).round().astype(int)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'crops').mkdir(exist_ok=True)
    outliers=(args.output_dir/'quality_outliers.jsonl').open('w')
    raw_queries=[];runtime_stats=[];parity_frames=0
    pc=np.array(config.DATA_CONFIG.POINT_CLOUD_RANGE);rows=[];coverage=defaultdict(lambda:defaultdict(int));errors=defaultdict(lambda:defaultdict(list));common_errors=defaultdict(lambda:defaultdict(list));query_totals=defaultdict(int)
    classes_quality=defaultdict(lambda:defaultdict(list))
    for index in selected:
        frame=ids[index];image=np.asarray(Image.open(radar_root/'image_2'/f'{frame}.jpg'),np.float32)/255;h,w=image.shape[:2]
        calibration=Calibration(radar_root/'calib'/f'{frame}.txt');raw=np.fromfile(radar_root/'velodyne'/f'{frame}.bin',np.float32).reshape(-1,7)
        uv,z=calibration.lidar_to_img(raw[:,:3]);keep=((uv>=[0,0])&(uv<[w,h])).all(1)&(z>0)&((raw[:,:3]>=pc[:3])&(raw[:,:3]<pc[3:])).all(1);raw=raw[keep]
        points=np.ones((len(raw),18),np.float32);points[:,0]=0;points[:,1:8]=raw
        r2c=np.eye(4,dtype=np.float32);r2c[:3,:3]=calibration.R0@calibration.V2C[:,:3];r2c[:3,3]=calibration.R0@calibration.V2C[:,3]
        with np.load(ROOT/config.DATA_CONFIG.ONLINE_MASK_DIR/f'{frame}.npz') as masks:score=masks['soft_score'].astype(np.float32);classes=masks['class_id'].astype(np.int64)
        batch=dict(points=torch.from_numpy(points),batch_size=1,frame_id=[frame],images=torch.from_numpy(image).permute(2,0,1)[None],image_shape=torch.tensor([[h,w]]),lidar_aug_matrix=torch.eye(4)[None],trans_lidar_to_cam=torch.from_numpy(r2c)[None],trans_cam_to_img=torch.from_numpy(calibration.P2)[None],diffusion_mask_score_map=torch.from_numpy(score)[None],diffusion_mask_class_map=torch.from_numpy(classes)[None])
        with torch.no_grad():meta=model(batch)['diffusion_groups'][0]
        if meta is None:continue
        # LiDAR/GT start here; neither entered the fixed generator.
        pixels,depths,camera=A.rasterized_lidar(frame,lidar_root,(h,w));queries=meta['image_uv'].numpy();prior=meta['prior_camera_depth'].numpy()
        origin,direction=camera_rays(meta['image_uv'],batch['trans_lidar_to_cam'][0],batch['trans_cam_to_img'][0]);lower,upper,ray_valid=ray_shift_bounds(origin,direction,meta['prior_camera_depth'],meta['anchor_xyz'][meta['source_index']].norm(dim=1),3.,2.)
        lower,upper,rv=lower.numpy(),upper.numpy(),ray_valid.numpy()
        objects=[o for o in get_objects_from_label(radar_root/'label_2'/f'{frame}.txt') if o.cls_type in ['Car','Pedestrian','Cyclist']]
        source_ids=A.object_ids(calibration.lidar_to_rect(meta['anchor_xyz'][meta['source_index']].numpy()),objects)
        pred=build_teachers(pixels,depths,queries,(h,w),prior,lower,upper)
        accepted={name:valid&rv&((target-prior)>=lower)&((target-prior)<=upper) for name,(target,valid) in pred.items()}
        baseline=accepted['nearest2'];row=dict(frame=frame,candidates=len(queries),image_shape=[h,w],coverage={})
        sparse=np.zeros((h,w),np.float32);sparse[pixels[:,1],pixels[:,0]]=depths
        tensor=torch.from_numpy(sparse);quv=torch.from_numpy(queries)
        teacher=local_depth_teacher(tensor,quv,torch.from_numpy(prior),torch.from_numpy(lower),
            torch.from_numpy(upper),'gaussian')
        actual=teacher['valid'].numpy()&rv
        if not np.array_equal(actual,accepted['guard_wide_inverse']):
            raise AssertionError(f'{frame}: training/offline teacher acceptance differs')
        np.testing.assert_allclose(teacher['target'].numpy()[actual],
            pred['guard_wide_inverse'][0][actual],rtol=2e-5,atol=2e-5)
        parity_frames+=1
        _,_,_,direct_quality,direct_ids=lidar_depth_targets(tensor,quv,2,2.)
        direct_mask=torch.from_numpy(baseline)
        direct_weight=normalized_match_weights(direct_quality,direct_ids,direct_mask)
        weak_valid=teacher['valid']&torch.from_numpy(rv)&~direct_mask
        effective,stats=cap_support_mass(teacher['quality'],teacher['support_ids'],
            teacher['support_weights'],weak_valid,direct_ids[direct_mask],direct_weight[direct_mask])
        row['weak_support_mass']=dict(stats,new_queries=int(weak_valid.sum()),
            direct_unique_supports=int(direct_ids[direct_mask].unique().numel()))
        scan=meta['source_scan_id'].numpy()
        row['source_scan']={key:dict(candidates=int(mask.sum()),direct=int((baseline&mask).sum()),
            gaussian_union=int(((actual|baseline)&mask).sum()),effective_mass=float(effective.numpy()[mask].sum()))
            for key,mask in [('current',np.abs(scan)<.5),('historical',np.abs(scan)>=.5)]}
        distance=meta['anchor_xyz'][meta['source_index']].norm(dim=1).numpy()
        row['source_range']={key:dict(candidates=int(mask.sum()),direct=int((baseline&mask).sum()),
            gaussian_union=int(((actual|baseline)&mask).sum()),effective_mass=float(effective.numpy()[mask].sum()))
            for key,mask in [('0_20',distance<20),('20_40',(distance>=20)&(distance<40)),('40_plus',distance>=40)]}
        runtime_stats.append(stats)
        for name,mask in accepted.items():
            union=baseline|mask;coverage[name]['candidates']+=len(queries);coverage[name]['accepted']+=int(mask.sum());coverage[name]['union_direct']+=int(union.sum());coverage[name]['new_vs_direct']+=int((mask&~baseline).sum())
            row['coverage'][name]=dict(accepted=int(mask.sum()),union_direct=int(union.sum()))
            for cls in ['Car','Pedestrian','Cyclist']:
                cls_ids=[i for i,obj in enumerate(objects) if obj.cls_type==cls];is_class=np.isin(source_ids,cls_ids)
                coverage[name][cls+'_source_candidates']+=int(is_class.sum());coverage[name][cls+'_source_union']+=int((union&is_class).sum())
        rng=np.random.default_rng(20261018+int(frame));held=rng.random(len(depths))<.2
        splits={'random20':held,'row_bands':pixels[:,1]%12<4}
        lidar_ids=A.object_ids(camera,objects)
        for split,test in splits.items():
            test_ids=np.flatnonzero(test);query_ids=rng.choice(test_ids,min(1024,len(test_ids)),replace=False);train_ids=np.flatnonzero(~test)
            truth=depths[query_ids];query=pixels[query_ids].astype(float);teachers=build_teachers(pixels[train_ids],depths[train_ids],query,(h,w));query_totals[split]+=len(query)
            nn_target,nn_valid=teachers['nearest6']
            guard_target,guard_valid=teachers['guard_wide_inverse']
            query_class=np.zeros(len(query),int)
            for ci,cls in enumerate(['Car','Pedestrian','Cyclist'],1):
                obj_indices=[i for i,obj in enumerate(objects) if obj.cls_type==cls]
                query_class[np.isin(lidar_ids[query_ids],obj_indices)]=ci
            raw_queries.append(np.column_stack([np.full(len(query),int(frame)),
                np.full(len(query),0 if split=='random20' else 1),query_ids,query,truth,
                guard_target,guard_valid,nn_target,nn_valid,query_class]))
            error_guard=np.abs(guard_target-truth)
            bad=np.flatnonzero(guard_valid&(error_guard>1.))
            worst=int(bad[np.argmax(error_guard[bad])]) if len(bad) else -1
            for qi in bad:
                supports=support_details(pixels[train_ids],depths[train_ids],query[qi],w)
                near=((queries-query[qi])**2).sum(1)<=4
                reachable=((guard_target[qi]-prior)>=lower)&((guard_target[qi]-prior)<=upper)&rv
                detail=dict(frame=frame,split=split,query_id=int(query_ids[qi]),uv=query[qi].tolist(),
                    truth_z=float(truth[qi]),teacher_z=float(guard_target[qi]),error_m=float(error_guard[qi]),
                    class_id=int(query_class[qi]),nearest6_z=float(nn_target[qi]),nearest6_valid=bool(nn_valid[qi]),
                    supports=supports,radar_candidates_within_2px=int(near.sum()),
                    reachable_radar_candidates_within_2px=int((near&reachable).sum()))
                outliers.write(json.dumps(detail)+'\n')
                if query_class[qi]==3 or qi==worst:
                    save_crop(image,query[qi],supports,args.output_dir/'crops'/f'{frame}_{split}_{qi}.png',
                        f'{frame} {split} Z={truth[qi]:.2f} pred={guard_target[qi]:.2f} err={error_guard[qi]:.2f}')
            for name,(target,valid) in teachers.items():
                error=np.abs(target-truth);errors[split][name].extend(error[valid].tolist())
                common=valid&nn_valid;common_errors[split][name].extend([(float(a),float(b)) for a,b in zip(error[common],np.abs(nn_target[common]-truth[common]))])
                if split=='random20':
                    for cls in ['Car','Pedestrian','Cyclist']:
                        cls_ids=[i for i,obj in enumerate(objects) if obj.cls_type==cls];is_class=np.isin(lidar_ids[query_ids],cls_ids);classes_quality[name][cls].extend(error[valid&is_class].tolist())
        rows.append(row);print(json.dumps(dict(progress=len(rows),frame=frame,candidates=len(queries),direct=int(baseline.sum()),gauss_union=row['coverage']['gauss_aniso_z']['union_direct'],guard_union=row['coverage']['guard_aniso_inverse']['union_direct'])),flush=True)
    coverage={name:dict(values,accepted_fraction=values['accepted']/values['candidates'],union_direct_fraction=values['union_direct']/values['candidates']) for name,values in coverage.items()}
    quality={split:{name:dict(metrics(values),acceptance_fraction=len(values)/query_totals[split]) for name,values in methods.items()} for split,methods in errors.items()}
    common={}
    for split,methods in common_errors.items():
        common[split]={}
        for name,values in methods.items():
            arr=np.asarray(values).reshape(-1,2)
            method,nearest=metrics(arr[:,0]),metrics(arr[:,1])
            common[split][name]=dict(count=len(values),method_mae_m=method['mae_m'],
                nearest6_mae_same_queries_m=nearest['mae_m'],method=method,nearest6=nearest,
                paired_absolute_error_difference_mean_m=float((arr[:,0]-arr[:,1]).mean()) if len(arr) else None,
                over_1m_difference_percentage_points=100*(method['over_1m_fraction']-nearest['over_1m_fraction']) if len(arr) else None)
    result=dict(protocol=f'{len(rows)} evenly spaced official train frames; fixed epoch19 generator, no detector training. Query coverage includes current physical bounds. Teacher quality hides all selected LiDAR pixels before interpolation; no depth-based source assignment. Quality is interpolation-only without radar bounds, and is not an estimate of all generated-hole label errors.',checkpoint=str(ckpt),frames=len(rows),frame_ids=[row['frame'] for row in rows],methods=METHODS,guard=dict(min_support=3,min_neff=2,min_mass=.05,max_spread_m=2.,max_std_m=.5,truncate_sigma=3,min_enclosure_covariance_eigenvalue=.05),coverage=coverage,quality=quality,quality_common_with_nearest6=common,random_holdout_class_errors={name:{cls:metrics(vals) for cls,vals in groups.items()} for name,groups in classes_quality.items()},quality_query_totals=dict(query_totals),per_frame=rows,elapsed_seconds=time.time()-started)
    result['training_teacher_parity']=dict(frames=parity_frames,status='passed')
    result['weak_support_mass']={key:float(np.mean([r[key] for r in runtime_stats])) for key in runtime_stats[0]} if runtime_stats else {}
    outliers.close()
    np.savez_compressed(args.output_dir/'quality_queries.npz',rows=np.concatenate(raw_queries),
        columns=np.array(['frame','split_0_random_1_bands','query_id','u','v','truth_z',
                          'gaussian_z','gaussian_valid','nearest6_z','nearest6_valid','class_id']))
    out=args.output_dir/'results.json';out.write_text(json.dumps(result,indent=2));print('SUMMARY',json.dumps({k:v for k,v in result.items() if k not in ['per_frame','random_holdout_class_errors','quality_common_with_nearest6']}),flush=True)

if __name__=='__main__':main()
