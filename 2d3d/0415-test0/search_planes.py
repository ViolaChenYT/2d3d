"""Run matched global rigid pose searches. No evaluation labels are read here."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from prepare_benchmark import BASE, DATA, ROOT, RAW, REAL, ep, volume, SPACING

OUT=DATA/'global_pose'
KNOWN=[(.24,0,0,0),(.36,-18,0,14),(.49,12,-10,-21),(.63,0,18,32),(.77,-9,14,-36)]
QUERIES=[f'Q{i}' for i in range(1,6)]
SYN=['rigid','nll0','nll1']
SECTIONS=['0040243-'+s for s in ('7B','3B','6B','1A','2A','3A','5B')]
CASES=SECTIONS[:2]+QUERIES+SYN+SECTIONS[2:]
TILTS=(-27.,-18.,-9.,0.,9.,18.,27.)
DEFAULTS=dict(threads=3,spacing=SPACING,small_spacing=2,threshold=ep.DEFAULT_THRESHOLD,
              top_k=ep.DEFAULT_TOP_K,levels=3,angle=8.,shift=8,depth=3,beam=4,
              dice_weight=0.,mixed_weight=ep.FFTConfig.dice_weight,area_tol=ep.DEFAULT_AREA_TOL,min_overlap=.85)
STAGES=['pre','seed','wide']
BANKS=['base','more']
def stages(case,bank):
    if case in QUERIES:
        return ['pre','seed']
    return STAGES+(['axial','mixed'] if bank=='more' else [])

def sample(case,threshold=ep.DEFAULT_THRESHOLD):
    truth=None
    if case in QUERIES:
        v=np.ascontiguousarray(volume(REAL)[::6,::6,::6],dtype='f')
        z,x,y,r=KNOWN[QUERIES.index(case)]
        mid=(np.array(v.shape)-1)/2
        mid[2]=z*(v.shape[2]-1)
        truth=ep.Pose(mid,Rotation.from_euler('xy',(x,y),degrees=True)*Rotation.from_euler('z',r,degrees=True))
        ref,_=ep.sample_slice(v,ep.plane_coords((180,176),truth.center,truth.rotation.as_matrix()))
    elif case in SYN:
        v=volume('nll0')
        if case=='rigid':
            truth=ep.Pose(np.array([146.,462.,235.]),Rotation.from_euler('xyz',[7,-11,5],degrees=True))
            ref=ep.sample_volume_at_pose(v,truth,(300,900))
        else:
            ref=np.load(DATA/f'sample_nll_{case[-1]}.npy')
    else:
        v=volume(case)
        ref=np.load(RAW/f'{case}-avg-rough-aligned-z500.npy')[100:1000,250:750].copy()
        with np.load(ROOT/case/'avg_poses.npz') as z:
            return v,ref,z['mask'],None
    return v,ref,ep.section_mask(ref,threshold),truth

def path(case,stage,bank):
    return OUT/case/(('zero_' if case in QUERIES else '')+f'{stage}_{bank}.npz')

def run(case,a):
    v,x,mask,_=sample(case,a.threshold)
    step=(a.small_spacing if case in QUERIES else
          max(1,int(np.ceil(np.linalg.norm(np.array(v.shape)-1)/ep.DEFAULT_SEARCH_GRID_SIZE)))
          if case in SYN+[REAL] else a.spacing)
    for bank in a.banks:
        tilts=ep.DEFAULT_TILTS if bank=='base' else tuple(a.tilts)
        main_cfg=dict(levels=a.levels,angle=a.angle,shift=a.shift,depth=a.depth,beam=a.beam,
                 dice_weight=a.dice_weight,tilts=tilts,min_overlap=a.min_overlap,
                 diagonal=bank=='more' and not a.axial_only)
        for stage in stages(case,bank):
            if a.controls_only and stage not in ['pre','axial','mixed']:
                continue
            cfg=main_cfg.copy()
            if stage=='axial':
                cfg['diagonal']=False
            if stage=='mixed':
                cfg['dice_weight']=a.mixed_weight
            file=path(case,stage,bank)
            key=json.dumps(dict(step=step,threshold=a.threshold,area_tol=a.area_tol,top_k=a.top_k,
                                threads=a.threads,fft=cfg,stage=stage),sort_keys=True)
            if case in QUERIES:
                key=json.dumps(dict(**json.loads(key),padding='zero'),sort_keys=True)
            if not a.recompute and file.exists():
                with np.load(file) as z:
                    if str(z['config'])==key:
                        if stage=='pre':
                            seeds=[dict(pose6d=p) for p in z['poses']]
                        continue
            t=perf_counter()
            if stage=='pre':
                seeds=hits=ep.initial_pose_candidates(v,x,reference_mask=mask,threshold=a.threshold,
                            spacing=step,tilts=tilts,area_tol=a.area_tol,top_k=a.top_k)
            else:
                hits=ep.fft_search(v,a.threshold,x,mask,[] if stage=='wide' else seeds,step,
                                   ep.FFTConfig(wide=stage=='wide',**cfg))
            seconds=perf_counter()-t
            file.parent.mkdir(exist_ok=True,parents=True)
            np.savez(file,config=key,seconds=seconds,poses=[h['pose6d'] for h in hits],
                     scores=[h['score'] for h in hits],ious=[h.get('iou',h['score']) for h in hits],
                     seeds=[h.get('seed_rank',0) for h in hits])
            print(case,bank,stage,'spacing',step,len(hits),'hits',round(seconds,2),'sec',flush=True)

def options():
    p=argparse.ArgumentParser(description=__doc__)
    for k,v in DEFAULTS.items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--cases',nargs='+',choices=CASES,default=CASES)
    p.add_argument('--banks',nargs='+',choices=BANKS,default=BANKS)
    p.add_argument('--tilts',nargs='+',type=float,default=TILTS)
    p.add_argument('--controls-only',action='store_true')
    p.add_argument('--axial-only',action='store_true')
    p.add_argument('--recompute',action='store_true')
    return p.parse_args()

if __name__=='__main__':
    args=options()
    torch.set_num_threads(args.threads)
    for c in args.cases:
        run(c,args)
