"""Score rigid pose archives only after retrieval. All errors are post hoc."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
import search_planes as sp
import multisection as ms
from prepare_benchmark import ep, inputs
from plot_fft4_stages import crop_manual_errors

ev=ms.ev
THREADS=2
COLUMNS=['rx','ry','rz','row','col','depth']
LABEL={'pre_base':'Prefilter 9','pre_more':'Prefilter 49','seed_base':'Seeded FFT · base',
       'axial_more':'Seeded FFT · 49 axial','seed_more':'Seeded FFT · expanded','mixed_more':'Seeded FFT · + Dice','wide_base':'Wide FFT · base',
       'wide_more':'Wide FFT · expanded','fft4':'Original FFT4','flat':'Flat z500'}

def read(case):
    entries=[]
    for bank in sp.BANKS:
        seconds=0.
        for stage in sp.stages(case,bank):
            with np.load(sp.path(case,stage,bank)) as z:
                cfg=json.loads(str(z['config']))
                if case in sp.QUERIES:
                    assert cfg['padding']=='zero'
                if stage=='pre':
                    seconds=float(z['seconds'])
                poses=z['poses']
                assert np.isfinite(poses).all() and np.all(np.diff(z['scores'])<=0)
                if case in sp.SECTIONS and stage=='wide' and bank=='base':
                    with np.load(sp.ROOT/case/'avg_poses.npz') as archive:
                        np.testing.assert_allclose(poses,archive['poses'],atol=1e-6)
                for rank,p in enumerate(poses,1):
                    entries.append(dict(case=case,method=stage+'_'+bank,rank=rank,seed=int(z['seeds'][rank-1]),
                        score=z['scores'][rank-1],search_iou=z['ious'][rank-1],step=cfg['step'],
                        stage_seconds=float(z['seconds']),total_seconds=float(z['seconds'])+(seconds if stage not in ['wide','pre'] else 0.),
                        **dict(zip(COLUMNS,p))))
    if case in sp.SECTIONS:
        entries.append(dict(case=case,method='flat',rank=1,seed=0,**dict(zip(COLUMNS,[0,0,0,449.5,249.5,100]))))
    return entries

def coords(r,shape,real=False):
    p=ep.Pose.from_6dof([r[k] for k in COLUMNS])
    if real:
        p.center[:]+=[100,100,0]
    return ep.plane_coords(shape,p.center,p.rotation.as_matrix())

def simulated(case,rows,threshold):
    v,x,m,t=sp.sample(case,threshold)
    if t is None:
        gt=np.load(sp.DATA/f'sample_nll_{case[-1]}_gt_base_coords.npy')
        a,b=(gt[-1,0]-gt[0,0])/(len(gt)-1),(gt[0,-1]-gt[0,0])/(gt.shape[1]-1)
        t=ep.Pose(gt.mean((0,1),dtype=float),Rotation.from_matrix(np.column_stack([a,b,np.cross(a,b)])))
    else:
        gt=ep.plane_coords(x.shape,t.center,t.rotation.as_matrix())
    n=t.rotation.as_matrix()[:,2]
    for r in rows:
        q=coords(r,x.shape)
        pose=ep.Pose.from_6dof([r[k] for k in COLUMNS])
        shift=pose.center-t.center
        d=np.linalg.norm(q-gt,axis=2)
        ct,valid=ep.sample_slice(v,q)
        mask=ep.section_mask(ct,threshold)&valid
        r.update(center_vox=np.linalg.norm(shift),depth_vox=abs(shift[2]),offset_vox=abs(shift@n),
                 normal_deg=np.degrees(np.arccos(np.clip(abs(n@pose.rotation.as_matrix()[:,2]),0,1))),
                 rotation_deg=np.degrees((t.rotation.inv()*pose.rotation).magnitude()),
                 mean_vox=d.mean(),median_vox=np.median(d),p95_vox=np.percentile(d,95),max_vox=d.max(),
                 dice=ms.masks(m,mask)['dice'],iou=ms.masks(m,mask)['iou'])

def real(case,rows,vol,*,out=sp.OUT):
    ref=np.load(sp.ROOT/case/'channel1.npy')
    edge=np.load(ms.ab.OUT/case/'edges.npy')
    with np.load(ms.OUT/'focus'/case/'masks.npz') as z:
        tissue=z['xenium']
    lower=tissue.copy()
    lower[:2*len(tissue)//3]=False
    common=np.ones_like(tissue)
    top=[]
    for r in rows:
        q=coords(r,ref.shape,True)
        ct,valid=ep.sample_slice(vol,q)
        mask=ms.tissue_mask(ms.norm01(ct))&valid
        r.update(**ms.masks(tissue,mask),coverage=100*valid[tissue].mean(),
                 lower_recall=mask[lower].mean() if lower.any() else np.nan)
        if case==sp.REAL:
            points,curves=crop_manual_errors(q[:,50:-50]-np.float32([100,100,0]),individual=True)
            r.update(point_mean=points.mean(),curve_mean=curves.mean(),point_med=np.median(points),
                     curve_med=np.median(curves),balanced_px=.5*(points.mean()+curves.mean()),
                     **{f'P{i+1}':p for i,p in enumerate(points)},**{f'C{i+1}':c for i,c in enumerate(curves)})
        if r['rank']==1 or (r['method']=='wide_base' and r['rank']==4):
            common &= valid
            top.append((r,ct,valid))
            tag='fft4' if r['rank']==4 else r['method']
            np.save(out/case/f'{tag}_coords.npy',q)
            np.save(out/case/f'{tag}_ct.npy',ct)
            np.save(out/case/f'{tag}_valid.npy',valid)
    for row,ct,valid in top:
        row.update(nmi=ev.nmi(ref[common],ct[common],ev.BINS),common_pct=100*common.mean(),
                   tissue_nmi=ev.nmi(ref[common&tissue],ct[common&tissue],ev.BINS),
                   edge_f1=ev.edge_f1(edge,ct,valid,ev.RADIUS))

def run(cases,threads=THREADS):
    torch.set_num_threads(threads)
    vol=None
    for case in cases:
        rows=read(case)
        if case in sp.SECTIONS:
            if vol is None:
                _,vol,_,_=inputs(case)
            real(case,rows,vol)
        else:
            with np.load(sp.path(case,'pre','base')) as z:
                threshold=json.loads(str(z['config']))['threshold']
            simulated(case,rows,threshold)
        frame=pd.DataFrame(rows)
        frame.to_csv(sp.OUT/case/'scores.csv',index=False)
        print(case,frame.loc[frame['rank']==1,['method','dice']+(['mean_vox'] if case not in sp.SECTIONS else
               ['edge_f1','tissue_nmi']+(['balanced_px'] if case==sp.REAL else []))].round(4).to_string(index=False),flush=True)

def tables():
    all_rows=pd.concat([pd.read_csv(sp.OUT/c/'scores.csv') for c in sp.CASES],ignore_index=True)
    top=all_rows[all_rows['rank']==1].copy()
    fourth=all_rows[(all_rows.method=='wide_base')&(all_rows['rank']==4)&all_rows.case.isin(sp.SECTIONS)].copy()
    fourth['method']='fft4'
    real=pd.concat([top[top.case.isin(sp.SECTIONS)],fourth],ignore_index=True)
    assert len(real)==len(sp.SECTIONS)*len(LABEL) and not real.duplicated(['case','method']).any()
    sim=top[~top.case.isin(sp.SECTIONS)].copy()
    old=pd.read_csv(ms.OUT/'focus.csv')
    np.testing.assert_allclose(fourth.set_index('case').dice.sort_index(),old[old.method=='fft'].set_index('case').dice.sort_index(),atol=1e-5)
    for name,df in [('candidates',all_rows),('simulation',sim),('real',real)]:
        df.to_csv(sp.OUT/f'{name}.csv',index=False)
    return all_rows,sim,real

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',choices=sp.CASES,default=sp.CASES)
    p.add_argument('--threads',type=int,default=THREADS)
    a=p.parse_args()
    run(a.cases,a.threads)
    if set(a.cases)==set(sp.CASES):
        tables()
