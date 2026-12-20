"""Trace the 7B branch switch and test fixed-seed and overlap controls."""
import argparse,json
import numpy as np
import pandas as pd
import consistency as c
from consistency import ep, tp, torch
import multisection as ms

CASE='0040243-7B'
OUT=c.DATA/'trace_7b'
WEIGHT=ep.FFTConfig.dice_weight
THREADS=3
DPI=300

def run(a):
    torch.set_num_threads(a.threads)
    OUT.mkdir(exist_ok=True)
    z=np.load(c.OUT/'poses'/f'{CASE}.npz')
    cfg=json.loads(str(z['settings']))
    v,x,mask,_=tp.sp.sample(CASE,cfg['threshold'])
    pre=z['prefilter']
    poses={}
    for k in ['prefilter','fft1','fft2']:
        for j,p in enumerate(z[k],1):
            seed=j if k=='prefilter' else int(z[k+'_seed'][j-1])
            parent=0 if k=='prefilter' else int(z[k+'_parent'][j-1])
            poses[f'{k}_{j}']=(p,seed,parent,z[k+'_scores'][j-1])
    for key,n,w in [('first_only',1,0.),('mixed',len(pre),a.weight)]:
        fft=ep.FFTConfig(levels=2,diagonal=True,dice_weight=w,**{k:cfg[k] for k in
            ['beam','angle','min_overlap','depth','shift']})
        hits=ep.fft_search(v,cfg['threshold'],x,mask,[dict(pose6d=p) for p in pre[:n]],
                           cfg['step'],fft,level_start=1)
        h=hits[0]
        poses[key]=(h['pose6d'],h['seed_rank'],h['parent_rank'],h['score'])
    p=pre[0]
    q=z['fft2'][0]
    for key,ids in [('rotation',[0,1,2]),('center',[3,4,5]),('row',[3]),('depth',[5])]:
        test=p.copy()
        test[ids]=q[ids]
        poses[key]=(test,0,0,np.nan)
    vol=c.ct_volume()
    ref=np.load(c.ROOT/CASE/'channel1.npy')
    target=ms.ev.xenium_edges(ref,ms.ev.edge_params())
    tissue=target['mask']
    lower=tissue.copy()
    lower[:600]=False
    rows=[]
    for name,(values,seed,parent,score) in poses.items():
        pose=ep.Pose.from_6dof(values)
        pose.center[:]+=[100,100,0]
        field=ep.plane_coords(tissue.shape,pose.center,pose.rotation.as_matrix())
        ct,valid=ep.sample_slice(vol,field)
        if name=='fft2_1':
            np.testing.assert_allclose(ct,np.load(c.OUT/CASE/'fft2_ct.npy'),atol=1e-4)
        fg=ms.tissue_mask(ms.norm01(ct))&valid
        rows.append(dict(name=name,seed=seed,parent=parent,score=score,
                    dice=ms.masks(tissue,fg)['dice'],lower_pct=100*fg[lower].mean(),
                    lower_valid=100*valid[lower].mean(),lower_z=field[lower,2].mean(),
                    row=pose.center[0],col=pose.center[1],depth=pose.center[2],
                    tilt=np.degrees(np.arccos(np.clip(pose.rotation.as_matrix()[2,2],-1,1)))))
        np.savez(OUT/f'{name}.npz',ct=ct,valid=valid,pose=values)
    df=pd.DataFrame(rows).set_index('name')
    df.to_csv(OUT/'trace.csv')
    print(df.round(5).to_string(),flush=True)
    return df

def plot(dpi=DPI,weight=WEIGHT):
    from matplotlib.figure import Figure
    from scipy.ndimage import binary_dilation
    df=pd.read_csv(OUT/'trace.csv',index_col='name')
    edge=binary_dilation(np.load(c.OUT/CASE/'edges.npy'))
    fig=Figure(figsize=(10,4.55))
    axes=fig.subplots(1,4)
    fig.subplots_adjust(left=.01,right=.99,top=.89,bottom=.105,wspace=.02)
    for ax,key,title in zip(axes,['prefilter_1','fft2_1','first_only','mixed'],
                            ['Top prefilter','Selected rigid plane','Top seed only',f'{weight:.0%} Dice weight']):
        with np.load(OUT/f'{key}.npz') as z:
            rgb=np.repeat(np.clip((z['ct']-38)/132,0,1)[...,None],3,axis=2)
            rgb[~z['valid']]=[.34,.105,.225]
        rgb[binary_dilation(edge)]*=.38
        rgb[edge]=[.05,.92,.97]
        ax.imshow(rgb)
        ax.axhline(599.5,lw=1.15,color='#ffc461',ls='--')
        ax.set_title(title,color=c.INK,fontsize=11,weight='bold',pad=7)
        ax.text(.5,.965,f"Lower recall   {df.loc[key,'lower_pct']:.1f}%",transform=ax.transAxes,
                color='white',fontsize=10,ha='center',va='top',bbox=dict(fc='#102739',ec='none',alpha=.92))
        ax.set_axis_off()
    fig.text(.5,.032,'0040243-7B     •     Cyan = Xenium edges     •     Dashed line = start of lower third     •     Plum = outside CT',
             ha='center',fontsize=10,color=c.INK)
    c.save(fig,'diagnosis_7B',dpi)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weight',type=float,default=WEIGHT)
    p.add_argument('--threads',type=int,default=THREADS)
    p.add_argument('--dpi',type=int,default=DPI)
    a=p.parse_args()
    df=run(a)

    plot(a.dpi,a.weight)
