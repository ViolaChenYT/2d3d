"""Separate initialization and refinement on 0040243-7B."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
import fft4_loss_ablation as ab
from prepare_benchmark import ep, inputs, ROOT, DATA, BASE

CASE='0040243-7B'
OUT=DATA/'diagnose_7b'
DEST=OUT/CASE
STARTS=['fft4','fft1','flat']
ARMS=['fft','full','no_edge']
DPI=160

def fit(args):
    torch.set_num_threads(args.threads)
    ref,vol,pose,scale=inputs(CASE)
    with np.load(ROOT/CASE/'avg_poses.npz') as z:
        poses=z['poses'].copy()
        scores=z['scores'].copy()
    assert len(poses)==4
    poses[:,3:]+=[100,100,0]
    np.testing.assert_allclose(poses[3],pose.as_6dof())
    flat=ab.bench.start_plane(ref.shape,pose,True)[0].permute(1,2,0).numpy()
    starts={f'fft{i}':ep.Pose.from_6dof(row) for i,row in enumerate(poses,1)}
    starts['flat']=ep.Pose.from_6dof([0,0,0,*((flat[0,0]+flat[-1,-1])/2)])
    np.testing.assert_array_equal(flat,ab.bench.start_plane(ref.shape,starts['flat'])[0].permute(1,2,0))
    config={k:getattr(args,k) for k in ab.DEFAULTS}
    for name in STARTS:
        for arm in ARMS:
            tag=name+'_'+arm
            pose=starts[name]
            meta=dict(config=config,weights=list(ab.coefficients(arm,args)),pose=pose.as_6dof().tolist(),
                      score=None if name=='flat' else float(scores[int(name[-1])-1]))
            path=DEST/f'{tag}.json'
            if not args.refit and path.exists() and (DEST/f'{tag}_coords.npy').exists() and json.loads(path.read_text())==meta:
                continue
            if name=='fft4' and config==ab.DEFAULTS:
                old=ab.OUT/CASE/arm
                saved=json.loads(old.with_suffix('.json').read_text())
                for k in ['weights','pose','config']:
                    assert saved[k]==meta[k]
                q=np.load(str(old)+'_coords.npy')
            else:
                q=ab.bench.fit(ref,vol,pose,scale,'rigid' if arm=='fft' else 'ours',args,False,
                               omit_data='edge' if arm=='no_edge' else None)
            ab.bench.save(DEST,tag,q,ref.shape,meta)
            print(tag,'saved',flush=True)

def options():
    p=argparse.ArgumentParser(description=__doc__)
    for key,val in ab.DEFAULTS.items():
        p.add_argument('--'+key,type=type(val),default=val)
    p.add_argument('--dpi',type=int,default=DPI)
    p.add_argument('--refit',action='store_true')
    return p.parse_args()


def probe():
    """One change at a time to the archived FFT4 rigid transform, without fitting."""
    import multisection as ms
    ref,vol,pose,_=inputs(CASE)
    p=pose.as_6dof()
    with np.load(ROOT/CASE/'avg_poses.npz') as z:
        raw=z['poses'].copy()
    raw[:,3:]+=[100,100,0]
    flat=np.array([0,0,0,549.5,349.5,100.])
    changes={f'fft{i}':v for i,v in enumerate(raw,1)}
    changes['flat']=flat
    for name,index in [('row',3),('col',4),('depth',5),('rotation',slice(0,3))]:
        v=p.copy()
        v[index]=flat[index]
        changes['reset_'+name]=v
    tissue=np.load(ms.OUT/'focus'/CASE/'masks.npz')['xenium']
    bottom=tissue.copy()
    bottom[:2*len(bottom)//3]=False
    rows=[]
    for name,vec in changes.items():
        g=ep.Pose.from_6dof(vec)
        q=ep.plane_coords(ref.shape,g.center,g.rotation.as_matrix())
        ct,valid=ep.sample_slice(vol,q)
        mask=ms.tissue_mask(ms.norm01(ct))&valid
        rows.append(dict(pose=name,**dict(zip(['rx','ry','rz','row','col','depth'],vec)),
                         dice=ms.masks(tissue,mask)['dice'],bottom_recall=mask[bottom].mean(),
                         bottom_in_bounds=valid[bottom].mean(),bottom_z=q[bottom,2].mean()))
    df=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT/'rigid.csv',index=False)
    print(df.round(4).to_string(index=False))

def score(args):
    """Compare the same image pixels and the same held-out cells across the nine maps."""
    import multisection as ms
    from types import SimpleNamespace
    ev=ms.ev
    tags=[n+'_'+a for n in STARTS for a in ARMS]
    rows=ev.evaluate(CASE,False,SimpleNamespace(methods=tags,bins=ev.BINS,radius=ev.RADIUS,
                                          targets=None),field_root=OUT)
    ref=np.load(ROOT/CASE/'channel1.npy')
    with np.load(ms.OUT/'focus'/CASE/'masks.npz') as z:
        tissue=z['xenium']
    with np.load(ms.OUT/'focus'/CASE/'expression.npz') as z:
        labels,ids=z['cluster'],z['cell_id']
    common=np.ones_like(tissue)
    bottom=tissue.copy()
    bottom[:2*len(bottom)//3]=False
    good=labels>=0
    _,vol,_,_=inputs(CASE)
    values={}
    for tag in tags:
        common &= np.load(DEST/f'{tag}_valid.npy')
        with np.load(DEST/f'{tag}_cells.npz') as z:
            np.testing.assert_array_equal(ids,z['cell_id'])
            good &= z['valid']
            values[tag]=ms.map_coordinates(vol,(z['rcd_tiff']-ev.OFFSET).T,order=1,
                                           output=np.float32,cval=np.nan)
    for row in rows:
        tag=row['method']
        name,arm=tag.split('_',1)
        ct=np.load(DEST/f'{tag}_ct.npy')
        q=np.load(DEST/f'{tag}_coords.npy')
        valid=np.load(DEST/f'{tag}_valid.npy')
        mask=ms.tissue_mask(ms.norm01(ct))&valid
        row.update(start=name,arm=arm,common_cells=good.sum(),common_pct=100*common.mean(),
                   bottom_pixels=bottom.sum(),bottom_recall=mask[bottom].mean(),
                   bottom_in_bounds=valid[bottom].mean(),bottom_z=q[bottom,2].mean(),
                   nmi=ev.nmi(ref[common],ct[common],ev.BINS),
                   nmi_tissue=ev.nmi(ref[common&tissue],ct[common&tissue],ev.BINS),
                   **ms.masks(tissue,mask),**ms.regularity(q),
                   **ms.coherence(labels[good],values[tag][good],ms.DEFAULTS['permutations'],ms.DEFAULTS['seed']))
    df=pd.DataFrame(rows)
    rigid=pd.read_csv(OUT/'rigid.csv').set_index('pose')
    for name in STARTS:
        cols=['dice','bottom_recall']
        np.testing.assert_allclose(df.set_index('method').loc[name+'_fft',cols].astype(float),
                                   rigid.loc[name,cols],atol=1.e-5)
    df.to_csv(OUT/'scores.csv',index=False)
    (OUT/'config.json').write_text(json.dumps({k:getattr(args,k) for k in ab.DEFAULTS},indent=2))
    print(df[['method','dice','bottom_recall','nmi','nmi_tissue','edge_f1','eta2','sdLogJ']].round(4))
    return df

def plot(df,dpi):
    from scipy.ndimage import binary_dilation
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from plot_multisection import INK, TEAL, CYAN
    edge=binary_dilation(np.load(DEST/'edges.npy'))
    halo=binary_dilation(edge)
    fig=Figure(figsize=(11,15))
    axes=fig.subplots(3,3)
    fig.subplots_adjust(top=.89,bottom=.064,left=.105,right=.99,hspace=.21,wspace=.025)
    fig.text(.04,.975,'0040243-7B    /    Does the starting plane explain the mismatch?',
             size=18,weight='bold',color=INK,va='top')
    fig.text(.04,.944,'Each column starts from one plane. Both refinements use the same seed and optimizer settings.',
             size=12,color=INK,va='top')
    rows=df.set_index('method')
    for j,(name,title) in enumerate(zip(STARTS,['FFT4  ·  original','FFT1  ·  highest score','Flat  ·  TIFF 500'])):
        for i,(arm,label) in enumerate(zip(ARMS,['Rigid plane','Full blend','0.30 MSE only'])):
            tag=name+'_'+arm
            ct=np.load(DEST/f'{tag}_ct.npy')
            valid=np.load(DEST/f'{tag}_valid.npy')
            rgb=np.repeat(np.clip((ct-38)/132,0,1)[...,None],3,axis=2)
            rgb[~valid]=[.34,.105,.225]
            rgb[halo]=[0,.066,.08]
            rgb[edge]=[.09,.94,1.]
            ax=axes[i,j]
            ax.imshow(rgb)
            ax.axis('off')
            if i==0:
                ax.text(.5,1.095,title,transform=ax.transAxes,weight='bold',color=INK,ha='center',fontsize=14)
            if j==0:
                ax.text(-.14,.5,label,transform=ax.transAxes,color=TEAL,rotation=90,
                        fontsize=14,ha='center',va='center',weight='bold')
            r=rows.loc[tag]
            ax.set_title(f'Dice {r.dice:.3f}   /   lower recall {r.bottom_recall:.1%}',color=INK,fontsize=11)
    fig.legend(handles=[Patch(color=c,label=n) for c,n in zip([CYAN,'#858585','#571b39'],
               ['Xenium channel 1 edges','Resampled microCT','Outside CT crop'])],
               loc='center',bbox_to_anchor=(.53,.035),frameon=False,ncol=3,fontsize=11)
    fig.text(.53,.011,'Lower recall measures how much Xenium foreground in the bottom third overlaps CT foreground.',
             ha='center',fontsize=10,color=INK)
    path=BASE/'figure/diagnose_7b.png'
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path,dpi=dpi,bbox_inches='tight',pad_inches=.2)

if __name__=='__main__':
    args=options()
    fit(args)
    probe()
    plot(score(args),args.dpi)
