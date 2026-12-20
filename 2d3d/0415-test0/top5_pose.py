"""Silhouette top five followed by MIND-only FFT levels 1 and 2."""
import argparse
import json
import numpy as np
import torch
import search_planes as sp
from search_planes import ep

OUT=sp.DATA/'top5_pose'
FIG=sp.BASE/'figure/top5_pose'
REAL=['0040243-'+s for s in ['1A','3B','7B']]
SIMULATED=['nll0','nll1']+sp.QUERIES
CASES=SIMULATED+REAL
DEFAULTS=dict(threads=3,top_k=5,beam=4,depth=3,shift=4,angle=8.,min_overlap=.85,
              threshold=ep.DEFAULT_THRESHOLD,area_tol=ep.DEFAULT_AREA_TOL,spacing=sp.SPACING,small_spacing=2,normal_step_deg=10.)
DPI=240

def run(case,a,*,spacing_override=None,output=OUT):
    v,x,mask,_=sp.sample(case,a.threshold)
    step=(a.small_spacing if case in sp.QUERIES else
          int(np.ceil(np.linalg.norm(np.asarray(v.shape)-1)/ep.DEFAULT_SEARCH_GRID_SIZE))
          if case in sp.SYN+[sp.REAL] else a.spacing)
    if spacing_override is not None:
        step=spacing_override
    key=json.dumps(dict(**{k:getattr(a,k) for k in DEFAULTS},step=step,tilts=a.tilts),sort_keys=True)
    dest=output/(case+'.npz')
    if dest.exists() and not a.recompute:
        with np.load(dest) as old:
            if str(old['settings'])==key:
                return
    local=[sp.Rotation.from_euler("xy",(rx,ry),degrees=True).as_matrix()[:,2]
           for rx in a.tilts for ry in a.tilts]
    bank=np.vstack([local,ep.hemisphere_normals(a.normal_step_deg)])
    _,indices=np.unique(bank.round(10),axis=0,return_index=True)
    normals=bank[np.sort(indices)]
    shortlist=ep.initial_pose_candidates(v,x,reference_mask=mask,threshold=a.threshold,
                    spacing=step,normals=normals,area_tol=a.area_tol,top_k=a.top_k)
    assert len(shortlist)==a.top_k
    cfg=ep.FFTConfig(levels=2,beam=a.beam,depth=a.depth,shift=a.shift,angle=a.angle,
                     min_overlap=a.min_overlap,diagonal=True,dice_weight=0.)
    trace=[]
    ep.fft_search(v,a.threshold,x,mask,shortlist,step,cfg,level_start=1,trace=trace)
    assert [t['level'] for t in trace]==[1,2]
    data={'settings':key,'normals':normals,'prefilter':np.stack([h['pose6d'] for h in shortlist]),
          'prefilter_scores':np.array([h['score'] for h in shortlist])}
    ranks=np.arange(1,a.top_k+1)
    for stage in trace:
        tag='fft'+str(stage['level'])
        hits=stage['hits']
        data[tag]=np.stack([h['pose6d'] for h in hits])
        data[tag+'_scores']=np.array([h['score'] for h in hits])
        data[tag+'_parent']=np.array([h['parent_rank'] for h in hits])
        data[tag+'_seed']=np.array([h['seed_rank'] for h in hits])
        ranks=ranks[data[tag+'_parent']-1]
        np.testing.assert_array_equal(ranks,data[tag+'_seed'])
    output.mkdir(exist_ok=True,parents=True)
    np.savez(dest,**data)
    print(case,'prefilter',len(shortlist),'final seed',ranks[0],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',choices=CASES,default=CASES)
    for k,v in DEFAULTS.items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--tilts',nargs='+',type=float,default=sp.TILTS)
    p.add_argument('--recompute',action='store_true')
    p.add_argument('--dpi',type=int,default=DPI)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    for c in a.cases:
        run(c,a)
    if set(a.cases)==set(CASES):
        publish(a)

def selected(case):
    with np.load(OUT/(case+'.npz')) as z:
        for tag in ['prefilter','fft2']:
            assert np.all(np.diff(z[tag+'_scores'])<=0)
            yield dict(zip(('rx','ry','rz','row','col','depth'),z[tag][0]))

def simulated_results(a):
    import evaluate_planes as ev
    import pandas as pd
    from matplotlib.figure import Figure
    fig=Figure(figsize=(16,34),layout='constrained')
    axes=fig.subplots(7,3,gridspec_kw={'height_ratios':[.45,.45,1,1,1,1,1]})
    records=[]
    for case,panels in zip(SIMULATED,axes):
        volume,query,_,truth=sp.sample(case,a.threshold)
        poses=list(selected(case))
        ev.simulated(case,poses,a.threshold)
        if case in sp.QUERIES:
            # The benchmark volume is source[::6, ::6, ::6]. Keep both end pixels.
            volume=sp.volume(sp.REAL)
            shape=tuple(6*(size-1)+1 for size in query.shape)
            target=ep.plane_coords(shape,6*truth.center,truth.rotation.as_matrix())
            query,_=ep.sample_slice(volume,target)
        lo,hi=np.percentile(query[query>0],[1,99.8])
        style=dict(cmap='gray',vmin=lo,vmax=hi,interpolation='none')
        panels[0].imshow(query,**style)
        reference='Ground truth · native CT' if case in sp.QUERIES else 'Original simulated microCT'
        panels[0].set_title(f'{case}   |   {reference}',fontsize=16)
        unit='reduced' if case in sp.QUERIES else 'source'
        for panel,stage,pose in zip(panels[1:],['Prefilter','After FFT'],poses):
            plane=ep.Pose.from_6dof([pose[key] for key in ev.COLUMNS])
            scale=6 if case in sp.QUERIES else 1
            coords=ep.plane_coords(query.shape,scale*plane.center,plane.rotation.as_matrix())
            ct,_=ep.sample_slice(volume,coords)
            panel.imshow(ct,**style)
            err,rot,iou=(float(pose[k]) for k in ('mean_vox','rotation_deg','iou'))
            records.append([case,unit,stage,err,rot,iou])
            panel.set_title(f'{stage}   |   Rank 1\n{err:.2f} {unit} vox   ·   {rot:.2f}°   ·   IoU {iou:.3f}',
                            fontsize=14)
        for panel in panels:
            panel.axis('off')
    fig.suptitle('Initial pose estimation on seven simulated microCT sections',fontsize=23,weight='bold')
    fig.supxlabel('Q1–Q5 show native-resolution reslices. Metrics use the original search grids.',fontsize=14)
    FIG.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']:
        fig.savefig(FIG/f'simulated_sections.{ext}',dpi=a.dpi)
    metrics=pd.DataFrame(records,columns=['Slide','Voxel','Stage','Mean 3D error','Rotation (deg)','IoU'])
    assert len(metrics)==14 and np.isfinite(metrics.iloc[:,3:].values).all()
    metrics.to_csv(OUT/'simulation_metrics.csv',index=False)
    return metrics

def table(metrics):
    data=metrics.pivot(index='Slide',columns='Stage',values='Mean 3D error').loc[SIMULATED,['Prefilter','After FFT']]
    data.loc['Q1–Q5 mean']=data.loc[sp.QUERIES].mean()
    data.insert(0,'Voxel',['source','source']+['reduced']*6)
    data.to_csv(OUT/'errors.csv')
    tex=[r'% Requires \usepackage{booktabs}',r'\begin{table}[t]',r'\centering',
         r'\caption{Mean 3D distance to the ground-truth rigid plane over all slide pixels. '
         r'nll0 and nll1 use source voxels. Q1--Q5 use reduced voxels (six source voxels per reduced voxel).}',
         r'\label{tab:top5-pose}',r'\begin{tabular}{llrr}',r'\toprule',
         r'Slide & Voxel unit & Prefilter & After FFT \\',r'\midrule']
    for name,(unit,x,y) in data.iterrows():
        if name in ('Q1','Q1–Q5 mean'):
            tex.append(r'\midrule')
        tex.append(' & '.join([name.replace('–','--'),unit,f'{x:.3f}',f'{y:.3f}'])+r' \\')
    tex.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    (OUT/'errors.tex').write_text('\n'.join(tex)+'\n')
    print(data.to_string(float_format=lambda x:f'{x:.3f}'),flush=True)

def figure(a):
    import evaluate_planes as ev
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.ndimage import binary_dilation
    fig=Figure(figsize=(10,6.4))
    axes=fig.subplots(1,3,squeeze=False)
    fig.subplots_adjust(left=.073,right=.985,top=.91,bottom=.19,wspace=.025,hspace=.035)
    average,vol,_,_=ev.inputs(sp.REAL)
    ink='#162e43'
    labels=['Xenium average','After prefilter','After FFT']
    for j,label in enumerate(labels):
        axes[0,j].set_title(label,pad=10,fontsize=14,color=ink,weight='bold')
    errors=[]
    for i,c in enumerate([sp.REAL]):
        x=average
        ax=axes[i,0]
        ax.imshow(np.clip(x/np.percentile(x,99.8),0,1)**.6,cmap='gray',vmin=0,vmax=1)
        ax.text(-.105,.5,c[-2:],color=ink,fontsize=16,weight='bold',transform=ax.transAxes,
                ha='center',va='center')
        edge=binary_dilation(np.load(ev.ms.ab.OUT/c/'edges.npy'))
        halo=binary_dilation(edge)
        for j,row in enumerate(selected(c),1):
            q=ev.coords(row,x.shape,True)
            ct,ok=ep.sample_slice(vol,q)
            rgb=np.repeat(np.clip((ct-38)/132,0,1)[...,None],3,axis=2)
            rgb[~ok]=[.34,.105,.225]
            rgb[halo]=[0,.066,.08]
            rgb[edge]=[.09,.94,1.]
            axes[i,j].imshow(rgb)
            if c==sp.REAL:
                p,b=ev.crop_manual_errors(q[:,50:-50]-np.float32([100,100,0]),individual=True)
                errors.append((p.mean(),b.mean()))
        for ax in axes[i]:
            ax.axis('off')
    fig.legend(handles=[Line2D([],[],color='#0ce3ef',lw=2.4,label='Xenium channel 1 edges'),
                        Patch(color='#888',label='Resampled microCT'),
                        Patch(color='#571b39',label='Outside CT crop')],
               loc='lower center',bbox_to_anchor=(.53,.095),ncol=3,frameon=False,fontsize=11)
    (p0,c0),(p1,c1)=errors
    fig.text(.53,.065,'3B   |   Mean projected error in pixels, prefilter to FFT',ha='center',color=ink,weight='bold',fontsize=10.5)
    fig.text(.53,.027,f'Points   {p0:.1f} → {p1:.1f}           Curves   {c0:.1f} → {c1:.1f}',ha='center',color=ink,fontsize=11)
    FIG.mkdir(exist_ok=True,parents=True)
    for ext in ['png','pdf']:
        fig.savefig(FIG/('real_sections.'+ext),dpi=a.dpi,bbox_inches='tight',pad_inches=.12)

def error_maps(a):
    """Compare the two rank-one planes against the known Q poses."""
    import evaluate_planes as ev
    from matplotlib.figure import Figure
    from matplotlib.colors import Normalize

    errors=[]
    for case in sp.QUERIES:
        _,query,mask,truth=sp.sample(case,a.threshold)
        target=ep.plane_coords(query.shape,truth.center,truth.rotation.as_matrix())
        distances=[np.linalg.norm(ev.coords(row,query.shape)-target,axis=-1)
                   for row in selected(case)]
        errors.append((mask,distances))
    scale=Normalize(0,max(d[m].max() for m,pair in errors for d in pair))
    fig=Figure(figsize=(14,6.7),layout='constrained')
    axes=fig.subplots(2,len(errors))
    for col,(case,(mask,pair)) in enumerate(zip(sp.QUERIES,errors)):
        for row,d in enumerate(pair):
            ax=axes[row,col]
            im=ax.imshow(np.ma.masked_where(~mask,d),cmap='magma',norm=scale)
            ax.set_facecolor('#eef1f4')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f'{case}    {d[mask].mean():.2f} vox',fontsize=14)
    axes[0,0].set_ylabel('Prefilter',fontsize=15,weight='bold')
    axes[1,0].set_ylabel('After FFT',fontsize=15,weight='bold')
    fig.suptitle('3D position error on simulated tissue',fontsize=19,weight='bold')
    fig.colorbar(im,ax=axes,label='Distance to ground truth (reduced voxels)',shrink=.9)
    fig.supxlabel('Labels show mean error inside the input tissue mask. Gray indicates background.',fontsize=12)
    for ext in ['png','pdf']:
        fig.savefig(FIG/f'tissue_error.{ext}',dpi=a.dpi)


def publish(a):
    table(simulated_results(a))
    error_maps(a)
    figure(a)

if __name__=='__main__':
    main()
