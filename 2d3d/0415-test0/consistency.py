"""Matched full-resolution registration across both Xenium series."""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import torch
import top5_pose as tp
from prepare_benchmark import DATA, BASE, ROOT, RAW, ep, cases, SIM
import run_benchmark as bench

OUT=DATA/'consistency'
FIG=BASE/'figure/consistency'
CASES=[c for c in cases() if c not in SIM]
DEFAULTS=dict(tp.DEFAULTS,spacing=12,steps=bench.STEPS,lr=bench.LR,seed=bench.SEED,
              edge=bench.EDGE,jac=bench.JAC,bend=bench.BEND,stride=bench.STRIDE,workers=3,dpi=300,bins=64,radius=5,permutations=99)

def search(case,a):
    torch.set_num_threads(a.threads)
    tp.run(case,a,spacing_override=a.spacing,output=OUT/'poses')

def affine_plane():
    # The input already carries the rough affine to TIFF 500.
    return ep.Pose.from_6dof([0.,0.,0.,549.5,349.5,100.])

STAGES=['affine','fft2','refined']
def image(case):
    return np.load(RAW/f'{case}-avg-rough-aligned-z500.npy')[100:1000,200:800].copy()

def ct_volume():
    from prepare_xenium_train_input import load_volume_crop, DEFAULT_VOLUME_PATH
    return load_volume_crop(DEFAULT_VOLUME_PATH,0,slice(0,1013),slice(150,850),slice(400,700))

def fit(case,a,*,output=OUT,stages=STAGES):
    torch.set_num_threads(a.threads)
    dest=output/case
    with np.load(output/'poses'/f'{case}.npz') as z:
        settings=json.loads(str(z['settings']))
        assert all(settings[k]==getattr(a,k) for k in tp.DEFAULTS if k!='threads')
        assert settings['tilts']==list(a.tilts)
        poses={'affine':affine_plane()}
        for key in ['fft2']:
            assert np.all(np.diff(z[key+'_scores'])<=0)
            pose=ep.Pose.from_6dof(z[key][0])
            pose.center[:]+=[100,100,0]
            poses[key]=pose
    ref=image(case)
    vol=None
    for key in stages:
        pose=poses.get(key,poses['fft2'])
        meta=dict(search=settings,pose=pose.as_6dof().tolist(),
                  config={k:getattr(a,k) for k in ('seed','lr','steps','edge','jac','bend','stride','threads')})
        file=dest/f'{key}.json'
        if not a.recompute and file.exists() and json.loads(file.read_text())==meta and (dest/f'{key}_coords.npy').exists():
            continue
        if key=='refined':
            vol=ct_volume()
            q=bench.fit(ref,vol,pose,np.array([900,500,300]),'ours',a,False)
        else:
            q=ep.plane_coords(ref.shape,pose.center,pose.rotation.as_matrix())
        bench.save(dest,key,q,ref.shape,meta)
    print(case,'fitted',flush=True)

def score(case,a):
    import multisection as ms
    from multisection import ev
    from scipy.ndimage import map_coordinates
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(a.threads)
    folder=OUT/case
    vol=ct_volume()
    ref=np.load(ROOT/case/'channel1.npy')
    target=ev.xenium_edges(ref,ev.edge_params())
    tissue=target['mask']
    np.save(folder/'edges.npy',target['edges'])
    ids,rc=ev.cells(case)
    with np.load(ms.OUT/'screen'/case/'expression.npz') as z:
        np.testing.assert_array_equal(ids,z['cell_id'])
        labels=z['cluster']
    good=labels>=0
    common=np.ones_like(tissue)
    values={}
    rows=[]
    with np.load(OUT/'poses'/f'{case}.npz') as z:
        seed=int(z['fft2_seed'][0])
        np.testing.assert_array_equal(z['fft2_seed'],z['fft1_seed'][z['fft2_parent']-1])
        assert len(z['prefilter'])==a.top_k
        assert json.loads(str(z['settings']))['step']==a.spacing
        for k in STAGES:
            meta=json.loads((folder/f'{k}.json').read_text())
            stage='fft2' if k=='refined' else k
            p=affine_plane()
            if k!='affine':
                p=ep.Pose.from_6dof(z[stage][0])
                p.center[:]+=[100,100,0]
            np.testing.assert_allclose(meta['pose'],p.as_6dof())
            assert all(v==getattr(a,t) for t,v in meta['config'].items() if t!='threads')
            assert meta['search']==json.loads(str(z['settings']))
            q=np.load(folder/f'{k}_coords.npy')
            assert q.shape==(*ref.shape,3) and np.isfinite(q).all()
            ct,valid=ep.sample_slice(vol,q)
            common &= valid
            np.save(folder/f'{k}_ct.npy',ct)
            np.save(folder/f'{k}_valid.npy',valid)
            xyz=ev.interpolate(q,rc)
            values[k]=map_coordinates(vol,xyz.T,order=1,cval=np.nan)
            good &= np.isfinite(values[k])
            np.savez(folder/f'{k}_cells.npz',cell_id=ids.astype(str),rcd_tiff=xyz+ev.OFFSET,
                     valid=np.isfinite(values[k]))
            mask=ms.tissue_mask(ms.norm01(ct))&valid
            lower=tissue.copy()
            lower[:2*len(lower)//3]=False
            row=dict(case=case,series=case.split('-')[0],stage=k,fft_seed_rank=seed,
                     coverage=100*valid[tissue].mean(),lower_recall=100*mask[lower].mean() if lower.any() else np.nan,
                     edge_f1=ev.edge_f1(target['edges'],ct,valid,a.radius),**ms.masks(tissue,mask),**ev.geometry(q))
            row.update(ms.regularity(q))
            rows.append(row)
    assert good.sum()>8 and (common&tissue).any()
    with threadpool_limits(limits=1):
        for row in rows:
            k=row['stage']
            ct=np.load(folder/f'{k}_ct.npy')
            row.update(nmi=ev.nmi(ref[common],ct[common],a.bins),
                       nmi_tissue=ev.nmi(ref[common&tissue],ct[common&tissue],a.bins),
                       common_cells=good.sum(),common_tissue_pct=100*common[tissue].mean(),
                       **ms.coherence(labels[good],values[k][good],a.permutations,a.seed))
    print(case,'scored',flush=True)
    return rows

INK='#183348'
COLORS=['#90622D','#4167A3','#007B6C']
NAMES=['Rough affine','Rigid plane','Refined']
METRICS={'dice':'Dice','nmi':'NMI','nmi_tissue':'Tissue NMI','eta2':'Gene η²','edge_f1':'Edge F1',
         'coverage':'Coverage %','sdLogJ':'sdLogJ','below_half_pct':'Compressed %','fold_pct':'Fold %','bend':'Bend × 10⁴'}

def results():
    import pandas as pd
    df=pd.read_csv(OUT/'metrics.csv',dtype={'series':str})
    assert len(df)==90 and set(df.case)==set(CASES) and set(df.stage)==set(STAGES)
    assert not df.duplicated(['case','stage']).any()
    assert df.groupby('case')[['common_cells','common_tissue_pct']].nunique().eq(1).all().all()
    assert np.isfinite(df[list(METRICS)]).all().all()
    np.testing.assert_allclose(df.iou,df.dice/(2-df.dice))
    return df

def tables(df):
    import pandas as pd
    x=df.copy()
    x['bend']*=1e4
    x=x.rename(columns=METRICS)
    cols=list(METRICS.values())
    means=x.groupby('stage')[cols].mean().loc[STAGES]
    means.index=NAMES
    means=means.rename_axis('Stage').reset_index()
    final=x[x.stage=='refined']
    by=final.groupby('series')[cols].mean()
    by.loc['All sections']=final[cols].mean()
    by=by.rename_axis('Series').reset_index()
    per=final.set_index('case')[cols].copy()
    per.insert(1,'Δ Dice',per.Dice-x[x.stage=='fft2'].set_index('case').Dice)
    return {'stages30':means.iloc[:,:7],'quality30':by[['Series','Dice','Tissue NMI','Gene η²','sdLogJ',
        'Compressed %','Fold %','Bend × 10⁴']],'sections30':per.drop(columns=['Edge F1','NMI']).rename_axis('Section').reset_index()}

def save(fig,name,dpi):
    import matplotlib as mpl
    FIG.mkdir(parents=True,exist_ok=True)
    with mpl.rc_context({'pdf.fonttype':42,'ps.fonttype':42}):
        for ext in ('pdf','png'):
            fig.savefig(FIG/f'{name}.{ext}',dpi=dpi,bbox_inches='tight',pad_inches=.09,facecolor='white')

def distributions(df,dpi):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator,FormatStrFormatter
    fig=Figure(figsize=(12,3.65))
    axes=fig.subplots(1,4)
    fig.subplots_adjust(left=.05,right=.999,top=.80,bottom=.24,wspace=.36)
    for ax,k,title in zip(axes,['dice','nmi','nmi_tissue','eta2'],
                          ['(a)  Foreground Dice','(b)  Whole-image NMI','(c)  Tissue NMI','(d)  Gene coherence η²']):
        values=df.pivot(index='case',columns='stage',values=k)[STAGES].values
        pos=np.arange(3)
        offsets=np.random.default_rng(42).permutation(np.linspace(-.13,.13,len(values)))
        for shift,row in zip(offsets,values):
            ax.plot(pos+shift,row,lw=.65,color='#BDC8D0',alpha=.6,zorder=1)
        for j,color in enumerate(COLORS):
            v=values[:,j]
            ax.scatter(j+offsets,v,color=color,s=10,alpha=.72,linewidths=0,zorder=2)
            ax.plot([j-.21,j+.21],[v.mean()]*2,color=INK,lw=2.4,zorder=3)
            ax.text(j,1.025,f'{v.mean():.{4 if "nmi" in k else 3}f}',color=color,fontsize=10,
                    ha='center',weight='bold',transform=ax.get_xaxis_transform())
        ax.set_title(title,color=INK,fontsize=11.2,weight='bold',pad=25)
        ax.set_xticks(pos,['Rough\naffine','Rigid\nplane','Refined'])
        for label,color in zip(ax.get_xticklabels(),COLORS):
            label.set_color(color)
            label.set_weight('bold')
        ax.set_xlim(-.42,2.42)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f' if 'nmi' in k else '%.2f'))
        ax.tick_params(length=0,pad=4,labelsize=9)
        ax.tick_params(axis='y',labelcolor='#486072')
        ax.grid(axis='y',color='#E3E9EE',lw=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(.5,.023,'Lines connect sections across stages. Dark bars show means.',ha='center',color=INK,fontsize=9.5)
    save(fig,'stages',dpi)

def profiles(df,dpi):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    fig=Figure(figsize=(11.4,7.6))
    axes=fig.subplots(1,5,sharey=True)
    fig.subplots_adjust(left=.103,right=.99,top=.925,bottom=.108,wspace=.22)
    y=np.arange(len(CASES))+(np.arange(len(CASES))>=15)
    for ax,k,title in zip(axes,['dice','nmi_tissue','eta2','sdLogJ','below_half_pct'],
                          ['Dice ↑','Tissue NMI ↑','Gene η² ↑','sdLogJ ↓','Compressed (%) ↓']):
        v=df.pivot(index='case',columns='stage',values=k).loc[CASES]
        ax.set_title(title,weight='bold',color=INK,fontsize=11,pad=10)
        ax.axhspan(15.45,30.55,color='#f0f5f8',zorder=-2)
        ax.set_ylim(30.6,-.6)
        ax.set_yticks(y,CASES)
        ax.tick_params(length=0,labelsize=8.6,labelcolor=INK,pad=4)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',lw=.6,color='#dbe3e8')
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        if k in ['sdLogJ','below_half_pct']:
            ax.barh(y,v.refined,height=.52,color='#577382')
            ax.set_xlim(left=0)
        else:
            ax.hlines(y,v.fft2,v.refined,color='#99a8b5',lw=1.3)
            ax.scatter(v.fft2,y,marker='o',s=22,facecolor='white',edgecolor=COLORS[1],lw=1.25,zorder=3)
            ax.scatter(v.refined,y,marker='o',s=23,color=COLORS[2],lw=0,zorder=4)
            ax.margins(x=.09)
    fig.legend(handles=[Line2D([],[],ls='',marker='o',mfc='white',mec=COLORS[1],label='Rigid plane'),
        Line2D([],[],ls='',marker='o',color=COLORS[2],label='Refined surface'),
        Line2D([],[],lw=5,color='#577382',label='Refined surface regularity')],
        loc='lower center',bbox_to_anchor=(.53,.007),frameon=False,ncol=3,labelcolor=INK,fontsize=10)
    save(fig,'sections',dpi)

def gallery(df,cases):
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from scipy.ndimage import binary_dilation
    fig=Figure(figsize=(8.8,3.22*len(cases)+.89))
    axes=fig.subplots(len(cases),4,squeeze=False)
    fig.subplots_adjust(left=.061,right=.998,top=1-.41/fig.get_figheight(),bottom=.48/fig.get_figheight(),
                        wspace=.015,hspace=.022)
    for ax,name in zip(axes[0],['Xenium average']+NAMES):
        ax.set_title(name,weight='bold',fontsize=12,color=INK,pad=7)
    for row,case in zip(axes,cases):
        ref=image(case)
        folder=OUT/case
        edge=binary_dilation(np.load(folder/'edges.npy'))
        halo=binary_dilation(edge)
        row[0].imshow(np.clip(ref/np.percentile(ref,99.8),0,1)**.6,cmap='gray',vmin=0,vmax=1)
        row[0].text(-.10,.5,case,ha='center',va='center',rotation=90,color=INK,weight='bold',
                    fontsize=11,transform=row[0].transAxes)
        for ax,k in zip(row[1:],STAGES):
            ct=np.load(folder/f'{k}_ct.npy')
            valid=np.load(folder/f'{k}_valid.npy')
            rgb=np.repeat(np.clip((ct-38)/132,0,1)[...,None],3,axis=2)
            rgb[~valid]=[.34,.105,.225]
            rgb[halo]*=.38
            rgb[edge]=[.05,.92,.97]
            ax.imshow(rgb)
            value=df.loc[(df.case==case)&(df.stage==k),'dice'].item()
            ax.text(.035,.035,f'Dice {value:.3f}',transform=ax.transAxes,fontsize=9.3,weight='bold',
                    color='white',bbox=dict(facecolor='#0e1b29',edgecolor='none',alpha=.9,pad=2.4))
        for ax in row:
            ax.set_axis_off()
    fig.legend(handles=[Patch(color=c,label=t) for c,t in [('#848484','Resampled microCT'),
        ('#0debf7','Xenium channel 1 edges'),('#571b39','Outside CT crop')]],
        loc='lower center',bbox_to_anchor=(.52,.0),ncol=3,frameon=False,fontsize=10,labelcolor=INK)
    return fig

def manuscript(df):
    """Booktabs panel with between-section sample SD, suitable for a two-column float."""
    lines=[r'\begin{tabular}{@{}lcccc@{}}',r'\toprule',
           r'Stage & Dice $\uparrow$ & NMI $\uparrow$ & Tissue NMI $\uparrow$ & Gene $\eta^2\uparrow$ \\',r'\midrule']
    for stage,label in zip(STAGES,NAMES):
        group=df[df.stage==stage]
        row=[label]
        for col in ['dice','nmi','nmi_tissue','eta2']:
            x=group[col]
            d=4 if 'nmi' in col else 3
            row.append(rf'${x.mean():.{d}f}\,\pm\,{x.std():.{d}f}$')
        lines.append(' & '.join(row)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (OUT/'stages.tex').write_text('\n'.join(lines)+'\n')

def publish(dpi=DEFAULTS['dpi']):
    import pandas as pd
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib as mpl
    df=results()
    manuscript(df)
    for name,t in tables(df).items():
        t.to_csv(OUT/f'{name}.csv',index=False)
    fields=list(METRICS)
    df.groupby('stage')[fields].agg(['mean','std','median','min','max']).loc[STAGES].to_csv(OUT/'summary.csv')
    paired={}
    for name,base,end in [('Rigid plane','affine','fft2'),('Refinement','fft2','refined'),('Overall','affine','refined')]:
        v=df.set_index(['stage','case'])[fields]
        paired[name]=v.loc[end]-v.loc[base]
    pd.concat(paired,names=['change','case']).to_csv(OUT/'paired.csv')
    distributions(df,dpi)
    profiles(df,dpi)
    save(gallery(df,tp.REAL),'examples',dpi)
    with mpl.rc_context({'pdf.fonttype':42}),PdfPages(FIG/'atlas.pdf') as pdf:
        for i in range(0,len(CASES),3):
            pdf.savefig(gallery(df,CASES[i:i+3]),dpi=dpi,bbox_inches='tight',pad_inches=.08)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k,v in DEFAULTS.items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--tilts',nargs='+',type=float,default=tp.sp.TILTS)
    p.add_argument('--recompute',action='store_true')
    p.add_argument('--stage',choices=['search','fit','score','plot','all'],default='all')
    a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    for stage,fn in [('search',search),('fit',fit),('score',score)]:
        if a.stage in (stage,'all'):
            with ProcessPoolExecutor(a.workers) as pool:
                runs=list(pool.map(partial(fn,a=a),sorted(CASES,key=lambda c:c not in tp.sp.SECTIONS)))

            if stage=='score':
                import pandas as pd
                frame=pd.DataFrame([row for batch in runs for row in batch]).sort_values('case',kind='stable')
                frame.to_csv(OUT/'metrics.csv',index=False)
    if a.stage in ('all','plot','score'):
        publish(a.dpi)

if __name__=='__main__':
    main()
