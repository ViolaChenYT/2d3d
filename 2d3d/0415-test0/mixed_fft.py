"""Compare the saved MIND search with a paired MIND + Dice search."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import consistency as c
from consistency import ep,tp,torch

OUT=c.DATA/'mixed_fft'
FIG=c.BASE/'figure/mixed_fft'
STAGES=['fft2','refined']
DEFAULTS=dict(weight=.25,workers=4,threads=3,dpi=300,bins=64,draws=10000,bootstrap_seed=42)
CASES=sorted(c.CASES,key=lambda s:s!='0040243-7B')

def search(case,a):
    torch.set_num_threads(a.threads)
    with np.load(c.OUT/'poses'/f'{case}.npz') as z:
        cfg=json.loads(str(z['settings']))
        seeds=z['prefilter']
        assert len(seeds)==5
        data={k:z[k] for k in ['prefilter','prefilter_scores','normals']}
    cfg['dice_weight']=a.weight
    dest=OUT/'poses'/f'{case}.npz'
    if dest.exists() and not a.recompute:
        with np.load(dest) as z:
            if json.loads(str(z['settings']))==cfg and np.array_equal(z['prefilter'],seeds):
                return
    v,x,mask,_=tp.sp.sample(case,cfg['threshold'])
    fft=ep.FFTConfig(levels=2,diagonal=True,**{k:cfg[k] for k in
            ['beam','angle','min_overlap','depth','shift','dice_weight']})
    trace=[]
    ep.fft_search(v,cfg['threshold'],x,mask,[dict(pose6d=p) for p in seeds],
                  cfg['step'],fft,level_start=1,trace=trace)
    for t in trace:
        tag='fft'+str(t['level'])
        for suffix,key in [('', 'pose6d'),('_scores','score'),('_seed','seed_rank'),('_parent','parent_rank')]:
            data[tag+suffix]=np.stack([h[key] for h in t['hits']])
    np.testing.assert_array_equal(data['fft2_seed'],data['fft1_seed'][data['fft2_parent']-1])
    if case=='0040243-7B' and a.weight==.25:
        np.testing.assert_allclose(data['fft2'][0],np.load(c.DATA/'trace_7b/mixed.npz')['pose'])
    np.savez(dest,settings=json.dumps(cfg,sort_keys=True),**data)
    print(case,'searched',flush=True)

def fit(case,a):
    with np.load(OUT/'poses'/f'{case}.npz') as z:
        assert json.loads(str(z['settings']))['dice_weight']==a.weight
    opts=argparse.Namespace(**dict(c.DEFAULTS,threads=a.threads,tilts=tp.sp.TILTS,recompute=a.recompute))
    c.fit(case,opts,output=OUT,stages=STAGES)

METRICS={'dice':'Dice','nmi':'NMI','nmi_tissue':'Tissue NMI'}
LABELS={'fft2':'Rigid plane','refined':'Refined'}

def score_one(case,a,vol,stages=STAGES):
    import multisection as ms
    ref=np.load(c.ROOT/case/'channel1.npy')
    density,_=ms.xenium_density(ref,ms.ev.edge_params())
    tissue=ms.tissue_mask(density,sigma=6,frac=.6)
    lower=tissue.copy()
    lower[:600]=False
    folder=OUT/case
    folder.mkdir(exist_ok=True)
    imgs={}
    common=np.ones_like(tissue)
    with np.load(OUT/'poses'/f'{case}.npz') as new, np.load(c.OUT/'poses'/f'{case}.npz') as old:
        cfg=json.loads(str(new['settings']))
        assert cfg.pop('dice_weight')==a.weight and cfg==json.loads(str(old['settings']))
        np.testing.assert_array_equal(new['prefilter'],old['prefilter'])
        for name,d,z in [('mind',c.OUT/case,old),('mixed',folder,new)]:
            p=ep.Pose.from_6dof(z['fft2'][0])
            p.center[:]+=[100,100,0]
            for stage in stages:
                if stage=='fft2':
                    q=ep.plane_coords(ref.shape,p.center,p.rotation.as_matrix())
                else:
                    meta=json.loads((d/'refined.json').read_text())
                    assert meta['search']==json.loads(str(z['settings']))
                    assert meta['config']==json.loads((c.OUT/case/'refined.json').read_text())['config']
                    np.testing.assert_allclose(meta['pose'],p.as_6dof())
                    q=np.load(d/'refined_coords.npy')
                assert q.shape==(*ref.shape,3) and np.isfinite(q).all()
                ct,valid=ep.sample_slice(vol,q)
                if name=='mixed':
                    np.save(d/f'{stage}_ct.npy',ct)
                    np.save(d/f'{stage}_valid.npy',valid)
                else:
                    np.testing.assert_allclose(ct,np.load(d/f'{stage}_ct.npy'),atol=1e-5)
                common &= valid
                imgs[name,stage]=(ct,valid,int(z['fft2_seed'][0]))
    rows=[]
    assert (common&tissue).any()
    for (name,stage),(ct,valid,seed) in imgs.items():
        mask=ms.tissue_mask(ms.norm01(ct))&valid
        row=dict(case=case,stage=stage,objective=name,weight=0 if name=='mind' else a.weight,
                 seed_rank=seed,coverage=100*valid[tissue].mean(),common_pct=100*common.mean(),
                 common_tissue_pct=100*common[tissue].mean(),dice=ms.masks(tissue,mask)['dice'],
                 lower_recall=100*mask[lower].mean() if lower.any() else np.nan)
        for metric,support in [('nmi',common),('nmi_tissue',common&tissue)]:
            row[metric]=ms.ev.nmi(ref[support],ct[support],a.bins)
        rows.append(row)
    return rows

def score(a,stages=STAGES):
    import pandas as pd
    torch.set_num_threads(a.threads)
    vol=c.ct_volume()
    rows=[]
    for case in CASES:
        rows.extend(score_one(case,a,vol,stages))
        print(case,'scored',flush=True)
    df=pd.DataFrame(rows).sort_values(['case','stage','objective'])
    old=c.results().set_index(['case','stage'])
    base=df[df.objective=='mind'].set_index(['case','stage'])
    np.testing.assert_allclose(base.dice,old.loc[base.index,'dice'])
    assert np.isfinite(df[list(METRICS)]).all().all()
    df.to_csv(OUT/('scores.csv' if stages==STAGES else 'rigid_preview.csv'),index=False)
    return df

def paired(df):
    x=df.set_index(['objective','case','stage'])[list(METRICS)+['coverage','lower_recall']]
    return x.loc['mixed']-x.loc['mind']

def results():
    import pandas as pd
    x=pd.read_csv(OUT/'scores.csv')
    assert len(x)==120 and set(x.case)==set(CASES)
    assert set(x.stage)==set(STAGES) and set(x.objective)=={'mind','mixed'}
    assert not x.duplicated(['case','stage','objective']).any()
    assert x.groupby('case')[['common_tissue_pct','common_pct']].nunique().eq(1).all().all()
    assert np.isfinite(x[list(METRICS)]).all().all()
    assert x[x.objective=='mixed'].weight.nunique()==1
    return x

def summary(df,draws=10000,seed=42):
    import pandas as pd
    diff=paired(df)
    records=[]
    rng=np.random.default_rng(seed)
    for cohort,ids in [('All',sorted(CASES)),('Excluding 43-7B',sorted(CASES[1:]))]+[
            (s,sorted(k for k in CASES if k.startswith(s))) for s in ['0040240','0040243']]:
        idx=rng.integers(len(ids),size=(draws,len(ids)))
        for stage in STAGES:
            x=df[(df.stage==stage)&df.case.isin(ids)].groupby('objective')[list(METRICS)].mean()
            for k,metric in METRICS.items():
                d=diff.xs(stage,level='stage').loc[ids,k].values
                np.testing.assert_allclose(x.loc['mixed',k]-x.loc['mind',k],d.mean(),atol=1e-12)
                lo,hi=np.quantile(d[idx].mean(axis=1),[.025,.975])
                records.append(dict(cohort=cohort,stage=LABELS[stage],metric=metric,n=len(ids),
                    mind=x.loc['mind',k],mixed=x.loc['mixed',k],delta=d.mean(),median=np.median(d),
                    lower=lo,upper=hi,improved=(d>0).sum(),tied=(d==0).sum(),declined=(d<0).sum()))
    return pd.DataFrame(records)

def table():
    import pandas as pd
    stats=pd.read_csv(OUT/'summary.csv')
    rows=[]
    for r in stats[stats.cohort=='All'].itertuples():
        precision=4
        rows.append([r.stage,r.metric,f'{r.mind:.{precision}f}',f'{r.mixed:.{precision}f}',
                     f'{r.delta:+.{precision}f}',f'[{r.lower:+.{precision}f}, {r.upper:+.{precision}f}]',
                     f'{r.improved}/{r.n}'])
    return pd.DataFrame(rows,columns=['Output','Metric','MIND','Mixed','Mean change','95% interval','Higher'])

def plot(df,dpi=300):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator,FuncFormatter
    import matplotlib as mpl
    FIG.mkdir(parents=True,exist_ok=True)
    fig=Figure(figsize=(10.8,9.3))
    axes=fig.subplots(1,3,sharey=True)
    fig.subplots_adjust(left=.103,right=.985,top=.91,bottom=.095,wspace=.14)
    colors=['#456799','#008173']
    diff=paired(df)
    cases=sorted(CASES)
    y=np.arange(len(cases))+(np.arange(len(cases))>=15)*.65
    for ax,k,title in zip(axes,METRICS,['Foreground Dice','Whole-image NMI','Tissue NMI']):
        ax.set_title(title,weight='bold',fontsize=12,pad=22,color=c.INK)
        ax.axhspan(15.1,30.25,color='#f1f5f8',zorder=-2)
        ax.axvline(0,color=c.INK,lw=.85)
        for j,stage in enumerate(STAGES):
            d=diff.xs(stage,level='stage').loc[cases,k]
            ax.barh(y+(j-.5)*.36,d,height=.30,color=colors[j],zorder=2)
            ax.text(.26+.48*j,1.013,f'{LABELS[stage]}  {d.mean():+.4f}',ha='center',fontsize=9.1,
                    color=colors[j],weight='bold',transform=ax.transAxes)
        ax.set_yticks(y,cases)
        ax.set_ylim(y[-1]+.57,-.57)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:'0' if abs(x)<1e-10 else f'{x:+.3f}'))
        ax.grid(axis='x',color='#d6e1e9',lw=.6)
        ax.tick_params(length=0,pad=5,labelcolor=c.INK,labelsize=9)
        ax.spines[:].set_visible(False)
    w=df[df.objective=='mixed'].weight.iloc[0]
    fig.text(.54,.026,f'Change from MIND alone to {1-w:.0%} MIND + {w:.0%} Dice. Positive values favor the mixed objective. Labels above show means.',
             fontsize=10,ha='center',color=c.INK)
    with mpl.rc_context({'pdf.fonttype':42}):
        for suffix in ['pdf','png']:
            fig.savefig(FIG/f'paired_changes.{suffix}',dpi=dpi,bbox_inches='tight',pad_inches=.12)

def publish(a):
    df=results()
    assert np.allclose(df[df.objective=='mixed'].weight,a.weight)
    paired(df).to_csv(OUT/'changes.csv')
    summary(df,a.draws,a.bootstrap_seed).to_csv(OUT/'summary.csv',index=False)
    plot(df,a.dpi)
    print(table().to_string(index=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k,v in DEFAULTS.items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--recompute',action='store_true')
    p.add_argument('--stage',choices=['all','search','fit','score','plot'],default='all')
    a=p.parse_args()
    (OUT/'poses').mkdir(exist_ok=True,parents=True)
    for stage,fn in [('search',search),('fit',fit)]:
        if a.stage in ('all',stage):
            with ProcessPoolExecutor(a.workers) as pool:
                list(pool.map(partial(fn,a=a),CASES))

    if a.stage in ('score','all'):
        score(a)
    if a.stage in ('plot','score','all'):
        publish(a)

if __name__=='__main__':
    main()
