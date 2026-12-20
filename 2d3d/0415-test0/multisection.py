"""Score the frozen loss comparisons and initialization screen on matched supports."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import h5py
from scipy.ndimage import map_coordinates
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

import eval_coords as ev
from fit_sections import CASES, ARMS, ab
from semantic_align import xenium_density, tissue_mask, norm01
from xenium_gene_pca import read_expression, normalized, DEFAULT_TARGET_SUM

OUT = ev.DATA/'multisection'
FOCUS = CASES+[ev.REAL]
SCREEN = ['start','fft','z100','no_edge','fft4']
DEFAULTS = dict(clusters=8,pcs=15,seed=42,n_init=10,permutations=99,bins=ev.BINS,
                radius=ev.RADIUS,threads=2,target_sum=DEFAULT_TARGET_SUM)
METRICS = ['dice','iou','nmi','nmi_tissue','edge_f1','coverage','fold_pct','sdLogJ',
           'bend','below_half_pct','eta2','within_var','ct_sd']
LOWER = {'fold_pct','sdLogJ','bend','below_half_pct','within_var'}

def expression(case,a):
    sample,section=case.split('-')
    f,=ev.DEFAULT_INPUT.glob(f'*__{sample}__*_{section}.h5ad')
    with h5py.File(f) as h:
        ids=h['obs/cell_id'].asstr()[:].astype(str)
        assert set(h['var/feature_types/categories'].asstr()[:])=={'Gene Expression'}
    genes,x=read_expression(f)
    keep=x.sum(1)>0
    scores=PCA(n_components=a.pcs,svd_solver='full').fit_transform(normalized(x[keep],a.target_sum))
    labels=np.full(len(ids),-1,dtype=int)
    labels[keep]=KMeans(n_clusters=a.clusters,n_init=a.n_init,random_state=a.seed).fit_predict(scores)
    assert len(genes)==x.shape[1] and len(np.unique(labels[keep]))==a.clusters
    return ids,labels

def coherence(labels,values,permutations,seed):
    """Fraction of CT variance between clusters. A constant CT cannot score a win."""
    centered=values.astype(float)-values.mean(dtype=float)
    total=centered@centered
    sizes=np.bincount(labels)
    def between(l):
        sums=np.bincount(l,weights=centered,minlength=len(sizes))
        return (sums**2/np.maximum(sizes,1)).sum()
    ss=between(labels)
    rng=np.random.default_rng(seed)
    null=np.mean([between(rng.permutation(labels)) for _ in range(permutations)])
    return dict(ct_sd=values.std(dtype=float),within_var=max(0.,total-ss)/len(values),
                eta2=ss/total if total else np.nan,null_eta2=null/total if total else np.nan)

def regularity(q):
    n=ev.fit_rigid_plane_to_coords(q,False)['n0']
    J=ev.oriented_area(ev.field_tensor(q),n).numpy().astype(float)
    pos=J>0
    return dict(fold_pct=100*(~pos).mean(),sdLogJ=np.log(J[pos]).std() if pos.any() else np.nan)

def masks(x,y):
    overlap=(x&y).sum()
    return dict(dice=2*overlap/(x.sum()+y.sum()),iou=overlap/(x|y).sum(),
                xen_fraction=x.mean(),ct_fraction=y.mean())

def prepare(case,suite,a,cached):
    if suite=='focus':
        folder=ab.OUT/case
        for m in ARMS:
            meta=json.loads((folder/f'{m}.json').read_text())
            assert meta['config']==ab.DEFAULTS
            np.testing.assert_allclose(meta['weights'],ab.coefficients(m,SimpleNamespace(**ab.DEFAULTS)))
            np.testing.assert_allclose(meta['pose'],json.loads((folder/'fft.json').read_text())['pose'])
        return {m:folder for m in ARMS},ev.evaluate(case,False,SimpleNamespace(
            methods=ARMS,targets=a.targets,radius=a.radius,bins=a.bins),field_root=ab.OUT)
    folder=ev.ROOT/case/'screen200'
    extra=OUT/'screen'/case
    ref,v,pose,scale=ev.inputs(case)
    q=ab.bench.fit(ref,v,pose,scale,'rigid',None,False)
    ab.bench.save(extra,'fft',q,ref.shape,dict(pose=pose.as_6dof().tolist()))
    del v
    drop=ev.ROOT/case/'drop200'
    meta=json.loads((drop/'no_edge.json').read_text())
    assert meta['drop_edge'] and meta['factor']==4
    assert all(meta[k]==ab.DEFAULTS[k] for k in ('steps','seed','edge','lr','bend','jac'))
    assert meta['threads']==json.loads((folder/'fft4.json').read_text())['threads']
    ab.bench.save(extra,'no_edge',np.load(drop/'no_edge_coords.npy'),ref.shape,meta)
    rows=ev.evaluate(case,False,SimpleNamespace(methods=['fft','no_edge'],targets=a.targets,
        radius=a.radius,bins=a.bins),field_root=extra.parent)
    for m in ['fft4','z100']:
        meta=json.loads((folder/f'{m}.json').read_text())
        assert meta['factor']==4 and all(meta[k]==ab.DEFAULTS[k] for k in ('steps','seed','edge','lr','bend','jac'))
    for row in cached[cached.case==case].to_dict('records'):
        m=row['method']
        if a.radius!=ev.RADIUS:
            row['edge_f1']=ev.edge_f1(np.load(extra/'edges.npy'),np.load(folder/f'{m}_ct.npy'),
                                      np.load(folder/f'{m}_valid.npy'),a.radius)
        if a.targets:
            table=pd.read_csv(a.targets)
            if case in table.case.values:
                row.update(ev.tre(np.load(folder/f'{m}_coords.npy'),table.loc[table.case==case],extra/m))
        rows.append(row)
    return {m:extra if m in ('fft','no_edge') else folder for m in SCREEN},rows

def score(case,suite,a,cached,vol):
    folders,base=prepare(case,suite,a,cached)
    ref=np.load(ev.ROOT/case/'channel1.npy')
    density,_=xenium_density(ref,ev.edge_params())
    tissue=tissue_mask(density,sigma=6,frac=.6)
    ids,labels=expression(case,a)
    out=OUT/suite/case
    out.mkdir(parents=True,exist_ok=True)
    good=labels>=0
    common=np.ones_like(tissue)
    values={}
    for m,d in folders.items():
        common &= np.load(d/f'{m}_valid.npy')
        with np.load(d/f'{m}_cells.npz') as z:
            np.testing.assert_array_equal(ids,z['cell_id'])
            good &= z['valid']
            values[m]=map_coordinates(vol,(z['rcd_tiff']-ev.OFFSET).T,order=1,output=np.float32,cval=np.nan)
    np.savez(out/'expression.npz',cell_id=ids,cluster=labels,common=good,**values)
    assert good.sum()>a.clusters and (tissue&common).any()
    mask_archive=dict(xenium=tissue,common=common)
    rows=[]
    for m,d in folders.items():
        q=np.load(d/f'{m}_coords.npy')
        ct=np.load(d/f'{m}_ct.npy')
        valid=np.load(d/f'{m}_valid.npy')
        assert q.shape==(*ref.shape,3) and np.isfinite(q).all()
        ct_mask=tissue_mask(norm01(ct))&valid
        mask_archive[m]=ct_mask
        row,=[r for r in base if r['method']==m]
        for k in ['passed','edge_gain']:
            row.pop(k,None)
        assert abs(row['coverage']-100*valid[tissue].mean())<1e-5
        row.update(suite=suite,common_pct=100*common.mean(),common_cells=good.sum(),
                   expressed_cells=(labels>=0).sum(),**masks(tissue,ct_mask),**regularity(q))
        for name,support in [('nmi_valid',valid),('nmi',common),('nmi_tissue',common&tissue)]:
            row[name]=ev.nmi(ref[support],ct[support],a.bins)
        y=values[m][good]
        assert np.isfinite(y).all()
        row.update(coherence(labels[good],y,a.permutations,a.seed))
        rows.append(row)
    np.savez_compressed(out/'masks.npz',**mask_archive)
    return rows

def contrasts(df,suite):
    pairs=[]
    if suite=='focus':
        groups={'new6':CASES,'all7':FOCUS}
        primary,controls='full',['no_edge','unit_mse','fft']
    else:
        groups={'all30':list(df.case.unique())}
        primary,controls='fft4',['no_edge','fft','z100','start']
    for label,names in groups.items():
        for metric in METRICS:
            wide=df.pivot(index='case',columns='method',values=metric).loc[names]
            for m in controls:
                delta=(wide[primary]-wide[m]).dropna()
                sign=-1 if metric in LOWER else 1
                pairs.append(dict(group=label,metric=metric,arm=primary,control=m,n=len(delta),
                                  mean_delta=delta.mean(),median_delta=delta.median(),
                                  higher=(delta>0).sum(),lower=(delta<0).sum(),ties=(delta==0).sum(),
                                  improved=(sign*delta>0).sum() if metric!='ct_sd' else np.nan))
    return pd.DataFrame(pairs)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['screen','focus','both'],default='both')
    p.add_argument('--targets',type=Path,help='Independent case,h,w,row,col,depth CSV')
    for key,val in DEFAULTS.items():
        p.add_argument('--'+key,type=type(val),default=val)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(exist_ok=True)
    _,vol,_,_=ev.inputs(ev.REAL)
    for suite in (['screen','focus'] if a.suite=='both' else [a.suite]):
        cached=pd.read_csv(ev.ROOT/'screen200.csv') if suite=='screen' else None
        names=FOCUS if suite=='focus' else [s for s in ev.cases() if s not in ev.SIM]
        rows=[]
        for case in names:
            rows.extend(score(case,suite,a,cached,vol))
            print(suite,case,len(rows),flush=True)
        df=pd.DataFrame(rows)
        assert len(df)==(len(SCREEN) if suite=='screen' else len(ARMS))*len(names) and not df.duplicated(['case','method']).any()
        df.to_csv(OUT/f'{suite}.csv',index=False)
        contrasts(df,suite).to_csv(OUT/f'{suite}_pairs.csv',index=False)
        (OUT/f'{suite}.json').write_text(json.dumps(vars(a),default=str,indent=2)+'\n')
        print(df.groupby('method')[METRICS].mean().T)

if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        main()
