"""Matched post-FFT deletion effects, propagation of annotation errors and seed checks."""
import argparse
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from eval_coords import evaluate, BINS, RADIUS
from fft4_loss_ablation import (OUT, DATA, REAL, SIM, CASES, DEFAULTS, LABEL, DELETIONS,
                                REPEATS, CACHE, ROOT, coefficients)
from run_benchmark import SEED

POINTS=[f'P{i}' for i in range(1,8)]
CURVES=[f'C{i}' for i in range(1,8)]
WEIGHTS=['edge_w','mse_w','jac_w','bend_w']
TERMS=dict(no_edge='Edge MIND',no_mse='MSE',no_bend='Bending',no_jac='Jacobian')
CONTRASTS={
    'FFT before refinement':('flat','fft'),
    'Refinement after FFT':('fft','full'),
    'Refinement from flat':('flat','fixed'),
    'FFT after equal training':('fixed','full'),
    'Normal motion':('planar','full'),
    **{term:(arm,'full') for arm,term in TERMS.items()},
    'Both regularizers':('neither','full'),
    'Bending without Jacobian':('neither','no_jac'),
    'Jacobian without bending':('neither','no_bend')
}

def score_case(case,seed,field_root,arms):
    meta={arm:json.loads((field_root/case/f'{arm}.json').read_text()) for arm in arms}
    config=meta['full']['config']
    if config['seed']!=seed:
        raise ValueError('Metadata mismatch')
    for arm,m in meta.items():
        if m['config']!=config:
            raise ValueError(f'Inconsistent settings for {arm}')
        np.testing.assert_allclose(m['weights'],coefficients(arm,SimpleNamespace(**config)))
        if arm not in ('flat','fixed'):
            np.testing.assert_allclose(m['pose'],meta['full']['pose'],atol=1e-9,rtol=0)
    args=SimpleNamespace(methods=arms,bins=BINS,radius=RADIUS,targets=None)
    rows=evaluate(case,False,args,field_root=field_root)
    for row in rows:
        key=row['method']
        row.update(seed=seed,source=meta[key]['source'],**dict(zip(WEIGHTS,meta[key]['weights'])))
        if case==REAL:
            row['balanced_px']=(row['point_mean']+row['curve_mean'])/2
            np.testing.assert_allclose(row['balanced_px'],np.mean([row[k] for k in POINTS+CURVES]))
        if config==DEFAULTS and key in CACHE:
            ref=pd.read_csv(ROOT/'core.csv')
            prior=ref.loc[(ref.case==case)&(ref.method==CACHE[key])].iloc[0]
            fields=['point_med','point_mean','curve_med','curve_mean'] if case==REAL else ['mean','p95']
            for k in fields+['fold_pct','bend','in_bounds']:
                np.testing.assert_allclose(prior[k],row[k],atol=1e-5)
    print('Scored',case,seed,len(rows),flush=True)
    return rows

def effects(d):
    """Error differences, positive when the second fit improves the first."""
    rows=[]
    for (case,seed),g in d.groupby(['case','seed'],sort=False):
        g=g.set_index('method')
        for name,(a,b) in CONTRASTS.items():
            if a not in g.index or b not in g.index:
                continue
            row=dict(case=case,seed=seed,component=name,without=a,with_term=b)
            metrics=['point_mean','curve_mean','balanced_px','point_med','curve_med'] if case==REAL else ['mean','median','p95','maximum']
            for m in metrics+['fold_pct','below_half_pct','bend']:
                row[m]=g.at[a,m]-g.at[b,m]
            for m in ['edge_f1','nmi','in_bounds']:
                row[m]=g.at[b,m]-g.at[a,m]
            if case==REAL:
                for prefix,marks in [('points',POINTS),('curves',CURVES)]:
                    delta=(g.loc[a,marks]-g.loc[b,marks]).astype(float)
                    row.update(delta.to_dict())
                    row[prefix+'_improved']=(delta>0).sum()
                diffs=np.array([row[m] for m in POINTS+CURVES])
                np.testing.assert_allclose(diffs.mean(),row['balanced_px'],atol=1e-6)
                # Reweight the affected group back to 50% after leaving out one mark.
                loo=[.5*(np.delete(v,i).mean()+w.mean()) for v,w in
                     [(diffs[:7],diffs[7:]),(diffs[7:],diffs[:7])] for i in range(7)]
                row['loo_low'],row['loo_high']=min(loo),max(loo)
            rows.append(row)
    return pd.DataFrame(rows)

def summarize(d,folder):
    delta=effects(d)
    d.to_csv(folder/'scores.csv',index=False)
    delta.to_csv(folder/'effects.csv',index=False)
    real=delta[delta.case.eq(REAL)&delta.component.isin(TERMS.values())]
    grouped=real.groupby('component')
    summary=grouped.agg(point_gain=('point_mean','mean'),curve_gain=('curve_mean','mean'),
                        balanced_gain=('balanced_px','mean'),min_gain=('balanced_px','min'),
                        max_gain=('balanced_px','max'),positive=('balanced_px',lambda a:(a>0).sum()),
                        seeds=('seed','size'),compression_gain=('below_half_pct','mean'))
    summary.sort_values('balanced_gain',ascending=False).to_csv(folder/'ranking.csv')
    print(summary.sort_values('balanced_gain',ascending=False).round(3))
    return delta

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--part',choices=['primary','seeds','all','combine'],default='all')
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    if a.part in ('primary','all'):
        primary=pd.DataFrame([row for case in CASES for row in score_case(case,SEED,OUT,list(LABEL))])
        primary.to_csv(OUT/'primary.csv',index=False)
    if a.part in ('seeds','all'):
        repeats=pd.DataFrame([row for seed in REPEATS for row in
                            score_case(REAL,seed,OUT/f'seed_{seed}',['full']+DELETIONS)])
        repeats.to_csv(OUT/'seeds.csv',index=False)
    if a.part in ('all','combine'):
        d=pd.concat([pd.read_csv(OUT/f'{part}.csv') for part in ('primary','seeds')],ignore_index=True)
        assert len(d)==len(CASES)*len(LABEL)+len(REPEATS)*(1+len(DELETIONS))
        assert not d.duplicated(['case','method','seed']).any()
        assert np.isfinite(d[['edge_f1','nmi','bend','in_bounds','fold_pct']]).all().all()
        summarize(d,OUT)

if __name__=='__main__':
    main()
