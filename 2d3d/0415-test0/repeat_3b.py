"""Run and score matched 3B loss deletions without changing archived scores."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, subprocess, sys, json
import numpy as np
import pandas as pd
from fft4_loss_ablation import OUT, REAL, DEFAULTS, coefficients
from types import SimpleNamespace
BASE=Path(__file__).resolve().parent
DEST=BASE/'data/paper_ablation'
SEEDS=[42,7,123,0,1,2,3,4,5,6]
ARMS=['full','no_edge','no_mse','no_jac','no_bend','unit_mse']
WORKERS=4

def path(seed):
    return (OUT if seed==42 else OUT/f'seed_{seed}')/REAL

def run(seed):
    todo=[key for key in ARMS if not all((path(seed)/(key+suffix)).exists() for suffix in ['.json','_coords.npy'])]
    if todo:
        if seed in (42,7,123):
            raise RuntimeError('Missing archived controls')
        with (DEST/f'seed_{seed}.log').open('a') as f:
            subprocess.run([sys.executable,'-u','fft4_loss_ablation.py','--cases',REAL,
                            '--seed',str(seed),'--arms',*todo],cwd=BASE,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('Ready',seed,flush=True)

TERMS={'no_mse':'MSE','no_bend':'Bending energy','no_edge':'Edge MIND','no_jac':'Jacobian barrier'}
SCORES=DEST/'matched_3b.csv'

def score(seeds=SEEDS):
    import torch
    from eval_coords import geometry, crop_manual_errors
    torch.set_num_threads(DEFAULTS['threads'])
    pose=json.loads((path(42)/'full.json').read_text())['pose']
    rows=[]
    for seed in seeds:
        for key in ARMS:
            meta=json.loads((path(seed)/f'{key}.json').read_text())
            cfg=dict(DEFAULTS,seed=seed)
            if meta['config']!=cfg:
                raise ValueError((seed,key,meta['config']))
            np.testing.assert_allclose(meta['weights'],coefficients(key,SimpleNamespace(**cfg)))
            np.testing.assert_allclose(meta['pose'],pose)
            q=np.load(path(seed)/f'{key}_coords.npy')
            if q.shape!=(900,600,3) or not np.isfinite(q).all():
                raise ValueError((seed,key,q.shape))
            pts,curves=crop_manual_errors(q[:,50:-50]-np.float32([100,100,0]),individual=True)
            assert len(pts)==len(curves)==7
            rows.append(dict(case=REAL,seed=seed,method=key,point_mean=pts.mean(),curve_mean=curves.mean(),
                             balanced_px=(pts.mean()+curves.mean())/2,**geometry(q),
                             **{f'P{i+1}':v for i,v in enumerate(pts)},**{f'C{i+1}':v for i,v in enumerate(curves)}))
    rows=pd.DataFrame(rows)
    old=pd.concat([pd.read_csv(OUT/f'{f}.csv') for f in ('scores','edge_comparison')])
    check=old[old.case==REAL].merge(rows,on=['method','seed'],suffixes=('_old',''))
    assert len(check[['method','seed']].drop_duplicates())==len(set(seeds)&{42,7,123})*len(ARMS)
    for metric in ['balanced_px','point_mean','curve_mean']:
        np.testing.assert_allclose(check[metric],check[metric+'_old'],atol=1e-4)
    return rows

def matched():
    rows=pd.read_csv(SCORES)
    if len(rows)!=len(SEEDS)*len(ARMS) or not rows.case.eq(REAL).all():
        raise ValueError('Incomplete 3B repeat study')
    m=rows.pivot(index='seed',columns='method',values='balanced_px').loc[SEEDS,ARMS]
    if not np.isfinite(m.values).all():
        raise ValueError('Missing 3B score')
    gains=m[list(TERMS)].sub(m.full,axis=0)
    return m,gains

def summarize():
    rows=score()
    rows.to_csv(SCORES,index=False)
    m,g=matched()
    print(m.mean().round(4))
    print(g.agg(['mean','median','std']).round(4))
    print(rows.groupby('method')[['below_half_pct','fold_pct']].mean().round(4))
    print('Unit MSE minus full',(m.unit_mse-m.full).mean())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=WORKERS)
    p.add_argument('--score-only',action='store_true')
    args=p.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    if not args.score_only:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run,SEEDS))
    summarize()
