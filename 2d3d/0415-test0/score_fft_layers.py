"""Evaluate the saved beams from both levels and trace the final winners to their prefilter poses."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
import evaluate_planes as ev
from fft_layers import OUT, POLICIES, sp, seeds

THREADS=2
REFERENCE=['seed_more','mixed_more','wide_base']
def read(case):
    meta,pre=seeds(case)
    rows=[]
    def entry(method,level,rank,p,score,seed,parent,stride,weight):
        rows.append(dict(case=case,method=method,level=level,rank=rank,score=score,
                         seed=int(seed),parent=int(parent),stride=int(stride),dice_weight=weight,
                         **dict(zip(ev.COLUMNS,p))))
    for i,h in enumerate(pre,1):
        entry('pre',0,i,h['pose6d'],h['score'],i,0,meta['step'],np.nan)
    configs=[]
    for name in POLICIES:
        with np.load(OUT/case/f'{name}.npz') as z:
            cfg=json.loads(str(z['config']))
            assert cfg['source']==meta and cfg['level_start']==1
            np.testing.assert_array_equal(cfg['starts'],[h['pose6d'] for h in pre])
            weights=cfg.pop('weights')
            configs.append(cfg)
            prev=np.arange(1,len(pre)+1)
            for k,weight in enumerate(weights,1):
                scores=z[f'score_{k}']
                assert np.isfinite(scores).all() and np.all(np.diff(scores)<=0)
                poses=z[f'pose6d_{k}']
                ancestors=z[f'seed_rank_{k}']
                parents=z[f'parent_rank_{k}']
                assert np.all((parents>=1)&(parents<=len(prev)))
                np.testing.assert_array_equal(ancestors,prev[parents-1])
                step=int(z[f'stride_{k}'])
                assert step==max(1,round(meta['step']/2**k))
                for j,p in enumerate(poses):
                    entry(f'{name}_{k}',k,j+1,p,scores[j],ancestors[j],parents[j],step,weight)
                prev=ancestors
    assert all(cfg==configs[0] for cfg in configs)
    for r in ev.read(case):
        if r['method'] in REFERENCE and r['rank']==1:
            entry(r['method'],3,1,[r[k] for k in ev.COLUMNS],r['score'],r['seed'],0,
                  max(1,round(r['step']/4)),.25 if r['method']=='mixed_more' else 0.)
    return rows

def run(cases,threads=THREADS):
    torch.set_num_threads(threads)
    vol=None
    for c in cases:
        rows=read(c)
        if c in sp.SECTIONS:
            if vol is None:
                _,vol,_,_=ev.inputs(c)
            ev.real(c,rows,vol,out=OUT)
        else:
            ev.simulated(c,rows,seeds(c)[0]['threshold'])
        frame=pd.DataFrame(rows)
        old=pd.read_csv(sp.OUT/c/'scores.csv')
        for r in frame[(frame.level==0)|(frame.level==3)].to_dict('records'):
            key='pre_more' if r['method']=='pre' else r['method']
            match=old[(old.method==key)&(old['rank']==r['rank'])].iloc[0]
            for metric in ['dice','balanced_px','mean_vox']:
                if metric in r:
                    np.testing.assert_allclose(r[metric],match[metric],rtol=1e-5,atol=1e-5)
        frame.to_csv(OUT/c/'scores.csv',index=False)
        cols=['method','seed','parent','dice']+[m for m in ['lower_recall','balanced_px','mean_vox'] if m in frame]
        print(c,frame[frame['rank']==1][cols].round(4).to_string(index=False),flush=True)

def assemble():
    allrows=pd.concat([pd.read_csv(OUT/c/'scores.csv') for c in sp.CASES],ignore_index=True)
    assert not allrows.duplicated(['case','method','rank']).any()
    best=allrows[allrows['rank']==1]
    chains=[]
    for case in sp.CASES:
        r=allrows[allrows.case==case].set_index(['method','rank'])
        for name in POLICIES:
            last=r.loc[(name+'_2',1)]
            seed,parent=int(last.seed),int(last.parent)
            stages=[r.loc[('pre',seed)],r.loc[(name+'_1',parent)],last]
            assert all(s.seed==seed for s in stages)
            for k,(rank,row) in enumerate(zip([seed,parent,1],stages)):
                chains.append(dict(policy=name,rank=rank,**row.to_dict()))
    for key,df in [('candidates',allrows),('results',best),('ancestry',pd.DataFrame(chains))]:
        df.to_csv(OUT/f'{key}.csv',index=False)
    return best

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',choices=sp.CASES,default=sp.CASES)
    p.add_argument('--threads',type=int,default=THREADS)
    a=p.parse_args()
    run(a.cases,a.threads)
    if set(a.cases)==set(sp.CASES):
        assemble()
