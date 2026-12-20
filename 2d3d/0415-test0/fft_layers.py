"""Replace FFT level zero with the archived 49-normal prefilter and run levels one and two."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch
import search_planes as sp
from search_planes import ep

OUT=sp.DATA/'fft_layers'
POLICIES=('mind','fixed','progressive')
DEFAULTS=dict(threads=3,beam=4,depth=3,shift=4,angle=8.,min_overlap=.85,
              fixed=.25,first=.50,second=.25)
def schedules(a):
    return dict(mind=(0.,0.),fixed=(a.fixed,a.fixed),progressive=(a.first,a.second))

def seeds(case):
    with np.load(sp.path(case,'pre','more')) as z:
        meta=json.loads(str(z['config']))
        assert tuple(meta['fft']['tilts'])==sp.TILTS and meta['top_k']==10 and len(z['poses'])==10
        assert np.all(np.diff(z['scores'])<=0)
        if case in sp.QUERIES:
            assert meta['padding']=='zero'
        return meta,[dict(pose6d=p,score=s,iou=s,seed_rank=i,parent_rank=0)
                     for i,(p,s) in enumerate(zip(z['poses'],z['scores']),1)]

def search(case,a):
    meta,initial=seeds(case)
    v,x,mask,_=sp.sample(case,meta['threshold'])
    folder=OUT/case
    folder.mkdir(exist_ok=True,parents=True)
    for name,weights in schedules(a).items():
        file=folder/(name+'.npz')
        key=json.dumps(dict(source=meta,starts=[h['pose6d'].tolist() for h in initial],
                            weights=weights,level_start=1,diagonal=not a.axial_only,
                            **{k:getattr(a,k) for k in ('threads','beam','depth','shift','angle','min_overlap')}),sort_keys=True)
        if not a.recompute and file.exists():
            with np.load(file) as z:
                if str(z['config'])==key:
                    continue
        cfg=ep.FFTConfig(levels=2,diagonal=not a.axial_only,beam=a.beam,depth=a.depth,shift=a.shift,
                         min_overlap=a.min_overlap,angle=a.angle)
        trace=[]
        t=perf_counter()
        ep.fft_search(v,meta['threshold'],x,mask,initial,meta['step'],cfg,
                      level_start=1,layer_weights=weights,trace=trace)
        dt=perf_counter()-t
        assert [s['level'] for s in trace]==[1,2]
        data={}
        prev=initial
        for stage in trace:
            k=stage['level']
            hits=stage['hits']
            assert all(prev[h['parent_rank']-1]['seed_rank']==h['seed_rank'] for h in hits)
            for field in ['pose6d','score','iou','seed_rank','parent_rank']:
                data[f'{field}_{k}']=np.array([h[field] for h in hits])
            data[f'stride_{k}']=stage['stride']
            prev=hits
        np.savez(file,config=key,seconds=dt,**data)
        print(case,name,round(dt,2),'seconds, winning prefilter ranks',*[s['hits'][0]['seed_rank'] for s in trace],flush=True)

def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',choices=sp.CASES,default=sp.CASES)
    for k,v in DEFAULTS.items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--axial-only',action='store_true')
    p.add_argument('--recompute',action='store_true')
    return p.parse_args()

if __name__=='__main__':
    a=options()
    torch.set_num_threads(a.threads)
    for case in a.cases:
        search(case,a)
