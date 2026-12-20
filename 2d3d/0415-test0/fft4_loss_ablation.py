"""Fixed-coefficient deletions from the FFT4 MJB objective."""
import argparse
from types import SimpleNamespace
from time import monotonic
import json
import numpy as np
import torch
import run_benchmark as bench
from prepare_benchmark import BASE, DATA, ROOT, REAL, SIM, inputs

OUT = DATA/'fft4_loss_ablation'
REPEATS = [7,123]
FIG = BASE/'figure/fft4_loss_ablation'
CASES = [REAL]+SIM
DEFAULTS = dict(seed=bench.SEED, steps=bench.STEPS, lr=bench.LR, edge=bench.EDGE,
                jac=bench.JAC, bend=bench.BEND, stride=bench.STRIDE, threads=bench.THREADS)
# A held-flat start, then five main contrasts and additional controls.
LABEL = {'fft':'FFT4 start','full':'Full MJB','no_edge':'Remove Edge MIND',
         'no_mse':'Remove MSE','no_bend':'Remove bending','no_jac':'Remove Jacobian',
         'neither':'Remove both penalties','planar':'Planar MLP','flat':'Flat start',
         'fixed':'Flat + MJB','unit_mse':'MSE at weight 1','unit_edge':'Edge at weight 1'}
CACHE = dict(fft='rigid',full='ours',no_bend='jac_only',planar='planar',fixed='fixed',
             unit_mse='mse',unit_edge='edge_only')
ARCHIVE = dict(no_jac='MB',neither='M0')
DELETIONS = ['no_edge','no_mse','no_bend','no_jac']

def coefficients(key,config):
    if key in ('fft','flat'):
        return (0.,)*4
    e,m=config.edge,1-config.edge
    if key in ('no_edge','unit_mse'):
        e=0.
    if key in ('no_mse','unit_edge'):
        m=0.
    if key=='unit_edge':
        e=1.
    if key=='unit_mse':
        m=1.
    j=0. if key in ('no_jac','neither') else config.jac
    b=0. if key in ('no_bend','neither') else config.bend
    return e,m,j,b

def run(case,args):
    ref,vol,pose,scale=inputs(case)
    path=(OUT if args.seed==bench.SEED else OUT/f"seed_{args.seed}")/case
    default=all(getattr(args,k)==val for k,val in DEFAULTS.items())
    for key in args.arms:
        tic=monotonic()
        weights=coefficients(key,args)
        provenance='trained'
        if key=='flat':
            q=bench.start_plane(ref.shape,pose,True,case in SIM)[0].permute(1,2,0).numpy()
            provenance='flat grid'
        elif default and not args.refit and key in CACHE:
            name=CACHE[key]
            old=json.loads((ROOT/case/f'{name}.json').read_text())
            assert all(old[k]==val for k,val in DEFAULTS.items())
            q=np.load(ROOT/case/f'{name}_coords.npy')
            provenance=f'benchmark/{case}/{name}_coords.npy'
        elif default and not args.refit and case==REAL and key in ARCHIVE:
            with np.load(DATA/'fft4_7030_fields.npz') as z:
                q=z[ARCHIVE[key]]+z['ct_offset']
            provenance='fft4_7030_fields.npz/'+ARCHIVE[key]
        else:
            opts=SimpleNamespace(**vars(args))
            opts.jac,opts.bend=weights[2:]
            q=bench.fit(ref,vol,pose,scale,CACHE.get(key,'ours'),opts,case in SIM,
                        omit_data={'no_edge':'edge','no_mse':'mse'}.get(key))
        meta=dict(config={k:getattr(args,k) for k in DEFAULTS},source=provenance,
                  weights=weights,pose=pose.as_6dof().tolist() if key not in ('flat','fixed') else None)
        bench.save(path,key,q,ref.shape,meta)
        print(case,key,provenance,round(monotonic()-tic,2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',nargs='+',default=CASES,choices=CASES)
    parser.add_argument('--arms',nargs='+',default=list(LABEL),choices=list(LABEL))
    parser.add_argument('--refit',action='store_true')
    for k,v in DEFAULTS.items():
        parser.add_argument('--'+k,type=type(v),default=v)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    for case in args.cases:
        run(case,args)
