"""Fixed-start registration benchmark, with the FFT4 MJB objective."""
import argparse
import json
import time
from types import SimpleNamespace
import numpy as np
import torch
import train as tr
import edge_mind as em
from prepare_benchmark import ROOT, DATA, REAL, SIM, cases, inputs
from plot_fft4_stages import field_tensor

CORE = ['rigid','ours','planar','mse','ncc','fixed','jac_only','edge_only']
STEPS,LR,SEED,THREADS = 200,.001,42,3
BEND,JAC,EDGE,STRIDE = 1.,2.5,.70,8
PITCH = 4.530525767367921

def start_plane(shape,pose,fixed=False,simulation=False):
    if fixed:
        return tr.build_initial_coords_tensor(shape,(0,0,250) if simulation else (100,50,100))
    return field_tensor(tr.plane_coords(shape,pose.center,pose.rotation.as_matrix()))

def fit(ref,vol,pose,scale,method,args,sim,*,omit_data=None,checkpoints=(),on_checkpoint=None):
    """With omit_data, keep the surviving term at its original coefficient."""
    initial = start_plane(ref.shape,pose,method=='fixed',sim)
    plane = tr.fit_rigid_plane_to_coords(initial,upward_facing=False)
    if method=='rigid':
        return tr.fit_rigid_plane_to_coords(initial.double(),False)['coords'][0].permute(1,2,0).numpy()
    sampler = tr.SpatialTransformerCoords3D(vol.shape)
    volume = torch.from_numpy(vol).float().permute(2,0,1)[None,None]
    grid = tr.generate_grid2D_tensor(ref.shape).permute(1,2,0)
    grid[...,1] *= (ref.shape[1]-1)/(scale[1]-1)
    scale = torch.tensor(scale,dtype=torch.float32)
    grid = grid.reshape(-1,2)
    target = tr.target_tensor(ref,0.,'cpu')
    torch.manual_seed(args.seed)
    c = tr.Candidate(4,initial,tr.DisplacementField3D([64]*3,zero_init_output=True))
    opt = torch.optim.Adam(c.network.parameters(),lr=args.lr,amsgrad=True)
    weight = 0 if method in ('mse','ncc') else (1. if method=='edge_only' else args.edge)
    if weight:
        em.prepare_warped(ref,volume,sampler,[c],args.stride)
    if omit_data is not None:
        if method != 'ours' or not 0 < weight < 1 or omit_data not in ('edge','mse'):
            raise ValueError('Fixed-coefficient removal requires the mixed objective')
        edge_fn,alpha = c.edge_term,weight
        if omit_data=='edge':
            c.edge_term = lambda w: (1-alpha)*tr.F.mse_loss(tr.zscore(w),target)
        else:
            c.edge_term = lambda w: alpha*edge_fn(w)
        # The warped callback supplies the complete data term.
        weight = 1.
    if method=='ncc':
        # Global Pearson correlation on the same pixels used by MSE.
        weight = 1.
        c.edge_term = lambda w: 1-(tr.zscore(w)*target).sum()/(target.numel()-1)
    opts = SimpleNamespace(edge_weight=weight,
          lambda_b=0. if method=='jac_only' else args.bend,lambda_J=args.jac,jac_eps=tr.DEFAULT_JAC_EPS)
    n = plane['n0'].view(1,3,1,1)
    def coords():
        d = c.displacement(grid,scale)
        if method=='planar':
            d = d-(d*n).sum(1,keepdim=True)*n
        return initial+d
    for step in range(args.steps):
        q = coords()
        loss = tr.objective(q,plane['coords'],plane['n0'],volume,target,sampler,opts,c.edge_term,q-initial)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step+1 in checkpoints:
            with torch.no_grad():
                on_checkpoint(step+1, coords()[0].permute(1,2,0).numpy())
        if step%50==0:
            print(method,step,loss.item(),flush=True)
    with torch.no_grad():
        return coords()[0].permute(1,2,0).numpy()

def save(folder,method,q,shape,meta):
    assert q.shape==(*shape,3) and np.isfinite(q).all()
    folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/f'{method}_coords.npy',q.astype('f'))
    (folder/f'{method}.json').write_text(json.dumps(meta,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',default=[REAL]+SIM)
    p.add_argument('--methods',nargs='+',default=CORE,choices=CORE)
    for key,val in dict(steps=STEPS,lr=LR,seed=SEED,threads=THREADS,bend=BEND,jac=JAC,edge=EDGE,stride=STRIDE).items():
        p.add_argument('--'+key,type=type(val),default=val)
    p.add_argument('--refit',action='store_true',help='Refit the archived 3B MJB and MJ as well')
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    for case in args.cases:
        ref,v,pose,scale=inputs(case)
        for method in args.methods:
            t=time.monotonic()
            archived=case==REAL and method in ('ours','jac_only') and not args.refit
            if archived:
                if (args.steps,args.lr,args.seed,args.bend,args.jac,args.edge,args.stride)!=(STEPS,LR,SEED,BEND,JAC,EDGE,STRIDE):
                    raise ValueError('Use --refit with nondefault settings')
                with np.load(DATA/'fft4_7030_fields.npz') as z:
                    q=z['MJB' if method=='ours' else 'MJ']+z['ct_offset']
            else:
                q=fit(ref,v,pose,scale,method,args,case in SIM)
            save(ROOT/case,method,q,ref.shape,dict(vars(args),archived=archived))
            print(case,method,round(time.monotonic()-t,2),flush=True)
        del v
if __name__=='__main__':
    main()
