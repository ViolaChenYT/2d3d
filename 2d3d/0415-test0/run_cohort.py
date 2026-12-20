"""Paired FFT4 and z100 pilot on every averaged section."""
import time
import argparse
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
import train as tr
import edge_mind as em
from run_benchmark import start_plane,save,SEED,LR,BEND,JAC,EDGE,STRIDE
from prepare_benchmark import cases,inputs,SIM,ROOT

FACTOR,STEPS,THREADS=4,50,2

def train_pair(case,args):
    ref,v,pose,scale=inputs(case)
    s=args.factor
    vol=torch.from_numpy(v).permute(2,0,1)[None,None]
    sampler=tr.SpatialTransformerCoords3D(v.shape)
    full=tr.generate_grid2D_tensor(ref.shape)
    full[1]*=(ref.shape[1]-1)/(scale[1]-1)
    grid=F.avg_pool2d(full,s).permute(1,2,0).reshape(-1,2)
    target=tr.zscore(F.avg_pool2d(torch.from_numpy(ref)[None,None],s))
    scale=torch.tensor(scale,dtype=torch.float32)
    starts=[SimpleNamespace(initial=start_plane(ref.shape,pose,fixed)) for fixed in (False,True)]
    drop=getattr(args,'drop_edge',False)
    if not drop:
        em.prepare_warped(ref,vol,sampler,starts,STRIDE)
    for method,c in zip(['no_edge'] if drop else ['fft4','z100'],starts):
        n=tr.fit_rigid_plane_to_coords(c.initial,False)['n0']
        init=F.avg_pool2d(c.initial,s)
        if not drop:
            term=c.edge_term
            # Match the descriptor lattice in full-resolution pixels.
            term.stride=STRIDE//s
            sigma=em.edge_params().ct_canny_sigma/s
            r=int(np.ceil(3*sigma))
            g=torch.exp(-.5*(torch.arange(-r,r+1)/sigma)**2)
            term.kernel=(g/g.sum()).reshape(1,1,1,-1)
            energy=em.gradient_energy(sampler(vol,init),term.kernel)
            term.threshold=torch.quantile(energy,em.edge_params().ct_canny_quant[1]).clamp_min(1e-8)
        torch.manual_seed(args.seed)
        model=tr.DisplacementField3D([64]*3,zero_init_output=True)
        opt=torch.optim.Adam(model.parameters(),lr=args.lr,amsgrad=True)
        for _ in range(args.steps):
            delta=(model(grid)*scale).T.reshape_as(init)
            q=init+delta
            warped=sampler(vol,q)
            edge_loss=0. if drop else args.edge*term(warped)
            loss=(edge_loss+(1-args.edge)*F.mse_loss(tr.zscore(warped),target)
                  +args.jac*tr.neg_Jdet_loss(q/s,n,tr.DEFAULT_JAC_EPS)
                  +args.bend*tr.bending_map(delta).mean()/s**4)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            field=c.initial[0].permute(1,2,0)+model(full.permute(1,2,0))*scale
        save(ROOT/case/args.folder,method,field.numpy(),ref.shape,vars(args))
        print(case,method,float(loss.detach()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',default=[c for c in cases() if c not in SIM])
    p.add_argument('--folder',default='screen')
    p.add_argument('--drop-edge',action='store_true',help='Fit only the FFT4 deletion with unchanged MSE coefficient')
    p.add_argument('--factor',type=int,choices=[1,2,4],default=FACTOR)
    for key,val in dict(steps=STEPS,lr=LR,threads=THREADS,seed=SEED,edge=EDGE,jac=JAC,bend=BEND).items():
        p.add_argument('--'+key,type=type(val),default=val)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    for case in args.cases:
        t=time.monotonic()
        train_pair(case,args)
        print('seconds',round(time.monotonic()-t,2),flush=True)
