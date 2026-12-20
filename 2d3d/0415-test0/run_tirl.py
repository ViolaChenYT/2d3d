"""TIRL MIND registration with a 3D RBF displacement on the embedded slice."""
from pathlib import Path
import os
import argparse
import subprocess
import json
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.interpolate import RBFInterpolator
from types import SimpleNamespace
from scipy.spatial.transform import Rotation

BASE=Path(__file__).resolve().parent
LIB=BASE/'data/benchmark_lib'
FACTOR,ITERS,KNOTS=10,12,3

def worker(path,args):
    from tirl.timage import TImage
    from tirl.cost.mind import CostMIND
    from tirl.transformations.embedding import TxEmbed
    from tirl.transformations.affine import TxAffine
    z=np.load(path/'tirl_input.npz')
    ref,v,shape=z['ref'],z['vol'],z['shape']
    target=TImage(ref)
    cost=CostMIND(target,target)
    desc=cost.mind(target)
    mask=np.ones(ref.shape,dtype='f')
    s=args.factor
    def lattice(step):
        rc=np.indices(tuple(shape//step)).reshape(2,-1).T*step+(step-shape)/2
        return TxEmbed(1).map(rc.astype(float))
    grid=lattice(s)
    knots=np.stack(np.meshgrid(*[np.linspace(-n/2,n/2,args.knots) for n in shape],indexing='ij'),-1).reshape(-1,2)
    rbf=RBFInterpolator(knots,np.eye(len(knots)),kernel='thin_plate_spline')
    weights=rbf(grid[:,:2])
    for mode in ['center','fft4']:
        c,R=(z['center'],z['R']) if mode=='fft4' else ((z['vshape']-1)/2,np.eye(3))
        def affine(p):
            return TxAffine(np.c_[Rotation.from_rotvec(p[:3]/300).as_matrix()@R,c+p[3:]])
        def metric(q):
            warped=map_coordinates(v,((q.T+.5)/s-.5),order=1,mode='nearest').reshape(ref.shape)
            return float(cost.function(desc,cost.mind(TImage(warped)),mask))
        def solve(fun,n,limit):
            import nlopt
            opt=nlopt.opt(nlopt.LN_BOBYQA,n)
            opt.set_lower_bounds(-limit)
            opt.set_upper_bounds(limit)
            opt.set_initial_step(10.)
            opt.set_xtol_abs(.05)
            opt.set_maxeval(args.iters*(n+1))
            opt.set_min_objective(lambda p,g:fun(p))
            x=opt.optimize(np.zeros(n))
            res=SimpleNamespace(x=x,nfev=opt.get_numevals(),fun=opt.last_optimum_value(),
                                message=opt.last_optimize_result())
            print(path.name,mode,res.nfev,res.fun,res.message,flush=True)
            return res
        pose=solve(lambda p:metric(affine(p).map(grid)),6,80.)
        tx=affine(pose.x)
        start=tx.map(grid)
        def objective(p):
            return metric(start+weights@p.reshape(-1,3))+args.penalty*np.mean(p*p)
        fit=solve(objective,len(knots)*3,50.)
        full=lattice(1)
        u=rbf(full[:,:2])@fit.x.reshape(-1,3)
        field=(tx.map(full)+u).reshape(*shape,3).astype('f')
        assert np.isfinite(field).all()
        np.save(path/f'tirl_{mode}_coords.npy',field)
        meta=dict(factor=s,iters=args.iters,penalty=args.penalty,knots=args.knots,
                  rigid=pose.x.tolist(),control=fit.x.tolist(),status=[str(r.message) for r in (pose,fit)],
                  costs=[metric(affine(np.zeros(6)).map(grid)),pose.fun,fit.fun])
        (path/f'tirl_{mode}.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',type=Path)
    p.add_argument('--cases',nargs='+',default=['0040243-3B','nll0','nll1','contrast'])
    p.add_argument('--factor',type=int,default=FACTOR)
    p.add_argument('--iters',type=int,default=ITERS)
    p.add_argument('--knots',type=int,default=KNOTS)
    p.add_argument('--penalty',type=float,default=1e-5)
    a=p.parse_args()
    if a.worker:
        worker(a.worker,a)
    else:
        from prepare_benchmark import inputs,ROOT
        from prepare_xenium_train_input import block_mean_2d,block_mean_3d
        for case in a.cases:
            ref,v,pose,_=inputs(case)
            path=ROOT/case
            np.savez(path/'tirl_input.npz',ref=block_mean_2d(ref,a.factor),vol=block_mean_3d(v,a.factor),
                      center=pose.center,R=pose.rotation.as_matrix(),shape=ref.shape,vshape=v.shape)
            del v
            subprocess.run([LIB/'tirl-env/bin/python',__file__,'--worker',path,'--factor',str(a.factor),
                            '--iters',str(a.iters),'--knots',str(a.knots),'--penalty',str(a.penalty)],
                            check=True,env=dict(os.environ,HOME=str(LIB/'home'),OPENBLAS_NUM_THREADS='1'))
