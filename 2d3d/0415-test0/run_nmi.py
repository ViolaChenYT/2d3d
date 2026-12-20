"""SimpleITK transforms with a differentiable entropy-ratio objective."""
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from run_sitk import sitk, dense, inputs, block_mean_2d, block_mean_3d, REAL, SIM, ROOT, save, BINS, MESH, FACTOR
from run_external import scaled
from train import SpatialTransformerCoords3D

ITERS,THREADS=60,2

def basis(x,extent,mesh):
    # SimpleITK domain [-extent/2,extent/2], cubic control points -1..mesh+1
    a=((x/extent+.5)*mesh)[:,None]
    t=(a-torch.arange(-1,mesh+2)).abs()
    return torch.where(t<1,(4-6*t*t+3*t**3)/6,(2-t).relu()**3/6)

def histogram(x,k):
    d=(x.flatten()[:,None]*(k-1)-torch.arange(k))/.65
    return (-.5*d.square()).softmax(1)

def entropy(p):
    return -(p*p.clamp_min(1e-12).log()).sum()

def fit(ref,v,pose,mode,args):
    s,k,m=args.factor,args.bins,args.mesh
    x=torch.from_numpy(scaled(block_mean_2d(ref,s))).float()
    target=histogram(x,k)
    vol=torch.from_numpy(scaled(block_mean_3d(v,s))).float()
    sampler=SpatialTransformerCoords3D(vol.shape)
    vol=vol.permute(2,0,1)[None,None]
    axes=[torch.arange(n//s)*s+(s-n)/2 for n in ref.shape]
    rc=torch.stack(torch.meshgrid(*axes,indexing='ij'),-1)
    grid=F.pad(rc,(0,1))
    u,w=[basis(a,n,m) for a,n in zip(axes,ref.shape)]
    R=torch.tensor(pose.rotation.as_matrix() if mode=='fft4' else np.eye(3),dtype=torch.float32)
    c=torch.tensor(pose.center if mode=='fft4' else (np.array(v.shape)-1)/2,dtype=torch.float32)
    stats=[]
    for stage,shape in [('rigid',(6,)),('affine',(3,4)),('spline',(3,m+3,m+3))]:
        param=torch.zeros(shape,requires_grad=True)
        opt=torch.optim.Adam([param],lr=args.lr)
        def coordinates():
            if stage=='spline':
                return R,c,(u@param@w.T).permute(1,2,0)
            if stage=='rigid':
                a,b,d=param[:3]/300
                z=a*0
                mat=torch.stack([z,-d,b,d,z,-a,-b,a,z]).reshape(3,3)
                return torch.matrix_exp(mat)@R,c+param[3:],0.
            return R+param[:,:3]/300,c+param[:,3],0.
        best=-np.inf
        for _ in range(args.iters):
            mat,ctr,disp=coordinates()
            q=(grid+disp)@mat.T+ctr
            warped=sampler(vol,((q+.5)/s-.5).permute(2,0,1)[None])
            joint=target.T@histogram(warped,k)/x.numel()
            score=(entropy(joint.sum(0))+entropy(joint.sum(1)))/entropy(joint)
            if score.item()>best:
                best=score.item()
                state=param.detach().clone()
            opt.zero_grad()
            (-score).backward()
            opt.step()
        param=state
        R,c,disp=coordinates()
        stats.append(best)
    # Serialize the same geometry as a native SimpleITK composite and verify its direction.
    affine=sitk.AffineTransform(3)
    affine.SetMatrix(R.flatten().tolist())
    affine.SetTranslation(c.tolist())
    spline=sitk.BSplineTransform(3,3)
    spline.SetTransformDomainOrigin([-n/2 for n in ref.shape]+[-1.])
    spline.SetTransformDomainPhysicalDimensions([float(n) for n in ref.shape]+[2.])
    spline.SetTransformDomainMeshSize([m,m,1])
    spline.SetParameters(param.transpose(1,2)[:,None].expand(-1,4,-1,-1).flatten().tolist())
    tx=sitk.CompositeTransform([affine,spline])
    np.testing.assert_allclose(dense(tx,ref.shape,s),((grid+disp)@R.T+c).numpy(),atol=.0004)
    return dense(tx,ref.shape),tx,stats

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',default=[REAL]+SIM)
    for key,val in dict(factor=FACTOR,iters=ITERS,bins=BINS,mesh=MESH,threads=THREADS,lr=.8).items():
        p.add_argument('--'+key,type=type(val),default=val)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    for case in args.cases:
        ref,v,pose,_=inputs(case)
        for mode in ['center','fft4']:
            q,tx,stats=fit(ref,v,pose,mode,args)
            save(ROOT/case,'nmi_'+mode,q,ref.shape,dict(vars(args),stats=stats))
            sitk.WriteTransform(tx,str(ROOT/case/f'nmi_{mode}.tfm'))
            print(case,mode,stats,flush=True)
        del v
