"""Run external refiners with native and fixed FFT4 starts."""
import argparse
import sys
import time
import numpy as np
import torch
from prepare_benchmark import inputs, DATA, ROOT, SIM, REAL
from run_benchmark import save, PITCH
sys.path.insert(0,str(DATA/'benchmark_lib'))
from prepare_xenium_train_input import block_mean_2d, block_mean_3d

DOWNSAMPLE, ITERATIONS, THREADS = 5,5000,2
MODES = ['native','fft4']

def scaled(a):
    lo,hi=np.percentile(a,[.5,99.9])
    return np.clip((a-lo)/(hi-lo),0,1)

def stalign(ref,v,pose,mode,args,full_shape):
    import STalign as st
    s=args.downsample
    center=(np.array(full_shape)-1)/2
    def axes(shape,origin):
        return [(np.arange(n)*s+(s-1)/2-o)*PITCH for n,o in zip(shape,origin)]
    xI=axes(v.shape,center)
    xJ=axes(ref.shape,(np.array(ref.shape)*s-1)/2)
    # Convert centred (depth,row,col) target to centred (depth,row,col) source.
    order=[2,0,1]
    B=np.eye(4)
    B[:3,:3]=pose.rotation.as_matrix()[order][:,order]
    B[:3,3]=((pose.center-center)*PITCH)[order]
    opts={} if mode=='native' else dict(A=np.linalg.inv(B),prefit=False)
    result=st.LDDMM_3D_to_slice([xI[k] for k in order],v.transpose(2,0,1)[None],xJ,
                   ref[None],niter=args.iterations,draw=False,backend='torch',**opts)
    shape=np.array(ref.shape)*s
    axes2=[(np.arange(n)-(n-1)/2)*PITCH for n in shape]
    points=np.stack(np.meshgrid([0.],*axes2,indexing='ij'),-1)[0]
    xyz=st.build_transform3D(result['xv'],result['v'],result['A'],direction='b',XJ=points)
    q=xyz.detach().numpy()[...,[1,2,0]]/PITCH+center
    return q,dict(version=st.__version__,prefit=bool(result['prefit']['ran']),affine=result['A'].tolist())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',default=[REAL]+SIM)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    p.add_argument('--downsample',type=int,default=DOWNSAMPLE)
    p.add_argument('--iterations',type=int,default=ITERATIONS)
    p.add_argument('--threads',type=int,default=THREADS)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    for case in a.cases:
        ref,v,pose,_=inputs(case)
        small=scaled(block_mean_3d(v,a.downsample))
        image=scaled(block_mean_2d(ref,a.downsample))
        # Preserve the original centre for non-divisible CT extents.
        for mode in a.modes:
            t=time.monotonic()
            q,meta=stalign(image,small,pose,mode,a,v.shape)
            save(ROOT/case if a.iterations==ITERATIONS else ROOT/case/f'stalign{a.iterations}','stalign_'+mode,q,ref.shape,dict(vars(a),**meta))
            print(case,mode,meta,round(time.monotonic()-t,2),flush=True)
        del v

if __name__=='__main__':
    main()
