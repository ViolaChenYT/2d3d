"""SimpleITK rigid, affine and cubic B-spline registration of a single section."""
import argparse
import sys
import numpy as np
from prepare_benchmark import DATA,ROOT,REAL,SIM,inputs
from run_benchmark import save
from prepare_xenium_train_input import block_mean_2d,block_mean_3d
sys.path.insert(0,str(DATA/'benchmark_lib'))
import SimpleITK as sitk

FACTOR,ITERS,BINS,MESH,THREADS=5,60,32,5,2

def dense(transform,shape,s=1):
    # ITK physical x,y,z correspond to array row,column,depth in this adapter.
    origin=[(s-n)/2 for n in shape]+[0.]
    size=[int(n//s) for n in shape]+[1]
    field=sitk.TransformToDisplacementField(transform,sitk.sitkVectorFloat64,size,origin,[s,s,s])
    delta=sitk.GetArrayFromImage(field)[0].transpose(1,0,2)
    coords=np.indices(delta.shape[:2]).transpose(1,2,0)*s
    return delta+np.dstack((coords,np.zeros(delta.shape[:2])))+origin

def solve(ref,v,pose,mode,args):
    s=args.factor
    x=block_mean_2d(ref,s)
    vol=block_mean_3d(v,s)
    moving=sitk.GetImageFromArray(vol.T.copy())
    moving.SetSpacing([s]*3)
    moving.SetOrigin([(s-1)/2]*3)
    # The fixed domain needs a nonzero extent. Only the central plane is observed.
    fixed=sitk.GetImageFromArray(np.repeat(x.T[None],5,axis=0))
    fixed.SetSpacing([s]*3)
    fixed.SetOrigin([(s-n)/2 for n in ref.shape]+[-2.*s])
    mask=sitk.Image(fixed.GetSize(),sitk.sitkUInt8)
    mask.CopyInformation(fixed)
    mask[:,:,2]=1
    rigid=sitk.Euler3DTransform()
    if mode=='fft4':
        rigid.SetMatrix(pose.rotation.as_matrix().ravel().tolist())
        rigid.SetTranslation(pose.center.tolist())
    else:
        rigid.SetTranslation(((np.array(v.shape)-1)/2).tolist())
    stats=[]
    def optimize(tx,base=None):
        reg=sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(args.bins)
        reg.SetMetricFixedMask(mask)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetMetricUseMovingImageGradientFilter(False)
        reg.SetOptimizerAsRegularStepGradientDescent(learningRate=4.,minStep=.02,
            numberOfIterations=args.iters,relaxationFactor=.65,gradientMagnitudeTolerance=1e-8)
        reg.SetOptimizerScalesFromPhysicalShift()
        if base is not None:
            reg.SetMovingInitialTransform(base)
        reg.SetInitialTransform(tx,inPlace=True)
        reg.Execute(fixed,moving)
        stats.append([reg.GetMetricValue(),reg.GetOptimizerStopConditionDescription()])
        print(mode,tx.GetName(),stats[-1],flush=True)
    optimize(rigid)
    affine=sitk.AffineTransform(3)
    affine.SetMatrix(rigid.GetMatrix())
    affine.SetTranslation(rigid.GetTranslation())
    optimize(affine)
    spline=sitk.BSplineTransformInitializer(fixed,[args.mesh,args.mesh,1],order=3)
    optimize(spline,affine)
    tx=sitk.CompositeTransform([affine,spline])
    return dense(tx,ref.shape),tx,stats

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',default=[REAL]+SIM)
    for key,val in dict(factor=FACTOR,iters=ITERS,bins=BINS,mesh=MESH,threads=THREADS).items():
        p.add_argument('--'+key,type=int,default=val)
    args=p.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    for case in args.cases:
        ref,v,pose,_=inputs(case)
        for mode in ['center','fft4']:
            q,tx,stats=solve(ref,v,pose,mode,args)
            save(ROOT/case,'sitk_'+mode,q,ref.shape,dict(vars(args),stats=stats))
            sitk.WriteTransform(tx,str(ROOT/case/f'sitk_{mode}.tfm'))
        del v
