"""Quick 3B trials using upstream histo2mri and SliVo."""
import sys, argparse, subprocess
from pathlib import Path
import numpy as np
from scipy.io import savemat
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu
from prepare_benchmark import DATA, REAL, inputs
from estimate_initial_pose import section_mask
import torch

TOOLS=DATA/'slice_tools'
sys.path[:0]=[str(DATA/'benchmark_lib'),str(TOOLS/'histo2mri')]
STRIDE=4
PITCH=4.530525767

def prepare(dest,k):
    import SimpleITK as sitk
    x,v,*_=inputs(REAL)
    def down(a):
        b=gaussian_filter(a.astype('f'),k/2)[(slice(None,None,k),)*a.ndim]
        print(a.shape,np.percentile(b,[0,25,50,90,99,100]))
        lo,hi=np.percentile(b,[.2,99.9])
        return np.clip((b-lo)*255/(hi-lo),0,255).astype('uint8')
    x,v=down(x),down(v)
    savemat(dest/'input.mat',dict(x=x,v=v))
    for name,a in [('slide',x),('ct',v.transpose(2,0,1))]:
        t=threshold_otsu(a)
        mask=np.pad(np.load(DATA/'benchmark'/REAL/'avg_poses.npz')['mask'],((0,0),(50,50)))[::k,::k] if a.ndim==2 else np.stack([section_mask(s,t) for s in a])
        print(name,t,mask.mean())
        for suffix,arr in [('',a),('_mask',mask.astype('uint8'))]:
            im=sitk.GetImageFromArray(arr)
            im.SetSpacing([PITCH*k/1000]*a.ndim)
            sitk.WriteImage(im,str(dest/(name+suffix+'.mha')))

def histo(dest,k):
    from histo2mri.pipeline import register_files
    print(register_files(*(str(dest/(s+'.mha')) for s in ['slide','slide_mask','ct','ct_mask']),
        str(dest),orientation='axial',pixel_size_um=PITCH*k,device='cpu',verbose=True))

def score(dest,k):
    from histo2mri.inverse import inverse_surface_image_to_hr
    from scipy.ndimage import map_coordinates
    from scipy.io import loadmat
    import pandas as pd
    from eval_coords import evaluate, BINS, RADIUS
    z=np.load(dest/'slide_transform_grid.npz')
    assert not z['mri_view_flip'].any() and list(z['mri_permute'])==[0,1,2]
    x=loadmat(dest/'input.mat')['x']
    xyz=z['xyz_norm_final']*(z['mri_size']-1)*k
    grid=np.indices((900,600))/k
    coords=[]
    for i in (1,0,2):
        a,w=inverse_surface_image_to_hr(xyz[:,:,i],z['xy_hist_map'],z['A_common_to_hr'],x,return_weight=True)
        coords.append(map_coordinates(a,grid,order=1,mode='nearest'))
    q=np.stack(coords,-1).astype('f')
    folder=dest/REAL
    folder.mkdir(exist_ok=True)
    print('Supported fraction',np.mean(w>0))
    from annotate_landmarks import read_curves, sample_curve
    with np.load(DATA/'xenium_0040243_3B_manual_pose_1.npz') as marks:
        pts=np.vstack([marks['points1']]+[sample_curve(pair[0],64) for pair in read_curves(marks)])
    sample_locations=((pts+[0,50])/k).T
    support=map_coordinates((w>0).astype(float),sample_locations,order=1)
    print('Fully supported annotation samples',sum(support>.99999),len(support))
    np.save(folder/'histo2mri_coords.npy',q)
    args=argparse.Namespace(methods=['histo2mri'],bins=BINS,radius=RADIUS,targets=None)
    df=pd.DataFrame(evaluate(REAL,False,args,field_root=dest))
    df.to_csv(dest/'results.csv',index=False)
    print(df[['point_mean','curve_mean','coverage','fold_pct']])

def slivo(dest,k):
    import os, tempfile
    src=TOOLS/'SliVo'
    match=next(src.rglob('match_features.m')).read_text()
    (dest/'match_features.m').write_text(match.replace('double.empty(0,2)','zeros(0,2)'))
    plane=(src/'main/matching_plane.m').read_text().split('hold on;')[0]
    (dest/'matching_plane.m').write_text(plane.replace('figure,','').replace("plot3(x,y,z,'*b');",''))
    (dest/'randsample.m').write_text("""function idx=randsample(n,s,replace,w)
assert(replace && length(w)==n && all(w>=0) && sum(w)>0);
idx=1+lookup(cumsum(w(:))/sum(w),rand(s,1));
end
""")
    cmd="""addpath(genpath('../SliVo')); load input.mat;
    function f=fields(x); f=fieldnames(x); endfunction;
    options=SliVo_parseInputs({'calculate_features',1});
    options=find_features(v,x,options);
    load('./Results_of_2D3D_Registration/Matches/FeatureCoordinates_3D.mat');
    rng(42); [B,inliers]=matching_plane(FeatureCoordinates_3D,options);
    save('-mat','plane.mat','B','inliers');"""
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        home=Path(tmp)/'oct'
        home.symlink_to(TOOLS/'octave-env')
        subprocess.run([home/'bin/octave-cli','-qf','--eval',cmd],cwd=dest,
                       env=dict(os.environ,OCTAVE_HOME=str(home)),check=True,timeout=600)
    surface(dest,k)

def surface(dest,k):
    from scipy.io import loadmat
    from scipy.ndimage import map_coordinates
    import json
    z=loadmat(dest/'plane.mat')
    a,b,c,d=z['B'].ravel()
    r,h=np.indices((1013,700))
    depth=k*(-(a*(1+r/k)+b*(1+h/k)+d)/c-1)
    _,v,*_=inputs(REAL)
    ct=map_coordinates(v,[r,h,depth],order=1)
    np.save(dest/'slivo_ct.npy',ct)
    summary=dict(inliers=z['inliers'].size,tilt_deg=float(np.degrees(np.arctan2(np.hypot(a,b),abs(c)))),
                 center_depth_local=float(depth[506,349:351].mean()),in_bounds_pct=float(100*np.mean((depth>=0)&(depth<=299))))
    (dest/'plane.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('actions',nargs='+',choices=['prepare','histo','score','slivo','surface'])
    p.add_argument('--stride',type=int,default=STRIDE)
    a=p.parse_args()
    torch.set_num_threads(4)
    d=TOOLS/f'3B_{a.stride}'
    d.mkdir(exist_ok=True)
    for action in a.actions:
        globals()[action](d,a.stride)
