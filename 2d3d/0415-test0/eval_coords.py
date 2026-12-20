"""Evaluate full-resolution predicted surfaces without reading optimizer state."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import torch
from scipy.ndimage import map_coordinates, distance_transform_edt, binary_erosion
from prepare_benchmark import BASE,DATA,ROOT,RAW,REAL,SIM,cases,inputs,ep
from run_benchmark import CORE,PITCH,start_plane
from plot_fft4_stages import crop_manual_errors,field_tensor,PREFIX
from semantic_align import xenium_edges,ct_edges
from edge_mind import edge_params
from utils import fit_rigid_plane_to_coords,oriented_area,bending_map
from xenium_gene_pca import DEFAULT_PIXEL_SIZE,DEFAULT_INPUT,DEFAULT_DOWNSCALE

METHODS=CORE+['stalign_native','stalign_fft4','sitk_center','sitk_fft4',
              'nmi_center','nmi_fft4','tirl_center','tirl_fft4']
OFFSET=np.array([0,150,400])
RADIUS,BINS,COVER,FOLD=5,64,95.,.1

def interpolate(q,rc):
    return np.stack([map_coordinates(ch,rc.T,order=1,mode='constant',cval=np.nan)
                     for ch in q.transpose(2,0,1)],axis=1)

def cells(case):
    sample,region=case.split('-')
    f,=DEFAULT_INPUT.glob(f'*__{sample}__*_{region}.h5ad')
    with h5py.File(f) as h:
        ids=h['obs/cell_id'].asstr()[:]
        xy=h['obsm/spatial'][:].astype(float)/DEFAULT_PIXEL_SIZE-h['uns/crop_coords/min'][:]
        xy=(xy+.5)/DEFAULT_DOWNSCALE-.5
        shape=np.array(h['uns/image'].shape[-2:])//DEFAULT_DOWNSCALE
    with np.load(RAW/f'{case}-avg-rough-affine-z500.npz') as a:
        np.testing.assert_array_equal(shape,a['moving_shape'])
        mat=a['moving_to_fixed_affine']
    return ids,(xy@mat[:2,:2].T+mat[:2,2])[:,::-1]-[100,200]

def tre(q,table,stem):
    """Optional independent real targets in global TIFF row, column, depth."""
    src=table[['h','w']].to_numpy(float)
    dst=table[['row','col','depth']].to_numpy(float)
    mapped=interpolate(q,src)+OFFSET
    if not len(src) or not np.isfinite(mapped).all() or not np.isfinite(dst).all():
        raise ValueError('Empty or invalid landmark pairs')
    distances=PITCH*np.linalg.norm(mapped-dst,axis=1)
    result=table.copy()
    result[['mapped_row','mapped_col','mapped_depth']]=mapped
    result['tre_um']=distances
    result.to_csv(str(stem)+'_tre.csv',index=False)
    return dict(tre_mean_um=distances.mean(),tre_median_um=np.median(distances),
                tre_p95_um=np.percentile(distances,95),tre_count=len(distances))

def nmi(x,y,bins):
    joint=np.histogram2d(x,y,bins=bins)[0]
    joint/=joint.sum()
    def H(a):
        p=a[a>0]
        return -(p*np.log(p)).sum()
    return (H(joint.sum(0))+H(joint.sum(1)))/max(H(joint),1e-12)

def edge_f1(edge,ct,valid,radius):
    detected=ct_edges(ct,edge_params())['edges'] & binary_erosion(valid,iterations=5)
    if not edge.any() or not detected.any():
        return 0.
    precision=(distance_transform_edt(~edge)[detected]<=radius).mean()
    recall=(distance_transform_edt(~detected)[edge]<=radius).mean()
    return 2*precision*recall/max(precision+recall,1e-12)

def geometry(q,gt=None):
    plane=fit_rigid_plane_to_coords(q,False)
    field=field_tensor(q)
    area=oriented_area(field,plane['n0']).numpy()
    result=dict(fold_pct=100*(area<0).mean(),below_half_pct=100*(area<.5).mean(),
                min_area=area.min(),bend=bending_map(field.double()).mean().item())
    if gt is not None:
        assert gt.shape==q.shape
        truth=fit_rigid_plane_to_coords(gt,False)
        d=np.linalg.norm(q-gt,axis=-1)
        n=truth['n0'].numpy().astype(float)
        m=plane['n0'].numpy().astype(float)
        result.update(mean=d.mean(),median=np.median(d),p95=np.percentile(d,95),maximum=d.max(),
            angle_deg=np.degrees(np.arctan2(np.linalg.norm(np.cross(n,m)),abs(n@m))),
            offset_vox=abs(n@(plane['p']-truth['p']).numpy()))
    return result

def landmarks(q,stem):
    # Reuse the historical projected metrics in their original annotation frame.
    points,curves=crop_manual_errors(q[:,50:-50]-np.float32([100,100,0]),individual=True)
    with np.load(f'{PREFIX}_manual_pose_1.npz') as f:
        pose=ep.Pose.from_6dof(f['pose'])
        src=f['points1']+[0,50]
        dst=f['points2']
    mapped=interpolate(q,src)
    proxy=(dst-[449.5,249.5])@pose.rotation.as_matrix()[:,:2].T+pose.center+[100,100,0]
    gap=np.linalg.norm(mapped-proxy,axis=1)*PITCH
    table=pd.DataFrame(np.c_[src,mapped+OFFSET,proxy+OFFSET,points,gap],
        columns=['h','w','row','col','depth','plane_row','plane_col','plane_depth','projected_px','plane_gap_um'])
    table.to_csv(str(stem)+'_marks.csv',index=False)
    return dict(point_med=np.median(points),curve_med=np.median(curves),point_mean=points.mean(),
                curve_mean=curves.mean(),plane_gap_um=gap.mean(),
                **{f'P{i+1}':e for i,e in enumerate(points)},**{f'C{i+1}':e for i,e in enumerate(curves)})

def evaluate(case,screen,args,*,field_root=None):
    """Read benchmark inputs, optionally evaluating a separate set of fields."""
    folder=ROOT/case
    ref,v,pose,_=inputs(case)
    sim=case in SIM
    gt=None
    if sim:
        gt=np.load(DATA/f'sample_nll_{int(case!="nll0")}_gt_coords.npy')
        edge=ct_edges(ref,edge_params())['edges']
        mask=np.load(folder/'poses.npz')['mask']
    else:
        ref=np.load(folder/'channel1.npy')
        target=xenium_edges(ref,edge_params())
        edge,mask=target['edges'],target['mask']
        ids,rc=cells(case)
    if field_root is not None:
        folder=Path(field_root)/case
    np.save(folder/'edges.npy',edge)
    if screen:
        folder=folder/args.suite
        np.save(folder/'start_coords.npy',start_plane(ref.shape,pose,True)[0].permute(1,2,0).numpy())
    rows=[]
    for method in (['start','fft4','z100'] if screen else args.methods):
        stem=folder/method
        q=np.load(str(stem)+'_coords.npy')
        if q.shape!=(*ref.shape,3) or not np.isfinite(q).all():
            raise ValueError(f'Invalid field {stem}')
        ct,valid=ep.sample_slice(v,q)
        np.save(str(stem)+'_ct.npy',ct)
        np.save(str(stem)+'_valid.npy',valid)
        row=dict(case=case,method=method,**geometry(q,gt))
        row.update(coverage=100*valid[mask].mean(),in_bounds=100*valid.mean(),
                   nmi=nmi(ref[valid],ct[valid],args.bins),edge_f1=edge_f1(edge,ct,valid,args.radius))
        if not sim:
            xyz=interpolate(q,rc)
            good=np.all((xyz>=0)&(xyz<=np.array(v.shape)-1),axis=1)
            np.savez(str(stem)+'_cells.npz',cell_id=ids.astype(str),hw=rc,rcd_tiff=xyz+OFFSET,
                     xyz_um=(xyz+OFFSET)[:,[1,0,2]]*PITCH,valid=good)
            row.update(n_cells=len(ids),mapped_cells=good.sum())
            if args.targets:
                table=pd.read_csv(args.targets)
                if case in table['case'].values:
                    row.update(tre(q,table.loc[table['case']==case],stem))
            if case==REAL:
                row.update(landmarks(q,stem))
        if screen:
            row['edge_gain']=row['edge_f1']-(rows[0]['edge_f1'] if rows else row['edge_f1'])
            row['passed']=row['edge_gain']>0 and row['coverage']>=args.cover and row['fold_pct']<args.fold
        rows.append(row)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['core','screen','screen200','full200'],default='core')
    p.add_argument('--cases',nargs='+')
    p.add_argument('--methods',nargs='+',default=METHODS)
    p.add_argument('--output',type=Path)
    p.add_argument('--targets',type=Path,help='Independent TIFF targets in case,h,w,row,col,depth CSV')
    for k,val in dict(radius=RADIUS,bins=BINS,cover=COVER,fold=FOLD,threads=2).items():
        p.add_argument('--'+k,type=type(val),default=val)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    screen=a.suite!='core'
    names=a.cases or ([c for c in cases() if c not in SIM] if screen else [REAL]+SIM)
    rows=[]
    for case in names:
        rows.extend(evaluate(case,screen,a))
        print(case,len(rows),flush=True)
    df=pd.DataFrame(rows)
    dest=a.output or ROOT/(('subset' if a.cases or a.methods!=METHODS else a.suite)+'.csv')
    df.to_csv(dest,index=False)
    if screen:
        print(df.groupby('method')[['passed','coverage','edge_f1','edge_gain']].mean())
if __name__=='__main__':
    main()
