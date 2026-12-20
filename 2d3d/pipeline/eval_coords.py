"""Evaluate full-resolution predicted surfaces without reading optimizer state.
written by genAI, prompt something along the line of: I want to evaluate the predicted coordinates of the annotated points, and predicted coordinates of the annotated curves, with the annotated ground truth coordinates. compute other metrics if appropriate
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import torch
from scipy.ndimage import map_coordinates, distance_transform_edt, binary_erosion
from prepare_benchmark import BASE,DATA,ROOT,RAW,REAL,SIM,inputs,ep
from run_benchmark import CORE,PITCH
from run_benchmark import field_tensor
from estimate_initial_pose import Pose, plane_coords
from scipy.spatial import cKDTree
import edge_mind as em
from edge_detection import xenium_edges,ct_edges
from edge_mind import edge_params
from utils import fit_rigid_plane_to_coords,oriented_area,bending_map

DEFAULT_INPUT = BASE.parents[1] / '3d_bee_brains' / 'xenium_data'
DEFAULT_PIXEL_SIZE, DEFAULT_DOWNSCALE = 0.2125, 5
PREFIX = DATA / 'xenium_0040243_3B'
METHODS = ['rigid', 'ours']
OFFSET=np.array([0,150,400])
RADIUS,BINS=5,64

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

CURVE_SAMPLES = 32


def sample_curve(path, count=CURVE_SAMPLES):
    """Interpolate by distance along the stroke, preserving drawing direction."""
    points = np.asarray(path)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    targets = np.linspace(0, distance[-1], count)
    return np.column_stack([np.interp(targets, distance, axis) for axis in points.T])


def curve_error(pred,truth):
    """Symmetric mean closest-sample distance for each pair."""
    return np.array([.5*(cKDTree(p).query(q)[0].mean()+cKDTree(q).query(p)[0].mean())
                     for p,q in zip(pred,truth)])


def read_curves(saved):
    if "curve_offsets" not in saved:
        return []
    vertices = saved["curve_vertices"]
    offsets = saved["curve_offsets"]
    if (vertices.shape[1:] != (2,) or not np.isfinite(vertices).all()
            or offsets.ndim != 1 or len(offsets) % 2 != 1 or offsets[0] != 0
            or offsets[-1] != len(vertices) or np.any(np.diff(offsets) < 2)):
        raise ValueError("Invalid curve data")
    paths = [vertices[i:j].tolist() for i, j in zip(offsets, offsets[1:])]
    return [paths[i:i+2] for i in range(0, len(paths), 2)]


def crop_manual_errors(field, individual=False):
    """Project samples into the annotated CT plane, in the original 900 x 500 frame."""
    with np.load(f'{PREFIX}_manual_pose_1.npz') as f:
        if not np.all(f['shapes'] == field.shape[:2]):
            raise ValueError('Input must match the annotation frame')
        xp, yp = f['points1'], f['points2']
        pairs = read_curves(f)
        xc, yc = [np.array([sample_curve(pair[i], 64) for pair in pairs]) for i in range(2)]
        p = Pose.from_6dof(f['pose'])
    plane = plane_coords(field.shape[:2], p.center, p.rotation.as_matrix())
    proj = em.project(field_tensor(plane), field_tensor(field))[0].numpy()

    def transfer(points):
        return np.stack([map_coordinates(axis, np.moveaxis(points, -1, 0), order=1,
                                         mode='nearest') for axis in proj], axis=-1)

    errors = (np.linalg.norm(transfer(xp) - yp, axis=1), curve_error(transfer(xc), yc))
    return errors if individual else tuple(map(np.median, errors))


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

def evaluate(case,args):
    """Score predicted coordinates against the images and available labels."""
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
    np.save(folder/'edges.npy',edge)
    rows=[]
    for method in args.methods:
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
            if case==REAL and Path(f'{PREFIX}_manual_pose_1.npz').exists():
                row.update(landmarks(q,stem))
        rows.append(row)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+')
    p.add_argument('--methods',nargs='+',choices=CORE,default=METHODS)
    p.add_argument('--output',type=Path)
    p.add_argument('--targets',type=Path,help='Independent TIFF targets in case,h,w,row,col,depth CSV')
    for k,val in dict(radius=RADIUS,bins=BINS,threads=2).items():
        p.add_argument('--'+k,type=type(val),default=val)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    rows=[]
    for case in a.cases or [REAL]:
        rows.extend(evaluate(case,a))
        print(case,len(rows),flush=True)
    df=pd.DataFrame(rows)
    dest=a.output or ROOT/(('subset' if a.cases or a.methods!=METHODS else 'core')+'.csv')
    df.to_csv(dest,index=False)
if __name__=='__main__':
    main()
