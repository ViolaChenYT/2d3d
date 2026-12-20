"""Run the controlled bending comparison. No manual files are opened here."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'/'bending'
SOURCES = {'local':'bending/local', 'tune':'sample_nll_0', 'test':'sample_nll_1', 'real':'xenium_0040243_3B_ref'}
DEFAULTS = dict(stretch=.32, radius=62., seed=42, lr=.001, blocks=2, epochs=25, trace=5, rho=.1,
                jacobian=2.5, magnitude=.0005, threads=5, edge_weight=.5)
MULTIPLIERS = dict(C=.1, D=1., E=10., F=.01, G=100.)


def local_control(stretch, radius, threads):
    """An independent simulation with known, oppositely signed in-plane strains."""
    import torch
    import estimate_initial_pose as ep
    torch.set_num_threads(threads)
    vol=np.load(ROOT/'cropped_img.npy',mmap_mode='c')
    shape=(300,900)
    rot=ep.Rotation.from_euler('xyz',[7,-11,5],degrees=True).as_matrix()
    grid=ep.plane_coords(shape,[146.,462.,235.],rot)
    r,c=np.indices(shape)
    displacement=np.zeros_like(grid)
    region=np.zeros(shape,bool)
    for y,x,sign in [(105,240,1),(165,560,-1)]:
        d2=(r-y)**2+(c-x)**2
        profile=sign*stretch*(c-x)*np.exp(-d2/(2*radius**2))
        displacement+=profile[...,None]*rot[:,1]
        region |= d2 <= (1.5*radius)**2
    truth=grid+displacement
    from scipy.ndimage import map_coordinates
    ref=map_coordinates(vol,np.moveaxis(truth,-1,0),order=1,mode="nearest",output=np.float32)
    np.save(DATA/'local.npy',ref)
    np.save(DATA/'local_gt_coords.npy',truth)
    np.save(DATA/'local_regions.npy',region)
    ep.write_initial_pose(DATA/'local_fft_mind_initial_pose.npz',vol,ref,
                          fft=ep.FFTConfig(wide=True,dice_weight=0))


def start_file(dataset):
    path = DATA/f'{dataset}_start.npz'
    with np.load(ROOT/'data'/(SOURCES[dataset]+'_fft_mind_initial_pose.npz')) as f:
        keys = ['p','e1','e2','n0','volume_shape','reference_shape','pose6d']
        np.savez(path, **{k:f[k] for k in keys}, candidate_poses=f['candidate_poses'][:1])
    return path


def calibrate(rho):
    trace = np.genfromtxt(DATA/'tune_B_trace.csv',names=True,delimiter=',')
    warm = trace[trace['step']>0][:4]
    good = warm[warm['grad_bending']>0]
    if not len(good):
        raise ValueError('No nonzero bending gradients. Increase the training budget.')
    return rho*float(np.median(good['grad_similarity']/good['grad_bending']))


def epe(dataset, field):
    gt = np.load(ROOT/'data'/(SOURCES[dataset]+'_gt_coords.npy'))
    return float(np.linalg.norm(field-gt,axis=-1).mean())


def select(star, multipliers):
    rows = []
    for key in ['A','B',*multipliers]:
        field = np.load(DATA/f'tune_{key}_coords.npy')
        rows.append((key,star*multipliers.get(key,0),epe('tune',field)))
    winner = min(rows[2:],key=lambda row:row[2])
    with open(DATA/'calibration.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['key','lambda_b','mean_3d_epe'])
        writer.writerows(rows)
    locked = dict(reference=star,selected=winner[0],lambda_b=winner[1])
    (DATA/'selection.json').write_text(json.dumps(locked,indent=2)+'\n')
    print(locked,flush=True)
    return winner[0]


def run(dataset, key, coefficient, opts):
    volume = 'data/xenium_0040243_3B_volume.npy' if dataset=='real' else 'cropped_img.npy'
    command = [sys.executable,'-u','train.py','--volume_path',volume,
               '--reference_path','data/'+SOURCES[dataset]+'.npy',
               '--initial_pose_path',str(DATA/f'{dataset}_start.npz'),
               '--loss','mind','--edge_mode','warped','--edge_weight',str(opts.edge_weight),
               '--output_name',f'bending/{dataset}_{key}','--seed',str(opts.seed),
               '--alt_iters',str(opts.blocks),'--epochs_per_alt',str(opts.epochs),
               '--sigma_start','0','--lr',str(opts.lr),'--device','cpu','--patience','0',
               '--log_every','5','--trace_every',str(opts.trace),
               '--lambda_v',str(opts.magnitude if key=='A' else 0),
               '--lambda_b',str(coefficient),'--lambda_J',str(opts.jacobian)]
    env = dict(os.environ, OMP_NUM_THREADS=str(opts.threads), MPLBACKEND='Agg')
    print(dataset,key,coefficient,flush=True)
    with open(DATA/f'{dataset}_{key}.log','w') as log:
        subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name,value in DEFAULTS.items():
        parser.add_argument('--'+name,type=type(value),default=value)
    parser.add_argument('--multipliers',nargs=5,type=float,default=list(MULTIPLIERS.values()))
    opts=parser.parse_args()
    if opts.trace<1 or opts.rho<=0 or min(opts.multipliers)<=0:
        parser.error('Positive trace period, gradient ratio and multipliers required')
    multipliers=dict(zip(MULTIPLIERS,opts.multipliers))
    DATA.mkdir(exist_ok=True)
    (ROOT/'figure'/'bending').mkdir(exist_ok=True)
    local_control(opts.stretch,opts.radius,opts.threads)
    for dataset in SOURCES:
        start_file(dataset)
    run('tune','B',0,opts)
    star=calibrate(opts.rho)
    weights={'A':0,'B':0,**{k:m*star for k,m in multipliers.items()}}
    for key,w in weights.items():
        if key!='B':
            run('tune',key,w,opts)
    select(star,multipliers)
    for dataset in ['test','local','real']:
        for key,w in weights.items():
            run(dataset,key,w,opts)


if __name__=='__main__':
    main()
