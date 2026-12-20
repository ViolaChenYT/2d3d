"""Prepare averaged sections and channel 1 and select a common blind FFT pose per case."""
from pathlib import Path
import argparse
import time
import numpy as np
import torch
import estimate_initial_pose as ep
from prepare_xenium_train_input import select_reference_channels

BASE = Path(__file__).resolve().parent
DATA = BASE/'data'
ROOT = DATA/'benchmark'
RAW = BASE.parent/'0414-inspects/data'
REAL = '0040243-3B'
SIM = ['nll0','nll1','contrast']
SPACING, LEVELS, THREADS = 20, 3, 3

def cases():
    return SIM + sorted(f.name.split('-avg-')[0] for f in RAW.glob('*-avg-rough-aligned-z500.npy'))

def volume(case):
    path = BASE/'cropped_img.npy' if case in SIM else DATA/'xenium_0040243_3B_volume.npy'
    return np.load(path, mmap_mode='c')

def prepare(case, spacing, levels):
    dest = ROOT/case
    dest.mkdir(exist_ok=True,parents=True)
    vol = volume(case)
    if case in SIM:
        image = np.load(DATA/f'sample_nll_{int(case!="nll0")}.npy')
        mask = ep.section_mask(image, ep.DEFAULT_THRESHOLD)
        if case == 'contrast':
            # Invert intensity and compress contrast. No coordinate labels used.
            image = (1 - np.sqrt(image/image.max())).astype('f')
    else:
        path = RAW/f'{case}-avg-rough-aligned-z500.npy'
        ref,_ = select_reference_channels(path,'1')
        np.save(dest/'channel1.npy',ref[100:1000,200:800])
        image = np.load(path)[100:1000,250:750]
        np.savez(dest/'input_prep.npz',reference_path=str(path),row0=100,row1=1000,
                 col0=250,col1=750,downscale=1)
        mask = ep.prepared_reference_mask(dest/'input_ref.npy')
        if case == REAL:
            np.testing.assert_array_equal(np.load(path)[100:1000,250:750], np.load(DATA/'xenium_0040243_3B_ref.npy'))
    assert image.shape == vol.shape[:2]
    if case==REAL:
        with np.load(DATA/'xenium_0040243_3B_ref_fft_mind_initial_pose.npz') as archive:
            np.savez(dest/'avg_poses.npz', poses=archive['candidate_poses'],mask=mask,
                     scores=archive['candidate_fft_scores'],source='archived')
        return
    hits = ep.initial_pose_candidates(vol, image, reference_mask=mask, spacing=spacing,
                   fft=ep.FFTConfig(wide=True,dice_weight=0.,levels=levels))
    if case in SIM:
        np.save(dest/'input_ref.npy',image)
    np.savez(dest/('poses.npz' if case in SIM else 'avg_poses.npz'),poses=[h['pose6d'] for h in hits], scores=[h['score'] for h in hits],
             mask=mask,spacing=spacing,levels=levels)
    print(case, hits[0]['score'],hits[0]['pose6d'],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',default=list(dict.fromkeys(SIM+[REAL]+cases())))
    p.add_argument('--spacing',type=int,default=SPACING)
    p.add_argument('--levels',type=int,default=LEVELS)
    p.add_argument('--threads',type=int,default=THREADS)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    for name in args.cases:
        start=time.monotonic()
        prepare(name,args.spacing,args.levels)
        print('seconds',round(time.monotonic()-start,2),flush=True)

def inputs(case):
    """Full comparison grid. Returned coords are local to the returned volume."""
    if case in SIM:
        v = volume(case)
        x = np.load(ROOT/case/'input_ref.npy')
        pose = ep.Pose.from_6dof(np.load(ROOT/case/'poses.npz')['poses'][3])
        scale = v.shape
    else:
        from prepare_xenium_train_input import load_volume_crop, DEFAULT_VOLUME_PATH
        v = load_volume_crop(DEFAULT_VOLUME_PATH,0,slice(0,1013),slice(150,850),slice(400,700))
        x = np.load(RAW/f'{case}-avg-rough-aligned-z500.npy')[100:1000,200:800].copy()
        if case == REAL:
            values = np.load(DATA/'xenium_0040243_3B_ref_fft_mind_initial_pose.npz')['candidate_poses'][3]
        else:
            values = np.load(ROOT/case/'avg_poses.npz')['poses'][3]
        pose = ep.Pose.from_6dof(values)
        pose.center[:] += [100,100,0]
        scale = (900,500,300)
    return x,v,pose,np.array(scale)

if __name__ == '__main__':
    main()
