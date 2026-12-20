"""Recreate the unimodal microCT bootstrap figure from the updated registration."""
import argparse
import csv
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from scipy.ndimage import map_coordinates
from prepare_benchmark import BASE, DATA, volume
import run_benchmark as training

CASE = 'nll1'
FIGURE = BASE / 'figure/bootstrap_updated'
TRAIN = dict(steps=training.STEPS, lr=training.LR, seed=training.SEED,
             bend=training.BEND, jac=training.JAC, edge=training.EDGE, stride=training.STRIDE)

def plot(target, reconstruction, predicted, truth, base, *, mse_only=False, steps=training.STEPS):
    fig = plt.figure(figsize=(16,9), facecolor='white')
    title = 'Simulation - microCT bootstrapping (unimodal) - results'
    if mse_only:
        title = f'Unimodal microCT bootstrapping — MSE only, {steps:,} steps'
    fig.text(.045,.93,title,fontsize=29)
    fig.add_artist(plt.Line2D([.044,.96],[.90,.90],transform=fig.transFigure,color='.5',lw=.6))
    fig.text(.25,.86,'Residual Deformation (over reference plane)',ha='center',fontsize=17)
    for x,label in zip([.168,.338],['Model Predicted','Ground Truth']):
        fig.text(x,.805,label,ha='center',fontsize=17)
    for i,component in enumerate(['row','col','depth']):
        y=.655-i*.14
        fig.text(.012,y+.044,'Axis '+'XYZ'[i],fontsize=16)
        fields=[coords[...,i]-base[...,i] for coords in (predicted,truth)]
        bound=max(np.abs(f).max() for f in fields)
        for x,field,name in zip([.085,.255],fields,['Predicted','Ground truth']):
            ax=fig.add_axes([x,y,.165,.105])
            im=ax.imshow(field,cmap='RdBu_r',vmin=-bound,vmax=bound)
            ax.set_title(f'Residual {name} — {component} axis',fontsize=7,pad=2)
            ax.axis('off')
        cb=fig.colorbar(im,cax=fig.add_axes([.425,y,.006,.105]))
        cb.ax.tick_params(labelsize=7)
        cb.set_label('voxels',fontsize=7)
    norm=Normalize(target.min(),target.max(),clip=True)
    for y,img,label in zip([.59,.33],[target,reconstruction],['Input Image (Ground Truth)','Reconstruction (Predicted)']):
        ax=fig.add_axes([.57,y,.33,.205])
        ax.imshow(img,cmap='gray',norm=norm)
        ax.set_title(label,fontsize=18,pad=4)
        ax.axis('off')
    fig.text(.32,.28,'3D Positioning - Predicted (left) / Ground Truth (right)',ha='center',fontsize=18)
    ranges=[(min(q[...,i].min() for q in [predicted,truth]),max(q[...,i].max() for q in [predicted,truth])) for i in [1,0,2]]
    for x,q,img in zip([.02,.495],[predicted,truth],[reconstruction,target]):
        # A wide orthographic inset keeps col, row and depth in the slide's order.
        ax=fig.add_axes([x,-.144,.45,.55],projection='3d',computed_zorder=False)
        r,c,z=q[::5,::5].transpose(2,0,1)
        ax.plot_surface(c,r,z,facecolors=plt.cm.gray(norm(img[::5,::5])),rstride=1,cstride=1,shade=False,linewidth=0)
        for row in np.unique(np.r_[np.arange(0,q.shape[0],50),q.shape[0]-1]):
            ax.plot(*q[row].T[[1,0,2]],color='red',lw=.65,zorder=4)
        for col in np.unique(np.r_[np.arange(0,q.shape[1],50),q.shape[1]-1]):
            ax.plot(*q[:,col].T[[1,0,2]],color='green',lw=.65,zorder=4)
        ax.set(xlim=ranges[0],ylim=ranges[1],zlim=ranges[2],xlabel='col',ylabel='row',zlabel='depth')
        ax.set_box_aspect((3,1,.6),zoom=1.24)
        ax.patch.set_alpha(0)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(plt.MaxNLocator(4))
        ax.set_aspect('auto')
        ax.set_proj_type('ortho')
        ax.view_init(18,-82)
        ax.tick_params(labelsize=7,pad=0)
    FIGURE.mkdir(exist_ok=True)
    stem = 'unimodal_mse' if mse_only else 'unimodal'
    if steps != training.STEPS:
        stem += f'_{steps}'
    for ext in ('png','pdf'):
        fig.savefig(FIGURE/f'{stem}.{ext}',dpi=160)
    plt.close(fig)

def checkpoint_errors(out,name,steps,truth,target):
    """Evaluate saved fields after optimization; all distances use CT voxels."""
    dest=out/f'{name}_{max(steps)}_errors.csv'
    with dest.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['step','mean_3d','p95_3d','depth_mae','mean_3d_intensity_le80'])
        for step in sorted(set(steps)):
            suffix = '' if step == max(steps) == training.STEPS else f'_{step}'
            coords=np.load(out/f'{name}{suffix}_coords.npy')
            delta=coords-truth
            error=np.linalg.norm(delta,axis=-1)
            writer.writerow([step,error.mean(),np.percentile(error,95),
                             np.abs(delta[...,2]).mean(),error[target<=80].mean()])
    return dest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k,v in dict(threads=training.THREADS, **TRAIN).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--checkpoints', type=int, nargs='+', default=[])
    args=p.parse_args()
    if any(step < 1 or step >= args.steps for step in args.checkpoints):
        p.error('Intermediate checkpoints must be between 1 and steps-1')
    torch.set_num_threads(args.threads)
    vol=volume(CASE)
    target=np.load(DATA/'sample_nll_1.npy')
    out=DATA/'bootstrap_updated'
    mse_only = args.edge == 0
    name = 'nll1_mse' if mse_only else 'nll1'
    def save_step(step,q):
        suffix = f'_{step}' if args.steps != training.STEPS or step != args.steps else ''
        training.save(out,name+suffix,q,target.shape,dict(vars(args),steps=step,init_xyz=[0,0,250],initialization='fixed'))
    predicted=training.fit(target,vol,None,vol.shape,'fixed',args,True,
                           checkpoints=args.checkpoints,on_checkpoint=save_step)
    save_step(args.steps,predicted)
    reconstruction=map_coordinates(vol,predicted.transpose(2,0,1),order=1,mode='nearest',output=np.float32)
    truth,base=[np.load(DATA/f'sample_nll_1_gt_{suffix}.npy') for suffix in ['coords','base_coords']]
    if args.checkpoints:
        checkpoint_errors(out,name,[*args.checkpoints,args.steps],truth,target)
    plot(target,reconstruction,predicted,truth,base,mse_only=mse_only,steps=args.steps)
    print('Mean 3D error (voxels):',np.linalg.norm(predicted-truth,axis=-1).mean(),flush=True)

if __name__=='__main__':
    main()
