"""3B loss and regularization comparison at the historical FFT4 pose."""
import argparse
import json
from types import SimpleNamespace
import numpy as np
import torch
import run_benchmark as bench
from prepare_benchmark import REAL, DATA, BASE, inputs
from fft4_loss_ablation import DEFAULTS
OUT=DATA/'paper_ablation'
FIG=BASE/'figure/paper_ablation'
NEW={'mse_only':'mse','edge_only':'edge_only'}

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation
from prepare_benchmark import RAW
from eval_coords import evaluate, RADIUS, BINS

ARCH=DATA/'fft4_loss_ablation'
ARMS={
    'fft':('Rigid plane',0,0,0,0),
    'mse_only':('MSE only',0,1,0,0),
    'edge_only':('Edge MIND only',1,0,0,0),
    'neither':('Mixed loss only',.7,.3,0,0),
    'unit_mse':('MSE + penalties',0,1,2.5,1),
    'unit_edge':('Edge MIND + penalties',1,0,2.5,1),
    'full':('Full objective',.7,.3,2.5,1)}
DPI=360
INK='#192e41'
TEAL='#006f67'
SLATE='#8399af'
BLUE='#335d85'
OCHRE='#b45226'

def folder(key):
    return (OUT if key in NEW else ARCH)/REAL

def score():
    opts=SimpleNamespace(methods=list(NEW),bins=BINS,radius=RADIUS,targets=None)
    fresh=pd.DataFrame(evaluate(REAL,False,opts,field_root=OUT))
    fresh.to_csv(OUT/'unregularized.csv',index=False)

def results():
    cached=pd.read_csv(ARCH/'scores.csv')
    cached=cached[(cached.case==REAL)&(cached.seed==42)]
    rows=pd.concat([cached,pd.read_csv(OUT/'unregularized.csv')]).set_index('method')
    rows=rows.loc[list(ARMS)].copy()
    pose=json.loads((ARCH/REAL/'full.json').read_text())['pose']
    for key,(title,*weights) in ARMS.items():
        m=json.loads((folder(key)/f'{key}.json').read_text())
        np.testing.assert_allclose(m['pose'],pose)
        np.testing.assert_allclose(m['weights'],weights)
        cfg=m.get('config',m)
        assert all(cfg[k]==DEFAULTS[k] for k in ['steps','lr','seed','stride'])
        rows.loc[key,['edge_w','mse_w','jac_w','bend_w']]=weights
        for prefix,name in [('P','point_mean'),('C','curve_mean')]:
            np.testing.assert_allclose(rows.loc[key,name],np.mean([rows.loc[key,f'{prefix}{i}'] for i in range(1,8)]))
    rows['mean_px']=(rows.point_mean+rows.curve_mean)/2
    cols=['edge_w','mse_w','jac_w','bend_w','point_mean','curve_mean','mean_px','below_half_pct','fold_pct']
    assert np.isfinite(rows[cols]).all().all()
    t=rows[cols].rename(index={k:v[0] for k,v in ARMS.items()}).rename_axis('Condition').reset_index()
    t.columns=['Condition','Edge MIND','MSE','Jacobian','Bending','Points','Curves','Mean ↓','Compressed %','Fold %']
    return t

def save(fig,stem,dpi):
    for ext in ('pdf','png'):
        fig.savefig(FIG/f'{stem}.{ext}',dpi=dpi,facecolor='white')
    plt.close(fig)

def alignment(t,dpi):
    raw=np.load(RAW/f'{REAL}-avg-rough-aligned-z500.npy',mmap_mode='r')[100:1000,200:800]
    fig,axs=plt.subplots(2,4,figsize=(10.6,9.35))
    fig.subplots_adjust(left=.017,right=.983,top=.94,bottom=.10,wspace=.036,hspace=.20)
    edge=binary_dilation(np.load(ARCH/REAL/'edges.npy'))
    halo=binary_dilation(edge)
    order=[None,'mse_only','edge_only','neither','fft','unit_mse','unit_edge','full']
    for i,(ax,key) in enumerate(zip(axs.flat,order)):
        ax.axis('off')
        if key is None:
            lo,hi=np.percentile(raw,[1,99.7])
            ax.imshow(raw,cmap='gray',vmin=lo,vmax=hi,interpolation='none')
            title,sub='Xenium average','Input section 0040243-3B'
        else:
            r=t.iloc[list(ARMS).index(key)]
            p=folder(key)
            ct=np.load(p/f'{key}_ct.npy')
            valid=np.load(p/f'{key}_valid.npy')
            rgb=np.repeat(np.clip((ct.astype(float)-38)/132,0,1)[...,None],3,axis=-1)
            rgb[~valid]=[.34,.105,.225]
            rgb[halo]=[0,.066,.08]
            rgb[edge]=[.09,.94,1.]
            ax.imshow(rgb,interpolation='none')
            title=r.Condition
            sub=f'Points {r.Points:.1f}   /   Curves {r.Curves:.1f} px'
        ax.set_title(f'({chr(97+i)})  {title}',pad=17,fontsize=10.2,weight='bold',
                     color=TEAL if key=='full' else INK)
        ax.text(.5,1.015,sub,transform=ax.transAxes,ha='center',fontsize=8.5,color=INK)
    fig.legend(handles=[Line2D([],[],color='#0acede',lw=2,label='Xenium channel 1 edges'),
                Patch(color='#888888',label='Resampled microCT'),Patch(color='#571b39',label='Outside microCT')],
               ncol=3,loc='center',bbox_to_anchor=(.5,.073),frameon=False,fontsize=9)
    fig.text(.5,.042,'Mixed loss = 0.30 × standardized MSE + 0.70 × warped Edge MIND',ha='center',fontsize=9.2,color=INK)
    fig.text(.5,.018,'Full objective = mixed loss + 2.50 × Jacobian barrier + 1.00 × bending energy',ha='center',fontsize=9.2,color=TEAL,weight='bold')
    save(fig,'alignments',dpi)

def clean(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',lw=.5,color='#dfe5eb')
    ax.tick_params(length=0,labelsize=8,colors=INK,pad=4)
    ax.axvline(0,color='#8191a1',lw=.7)

def bars(t,dpi):
    fig,axes=plt.subplots(1,2,figsize=(7.35,2.88),gridspec_kw={'width_ratios':[1.1,1]})
    fig.subplots_adjust(left=.226,right=.99,top=.86,bottom=.105,wspace=.15)
    for j,(ax,name,title) in enumerate(zip(axes,['Mean ↓','Compressed %'],['Mean projected error (px) ↓','Compressed grid cells (%) ↓'])):
        clean(ax)
        vals=t[name].to_numpy()
        for i,v in enumerate(vals):
            color=TEAL if i==6 else '#68737e' if i==0 else SLATE if i<4 else BLUE
            ax.barh(i,v,height=.57,color=color)
            ax.annotate(f'{v:.2f}',(v,i),xytext=(3,0),textcoords='offset points',va='center',
                        color=TEAL if i==6 else INK,fontsize=8,weight='bold' if i==6 else 'normal')
        for y in [.5,3.5]:
            ax.axhline(y,color='#d8e1e9',lw=.6)
        ax.set(xlim=(0,max(vals)*1.26),ylim=(6.54,-.54),yticks=range(7),
               yticklabels=t.Condition if not j else ['']*7)
        ax.set_title(title,loc='left',color=INK,weight='bold',fontsize=9.5,pad=7)
        ax.get_yticklabels()[-1].set_weight('bold')
        ax.get_yticklabels()[-1].set_color(TEAL)
    save(fig,'errors',dpi)

def paired(dpi):
    from repeat_3b import matched, TERMS
    _,d=matched()
    means=d.mean().sort_values(ascending=False)
    keys=list(means.index)
    fig,ax=plt.subplots(figsize=(5.95,2.1))
    fig.subplots_adjust(left=.198,right=.985,bottom=.25,top=.97)
    clean(ax)
    labels=[TERMS[k] for k in keys]
    for i,key in enumerate(keys):
        gain=d[key].mean()
        positive=gain>=0
        color=TEAL if positive else OCHRE
        ax.barh(i,gain,height=.54,color=color)
        ax.annotate(f'{gain:+.2f}'.replace('-', '−'),(gain,i),
                    xytext=(4 if positive else -4,0),textcoords='offset points',
                    ha='left' if positive else 'right',va='center',
                    weight='bold',fontsize=9,color=color)
    pad=max(1.,means.abs().max())*.24
    ax.set(yticks=range(len(keys)),yticklabels=labels,ylim=(len(keys)-.5,-.5),
           xlim=(min(0.,means.min())-pad,max(0.,means.max())+pad))
    ax.set_xlabel('Mean reduction in projected error (px)',fontsize=9,color=INK,labelpad=4)
    save(fig,'term_gains',dpi)

def render(dpi=DPI):
    FIG.mkdir(exist_ok=True,parents=True)
    t=results()
    t.to_csv(OUT/'comparison.csv',index=False)
    with plt.rc_context({'pdf.fonttype':42,'font.family':'DejaVu Sans'}):
        alignment(t,dpi)
        bars(t,dpi)
        paired(dpi)

def train(args):
    x,v,pose,scale=inputs(REAL)
    opts=SimpleNamespace(**dict(DEFAULTS,jac=0.,bend=0.,threads=args.threads))
    for key,method in NEW.items():
        path=OUT/REAL
        if (path/f'{key}.json').exists() and (path/f'{key}_coords.npy').exists() and not args.refit:
            continue
        q=bench.fit(x,v,pose,scale,method,opts,False)
        bench.save(path,key,q,x.shape,dict(**vars(opts),method=method,pose=pose.as_6dof().tolist(),
            weights=[int(method=='edge_only'),int(method=='mse'),0,0]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--threads',type=int,default=bench.THREADS)
    p.add_argument('--refit',action='store_true')
    p.add_argument('--train',action='store_true')
    p.add_argument('--score',action='store_true')
    p.add_argument('--dpi',type=int,default=DPI)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    if args.refit or args.train:
        train(args)
    if args.score or args.train or args.refit:
        score()
    render(args.dpi)

if __name__=='__main__':
    main()
