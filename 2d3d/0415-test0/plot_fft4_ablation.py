"""Visualize paired changes in error with a fixed FFT4 initialization."""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation
from analyze_fft4_ablation import (OUT, REAL, SIM, TERMS, POINTS, CURVES, SEED, REPEATS, LABEL)
from fft4_loss_ablation import FIG, DELETIONS
from plot_benchmark import draw_grid, INK, TEAL, ORANGE, CYAN, DPI, GRID

DIVERGE=LinearSegmentedColormap.from_list('signed_change',[ORANGE,'#f7f8fb',TEAL])
GOLD='#d4921b'
COLORS=[INK,TEAL,GOLD]

def save(fig,key,dpi):
    fig.savefig(FIG/f'{key}.png',bbox_inches='tight',pad_inches=.18,dpi=dpi,facecolor='white')
    plt.close(fig)

def stage_view(df,dpi):
    fig,axes=plt.subplots(1,4,figsize=(14,5.6))
    fields=['flat','fixed','fft','full']
    labels=['Flat plane','Flat + MJB','FFT4 plane','FFT4 + MJB']
    for ax,key,title in zip(axes,fields,labels):
        overlay(ax,key,df.loc[key],title)
    legend(fig,.035)
    fig.subplots_adjust(left=.02,right=.98,wspace=.04,top=.865,bottom=.09)
    save(fig,'stages',dpi)

def legend(fig,mid):
    fig.legend(handles=[Line2D([],[],lw=4,color=CYAN,label='Channel 1 edges'),
        Patch(color='#898989',label='Resampled microCT'),Patch(color='#571a3b',label='Outside CT')],
        frameon=False,ncol=3,bbox_to_anchor=(.5,mid),loc='center')

def overlay(ax,key,row,title):
    path=OUT/REAL
    ct=np.load(path/f'{key}_ct.npy')
    valid=np.load(path/f'{key}_valid.npy')
    edge=binary_dilation(np.load(path/'edges.npy'))
    img=np.repeat(np.clip((ct-38)/132,0,1)[...,None],3,axis=-1)
    img[~valid]=[.34,.105,.225]
    img[binary_dilation(edge)]=[0,.066,.08]
    img[edge]=[.09,.94,1.]
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(title,pad=23,color=TEAL if key=='full' else INK,weight='bold',size=14)
    ax.text(.5,1.015,f'Mean · points {row.point_mean:.1f} / curves {row.curve_mean:.1f} px',
            transform=ax.transAxes,ha='center',fontsize=9.6)

def grid_view(df,dpi,stride):
    fig,axes=plt.subplots(2,5,figsize=(16,10))
    for j,key in enumerate(['full']+DELETIONS):
        overlay(axes[0,j],key,df.loc[key],LABEL[key])
        grid=draw_grid(axes[1,j],np.load(OUT/REAL/f'{key}_coords.npy'),stride)
        axes[1,j].set_title(f"Area < 0.5 · {df.loc[key,'below_half_pct']:.2f}%",fontsize=10)
    fig.subplots_adjust(left=.02,right=.98,wspace=.06,hspace=.25,top=.92,bottom=.11)
    legend(fig,.53)
    fig.colorbar(grid,cax=fig.add_axes([.335,.072,.33,.012]),orientation='horizontal',
                 label='Signed height above fitted plane (voxels)',extend='both')
    save(fig,'deletions_grid',dpi)

def impact(real,dpi):
    order=real.groupby('component').balanced_px.mean().sort_values(ascending=False).index
    ys=np.arange(len(order))
    fig,axes=plt.subplots(1,3,figsize=(13.2,4.55),sharey=True)
    for ax,key,title in zip(axes,['point_mean','curve_mean','balanced_px'],
                             ['Points','Curves','Equal-weight mean']):
        data=real.pivot(index='component',columns='seed',values=key).loc[order]
        ax.axvline(0,color='#94a4b4',lw=1.2)
        ax.grid(axis='x',color='#e4ebf2',lw=.8)
        avg=data.mean(axis=1).to_numpy()
        ax.barh(ys,avg,height=.65,color=[TEAL if a>=0 else ORANGE for a in avg],alpha=.19)
        for d,seed,color in zip([-.15,0,.15],[SEED]+REPEATS,COLORS):
            ax.scatter(data[seed],ys+d,color=color,s=52,edgecolor='white',linewidth=.7,zorder=4,
                       label=f'Seed {seed}')
        ax.set_yticks(ys,order)
        ax.set_title(title,pad=12,weight='bold')
        ax.set_ylim(3.6,-.6)
        ax.set_xlabel('Error reduction (px)')
        lim=real[['point_mean','curve_mean','balanced_px']].to_numpy()
        ax.set_xlim(min(0,lim.min())-1,lim.max()+1)
        ax.spines[['left','right','top']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=7)
    fig.legend(handles=axes[0].get_legend_handles_labels()[0]+[
        Patch(facecolor=TEAL,alpha=.25,label='Mean benefit'),
        Patch(facecolor=ORANGE,alpha=.25,label='Mean harm')],
        loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1))
    save(fig,'impact',dpi)

def heatmap(ax,data,limit,format_spec='.1f'):
    im=ax.imshow(data,cmap=DIVERGE,aspect='auto',vmin=-limit,vmax=limit)
    ax.set_xticks(np.arange(len(data.columns)),data.columns)
    ax.set_yticks(np.arange(len(data)),data.index)
    ax.tick_params(length=0,pad=7)
    ax.xaxis.tick_top()
    for (i,j),val in np.ndenumerate(data.to_numpy()):
        ax.text(j,i,format(val,'+'+format_spec),ha='center',va='center',
                color='white' if abs(val)>.70*limit else INK,fontsize=9.6)
    ax.spines[:].set_visible(False)
    return im

def paired_map(real,dpi):
    fig,ax=plt.subplots(figsize=(13.5,3))
    data=real[real.seed==SEED].set_index('component').loc[list(TERMS.values()),POINTS+CURVES]
    im=heatmap(ax,data,20)
    ax.axvline(6.5,color='white',lw=4)
    fig.colorbar(im,ax=ax,orientation='horizontal',aspect=65,pad=.08,shrink=.57,
                 label='Error reduction (px) from including the term',extend='both')
    save(fig,'pairs',dpi)

def simulation_map(sim,dpi):
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.2))
    for ax,metric,title in zip(axes,['mean','p95'],['Mean distance','95th percentile']):
        d=sim.pivot(index='component',columns='case',values=metric).loc[list(TERMS.values()),SIM]
        d.columns=['Warp 0','Warp 1','Reversed']
        im=heatmap(ax,d,10,'.2f')
        ax.set_title(title,pad=16,weight='bold')
    fig.subplots_adjust(wspace=.44,bottom=.29)
    fig.colorbar(im,cax=fig.add_axes([.32,.16,.4,.035]),orientation='horizontal',extend='both',
                 label='Error reduction (voxels) from including the term')
    save(fig,'simulations',dpi)

def render(dpi=DPI,stride=GRID):
    FIG.mkdir(exist_ok=True,parents=True)
    d=pd.read_csv(OUT/'scores.csv')
    delta=pd.read_csv(OUT/'effects.csv')
    terms=delta[delta.component.isin(TERMS.values())]
    real=terms[terms.case==REAL]
    primary=d[(d.case==REAL)&(d.seed==SEED)].set_index('method')
    with plt.rc_context({'font.size':11,'text.color':INK,'axes.labelcolor':INK,'axes.titlecolor':INK}):
        stage_view(primary,dpi)
        grid_view(primary,dpi,stride)
        impact(real,dpi)
        paired_map(real,dpi)
        simulation_map(terms[terms.case!=REAL],dpi)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dpi',type=int,default=DPI)
    p.add_argument('--stride',type=int,default=GRID)
    args=p.parse_args()
    render(args.dpi,args.stride)
