"""Whole-section visual checks and paired effects of the frozen Edge MIND term."""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.ndimage import binary_dilation
from plot_benchmark import draw_grid, INK, TEAL, ORANGE, CYAN, GRID, DPI
from multisection import ev, OUT, FOCUS, ab

FIG=ev.BASE/'figure/multisection'
LABEL={'fft':'FFT4 plane','unit_mse':'1.00 MSE','no_edge':'0.30 MSE','full':'Full blend'}
METRICS=[('dice','Dice ↑',1),('nmi','NMI ↑',1),('nmi_tissue','Tissue NMI ↑',1),
         ('edge_f1','Edge F1 ↑',1),('eta2','Gene η² ↑',1),
         ('sdLogJ','sdLogJ ↓',1),('bend','Bending × 10⁴ ↓',1e4)]

def save(fig,name,dpi):
    FIG.mkdir(parents=True,exist_ok=True)
    path=FIG/f'{name}.png'
    fig.savefig(path,dpi=dpi,bbox_inches='tight',pad_inches=.16,facecolor='white')
    plt.close(fig)
    return path

def dots(df,suite,dpi):
    focus=suite=='focus'
    names=FOCUS if focus else sorted(df.case.unique())
    methods=['no_edge','unit_mse'] if focus else ['no_edge','z100']
    base='full' if focus else 'fft4'
    fig,axes=plt.subplots(1,len(METRICS),figsize=(15.8,4.9 if focus else 10.8),sharey=True)
    fig.subplots_adjust(left=.087,right=.99,top=.75 if focus else .87,bottom=.17 if focus else .085,wspace=.16)
    fig.suptitle('What changes when Edge MIND is added?' if focus else 'How consistent are the changes across the cohort?',
                 x=.03,y=.985,ha='left',fontsize=18,weight='bold',color=INK)
    y=np.arange(len(names))
    for ax,(metric,title,scale) in zip(axes,METRICS):
        wide=df.pivot(index='case',columns='method',values=metric).loc[names]
        if focus:
            ax.axhspan(5.5,6.5,color='#e9eff5')
        else:
            ax.axhspan(14.5,29.5,color='#eff4f8')
        ax.axvline(0,lw=1.1,color=INK,zorder=2)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d7e0e8',lw=.6)
        extent=0
        for m,c,marker,offset in zip(methods,[TEAL,ORANGE],['o','D'],[-.14,.14]):
            delta=(wide[base]-wide[m])*scale
            extent=max(extent,abs(delta).max())
            ax.hlines(y+offset,0,delta,color=c,alpha=.6,lw=1.4)
            ax.scatter(delta,y+offset,color=c,s=29 if focus else 17,marker=marker,zorder=4)
        bound=max(extent,1e-5)*1.14
        ax.set_xlim(-bound,bound)
        ax.set_xticks([-extent,0,extent],[f'{-extent:.2g}','0',f'{extent:.2g}'])
        ax.set_title(title,fontsize=11,weight='bold',color=INK,pad=11)
        ax.set_yticks(y,[n[-2:] if focus else n for n in names])
        ax.tick_params(length=0,labelsize=9,pad=5,labelcolor=INK)
        ax.spines[:].set_visible(False)
        ax.set_ylim(len(names)-.5,-.5)
    labels=['Blend minus 0.30 MSE  ·  isolated Edge MIND term',
            'Blend minus 1.00 MSE  ·  replacement' if focus else 'FFT4 blend minus fixed-depth blend  ·  start']
    fig.legend(handles=[Line2D([],[],color=c,marker=mk,ls='',label=lab,markersize=7)
        for lab,c,mk in zip(labels,[TEAL,ORANGE],['o','D'])],loc='upper left',
        bbox_to_anchor=(.023,.917 if focus else .951),frameon=False,ncol=2,fontsize=11)
    note='Full resolution   /   shaded row is the 3B development case' if focus else '4 × 4 pooled training   /   shaded rows are series 0040243'
    fig.text(.03,.02,note+'     •     Positive differences lie to the right. Arrows indicate the preferred direction.',color=INK,fontsize=10)
    return save(fig,suite+'_pairs',dpi)

def section(df,case,dpi,stride):
    folder=ab.OUT/case
    rows=df[df.case==case].set_index('method')
    edge=binary_dilation(np.load(folder/'edges.npy'))
    halo=binary_dilation(edge)
    fig,axes=plt.subplots(3,4,figsize=(13.2,15.8))
    fig.subplots_adjust(top=.91,bottom=.065,left=.03,right=.97,wspace=.04,hspace=.23)
    fig.text(.035,.982,case+'    /    Full-resolution registration',color=INK,size=19,weight='bold',va='top')
    with np.load(OUT/'focus'/case/'masks.npz') as masks:
        for j,(m,name) in enumerate(LABEL.items()):
            r=rows.loc[m]
            ct=np.load(folder/f'{m}_ct.npy')
            valid=np.load(folder/f'{m}_valid.npy')
            image=np.repeat(np.clip((ct-38)/132,0,1)[...,None],3,axis=2)
            image[~valid]=[.34,.105,.225]
            image[halo]=[0,.066,.08]
            image[edge]=[.09,.94,1.]
            ax=axes[0,j]
            ax.imshow(image)
            ax.set_title(name,weight='bold',fontsize=15,pad=21,color=TEAL if m=='full' else INK)
            msg=(f'Points {r.point_mean:.1f}  /  curves {r.curve_mean:.1f} px' if case==ev.REAL
                 else f'NMI {r.nmi:.4f}   /   edge F1 {r.edge_f1:.3f}')
            ax.text(.5,1.015,msg,transform=ax.transAxes,ha='center',fontsize=10,color=INK)
            ax.axis('off')
            overlap=masks['xenium'].astype(int)+2*masks[m]
            axes[1,j].imshow(np.array([[.082,.157,.23],[.08,.86,.93],[1,.54,.18],[.82,.87,.90]])[overlap])
            axes[1,j].set_title(f'Dice {r.dice:.3f}   /   IoU {r.iou:.3f}',fontsize=11,color=INK)
            axes[1,j].axis('off')
            grid=draw_grid(axes[2,j],np.load(folder/f'{m}_coords.npy'),stride)
            axes[2,j].set_title(f'sdLogJ {r.sdLogJ:.3f}   /   folds {r.fold_pct:.3g}%',fontsize=11,color=INK)
    for y,colors,texts in [(.646,[CYAN,'#858585','#571b39'],['Xenium channel 1 edges','Resampled microCT','Outside CT crop']),
                            (.346,['#14dbed','#ff8a2e','#d1dee6','#15283b'],['Xenium only','CT only','Both masks','Neither mask'])]:
        fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors,texts)],loc='center',
                   bbox_to_anchor=(.5,y),ncol=len(texts),frameon=False,fontsize=11)
    fig.colorbar(grid,cax=fig.add_axes([.32,.041,.36,.009]),orientation='horizontal',
                 label='Height from each fitted plane (voxels)',extend='both')
    return save(fig,case+'_grid',dpi)

def render(dpi=DPI,stride=GRID,suite='both'):
    ev.torch.set_num_threads(2)
    paths=[]
    with plt.rc_context({'font.family':'DejaVu Sans'}):
        if suite!='focus':
            paths.append(dots(pd.read_csv(OUT/'screen.csv'),'screen',dpi))
        if suite!='screen':
            df=pd.read_csv(OUT/'focus.csv')
            paths.append(dots(df,'focus',dpi))
            paths.extend(section(df,case,dpi,stride) for case in FOCUS)
    return paths

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dpi',type=int,default=DPI)
    p.add_argument('--stride',type=int,default=GRID)
    p.add_argument('--suite',choices=['both','screen','focus'],default='both')
    print(*render(**vars(p.parse_args())),sep='\n')
