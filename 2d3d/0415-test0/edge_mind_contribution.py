"""Compare the FFT4 blend with both MSE controls on every annotated pair."""
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib import patheffects
from fft4_loss_ablation import OUT, FIG, REAL, REPEATS, DATA, ROOT
from analyze_fft4_ablation import SEED, POINTS, CURVES, score_case
from plot_fft4_ablation import overlay, legend, save, heatmap, INK, TEAL, ORANGE, DPI
from annotate_landmarks import read_curves, sample_curve

ARMS=['unit_mse','no_edge','full']
NAMES=['MSE × 1.00','MSE × 0.30','70/30 blend']
SEEDS=[SEED]+REPEATS
MARKS=POINTS+CURVES

def score():
    original=pd.read_csv(OUT/'scores.csv')
    original=original[original.case.eq(REAL)&original.method.isin(ARMS)]
    rows=[]
    for seed in REPEATS:
        # score_case also checks that the baseline uses the exact same starting pose.
        rows.extend(score_case(REAL,seed,OUT/f'seed_{seed}',['full','unit_mse']))
    extra=pd.DataFrame(rows)
    for seed in REPEATS:
        def reference(d):
            return d.loc[d.seed.eq(seed)&d.method.eq('full'),MARKS].values
        np.testing.assert_allclose(reference(original),reference(extra),atol=1e-5)
    d=pd.concat([original,extra[extra.method.eq('unit_mse')]],ignore_index=True)
    assert len(d)==9 and not d.duplicated(['seed','method']).any()
    gains=[]
    for seed in SEEDS:
        v=d[d.seed.eq(seed)].set_index('method')
        for arm in ARMS[:-1]:
            g=v.loc[arm,MARKS].astype(float)-v.loc['full',MARKS].astype(float)
            row=dict(seed=seed,control=arm,point_gain=g[POINTS].mean(),curve_gain=g[CURVES].mean(),
                     mean_gain=g.mean(),median_gain=g.median(),improved=(g>0).sum(),
                     f1_gain=v.at['full','edge_f1']-v.at[arm,'edge_f1'],
                     **g.to_dict())
            np.testing.assert_allclose(row['mean_gain'],v.at[arm,'balanced_px']-v.at['full','balanced_px'])
            gains.append(row)
    d.to_csv(OUT/'edge_comparison.csv',index=False)
    pd.DataFrame(gains).to_csv(OUT/'edge_gains.csv',index=False)

def render(dpi=DPI):
    FIG.mkdir(exist_ok=True,parents=True)
    d=pd.read_csv(OUT/'edge_comparison.csv')
    gains=pd.read_csv(OUT/'edge_gains.csv')
    first=d[d.seed==SEED].set_index('method')
    fig,axes=plt.subplots(1,4,figsize=(15.8,6.1),gridspec_kw={'width_ratios':[1,1,1,1.15]})
    for ax,arm,name in zip(axes,ARMS,NAMES):
        overlay(ax,arm,first.loc[arm],name)
    ax=axes[-1]
    colors=[INK,ORANGE,TEAL]
    for i,seed in enumerate(SEEDS):
        vals=d[d.seed==seed].set_index('method').loc[ARMS,'balanced_px']
        ax.plot(vals,[i]*3,color='#bbc9d4',lw=1.7,zorder=1)
        for j,x in enumerate(vals):
            ax.scatter(x,i,s=68,marker=['o','s','D'][j],color=colors[j],edgecolor='white',zorder=3)
    ax.set_yticks(range(3),[f'Seed {s}' for s in SEEDS])
    ax.set_ylim(2.5,-.5)
    ax.grid(axis='x',alpha=.2)
    ax.set_xlabel('Mean projected error (px)')
    ax.set_title('All 14 annotations',fontsize=14,pad=20,weight='bold',color=INK)
    ax.spines[['top','left','right']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    handles=[plt.Line2D([],[],ls='',marker=m,color=c,label=l) for m,c,l in zip(['o','s','D'],colors,NAMES)]
    ax.legend(handles=handles,ncol=1,frameon=False,loc='lower center',bbox_to_anchor=(.5,-.33),fontsize=9)
    fig.subplots_adjust(left=.015,right=.99,top=.84,bottom=.18,wspace=.23)
    ax.set_position([.755,.208,.225,.61])
    legend(fig,.078)
    save(fig,'edge_comparison',dpi)

    fig=plt.figure(figsize=(15,6.1))
    left=fig.add_axes([.01,.04,.26,.88])
    img=np.load(ROOT/REAL/'channel1.npy')
    left.imshow(img,cmap='gray',vmin=np.percentile(img,2),vmax=np.percentile(img,99.7))
    left.set_title('3B  /  Xenium channel 1',weight='bold',color=INK)
    left.axis('off')
    with np.load(DATA/'xenium_0040243_3B_manual_pose_1.npz') as z:
        p=z['points1']+[0,50]
        curves=[sample_curve(pair[0],64)+[0,50] for pair in read_curves(z)]
    for i,line in enumerate(curves):
        left.plot(line[:,1],line[:,0],color='#ffb63b',lw=1.5)
        r,c=line[len(line)//2]
        left.text(c+8,r-7,CURVES[i],color='#ffcb67',weight='bold',
                  path_effects=[patheffects.withStroke(linewidth=2,foreground='black')])
    for key,(r,c) in zip(POINTS,p):
        left.scatter(c,r,s=32,color='#13e3f2',edgecolor='black')
        left.text(c+7,r-7,key,color='#13e3f2',weight='bold',
                  path_effects=[patheffects.withStroke(linewidth=2,foreground='black')])
    for j,(arm,title) in enumerate(zip(ARMS,['Standard MSE (1.00) minus blend','Fixed MSE (0.30) minus blend'])):
        ax=fig.add_axes([.335,.575-.395*j,.65,.245])
        v=gains[gains.control==arm].set_index('seed').loc[SEEDS,MARKS]
        v.loc['Mean']=v.mean()
        v.index=['Seed '+str(s) for s in SEEDS]+['Mean']
        im=heatmap(ax,v,25)
        ax.axvline(6.5,color='white',lw=3)
        ax.axhline(2.5,color=INK,lw=1)
        ax.set_title(title,weight='bold',pad=12,color=INK)
    fig.colorbar(im,cax=fig.add_axes([.48,.082,.36,.02]),orientation='horizontal',extend='both',
                 label='Projected error reduction (px)   ·   positive favors blend')
    save(fig,'edge_locations',dpi)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot-only',action='store_true')
    parser.add_argument('--dpi',type=int,default=DPI)
    args=parser.parse_args()
    torch.set_num_threads(2)
    if not args.plot_only:
        score()
    render(args.dpi)
