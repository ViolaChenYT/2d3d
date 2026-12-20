"""Publish the two-level FFT experiment from the saved stage scores."""
import argparse
from pathlib import Path
import os
import re
import json
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.ndimage import binary_dilation
import evaluation_report as report
import global_pose as gp
from score_fft_layers import OUT, POLICIES, sp, ev, assemble

DPI=125
FIG=sp.BASE/'figure/fft_layers'
DOC=sp.BASE/'fft_layers.md'
NAMES={'pre':'Prefilter','mind_1':'MIND · 1','mind_2':'MIND · 2',
       'fixed_1':'Fixed · 1','fixed_2':'Fixed · 2','progressive_1':'Progressive · 1',
       'progressive_2':'Progressive · 2','seed_more':'Prior seeded MIND',
       'mixed_more':'Prior seeded mix','wide_base':'Prior wide MIND'}
STEPS=list(NAMES)[:7]
LABELS=['MIND only','Fixed Dice','Progressive Dice']

def real_figure(case,rows,dpi):
    root=OUT/case
    x=np.load(sp.ROOT/case/'channel1.npy')
    query=np.clip(x/np.percentile(x,99.8),0,1)**.6
    edge=binary_dilation(np.load(ev.ms.ab.OUT/case/'edges.npy'))
    halo=binary_dilation(edge)
    fig=Figure(figsize=(13.6,17.2))
    axes=fig.subplots(3,4)
    fig.subplots_adjust(left=.025,right=.975,top=.91,bottom=.04,hspace=.235,wspace=.035)
    fig.suptitle(case+'    /    Prefilter followed by FFT levels 1 and 2',x=.035,ha='left',
                 y=.99,weight='bold',fontsize=19,color=gp.INK)
    fig.text(.035,.958,'Each panel shows the top result at that stage. Seed numbers trace it to the prefilter shortlist.',
             fontsize=12,color=gp.INK)
    for i,policy in enumerate(POLICIES):
        axes[i,0].imshow(query,cmap='gray')
        axes[i,0].axis('off')
        axes[i,0].set_title(LABELS[i]+'\nXenium channel 1',fontsize=12,weight='bold',color=gp.ACCENT)
        for j,key in enumerate(['pre',policy+'_1',policy+'_2'],1):
            ax=axes[i,j]
            r=rows.loc[key]
            ct=np.load(root/f'{key}_ct.npy')
            valid=np.load(root/f'{key}_valid.npy')
            rgb=np.repeat(np.clip((ct-38)/132,0,1)[...,None],3,axis=2)
            rgb[~valid]=[.34,.105,.225]
            rgb[halo]=[0,.066,.08]
            rgb[edge]=[.09,.94,1.]
            ax.imshow(rgb)
            mask=ev.ms.tissue_mask(ev.ms.norm01(ct))&valid
            ax.contour(mask,levels=[.5],colors=gp.ORANGE,linewidths=.85,linestyles='--')
            ax.axis('off')
            title='Prefilter    /    49 normals' if j==1 else f'FFT {j-1}    /    {r.dice_weight:.0%} Dice    /    seed {int(r.seed)}'
            detail=(f'P {r.point_mean:.1f}   C {r.curve_mean:.1f} px' if case==sp.REAL else
                    f'lower recall {r.lower_recall:.1%}' if case==sp.SECTIONS[0] else f'edge F1 {r.edge_f1:.3f}')
            ax.set_title(f'{title}\nDice {r.dice:.3f}   ·   {detail}',fontsize=10.6,color=gp.INK,weight='bold')
    gp.legend(fig,True)
    fig.savefig(FIG/f'{case}.png',dpi=dpi,bbox_inches='tight',pad_inches=.13)

def simulations(cases,rows,dpi):
    small=cases==sp.QUERIES
    fig=Figure(figsize=(14,19) if small else (16,7.8))
    axes=fig.subplots(len(cases),4)
    fig.subplots_adjust(left=.015,right=.985,top=.93 if small else .84,
                        bottom=.035 if small else .083,hspace=.28 if small else .48,wspace=.04)
    fig.suptitle(('Known planes    /    reduced voxels' if small else 'Base plane recovery    /    full-resolution voxels')
                 +'    /    MIND only',fontsize=17,weight='bold',color=gp.INK,y=.99)
    for i,c in enumerate(cases):
        v,x,m,_=sp.sample(c)
        ax=axes[i,0]
        ax.imshow(x,cmap='gray')
        gp.contour(ax,m)
        ax.set_title(c+'   /   query',fontsize=12,weight='bold',color=gp.ACCENT)
        for j,tag in enumerate(['pre','mind_1','mind_2'],1):
            row=rows.loc[(c,tag)]
            ct,valid=sp.ep.sample_slice(v,ev.coords(row,x.shape))
            ax=axes[i,j]
            ax.imshow(ct,cmap='gray')
            gp.contour(ax,m,sp.ep.section_mask(ct,sp.ep.DEFAULT_THRESHOLD)&valid)
            title=['Prefilter','FFT 1','FFT 2'][j-1]
            ax.set_title(f'{title}    /    {row.mean_vox:.2f} vox   ·   {row.rotation_deg:.1f}°',
                         weight='bold',fontsize=11,color=gp.INK)
    gp.legend(fig)
    fig.savefig(FIG/('queries.png' if small else 'simulations.png'),dpi=dpi,bbox_inches='tight',pad_inches=.13)

def render(dpi=DPI):
    FIG.mkdir(parents=True,exist_ok=True)
    rows=pd.read_csv(OUT/'results.csv').set_index(['case','method'])
    for cases in [sp.QUERIES,sp.SYN]:
        simulations(cases,rows,dpi)
    for c in sp.SECTIONS:
        real_figure(c,rows.loc[c],dpi)

def build():
    rows=pd.read_csv(OUT/'results.csv')
    assert len(rows)==140 and not rows.duplicated(['case','method']).any()
    for c in sp.CASES:
        for key,w in zip(POLICIES,[[0.,0.],[.25,.25],[.50,.25]]):
            with np.load(OUT/c/(key+'.npz')) as z:
                cfg=json.loads(str(z['config']))
                assert cfg['weights']==w and cfg['diagonal'] and cfg['level_start']==1
                assert all(cfg[k]==v for k,v in dict(beam=4,angle=8.,shift=4,depth=3,min_overlap=.85).items())
    real=rows[rows.case.isin(sp.SECTIONS)]
    assert real.groupby('case').common_pct.nunique().eq(1).all()
    tables={}
    def bystage(df):
        return df.rename(index=NAMES).rename_axis('Stage').reset_index()
    scores=real.groupby('method')[['dice','edge_f1','tissue_nmi','nmi']].mean().loc[list(NAMES)]
    b=real[real.case==sp.REAL].set_index('method')
    seven=real[real.case==sp.SECTIONS[0]].set_index('method')
    scores['3B px']=b.balanced_px
    scores['7B lower %']=100*seven.lower_recall
    tables['layers']=bystage(scores.rename(columns={'dice':'Dice','edge_f1':'Edge F1','tissue_nmi':'Tissue NMI','nmi':'NMI'}))
    q=rows[rows.case.isin(sp.QUERIES)].pivot(index='case',columns='method',values='mean_vox')[STEPS]
    q.loc['Mean']=q.mean()
    tables['clean']=q.rename(columns=NAMES).rename_axis('Query').reset_index()
    sim=rows[rows.case.isin(sp.SYN)].pivot(index='method',columns='case',values='mean_vox')
    tables['warped']=bystage(sim.loc[list(NAMES),sp.SYN].rename(columns=dict(rigid='Rigid',nll0='W0',nll1='W1')))
    grid=real.pivot(index='case',columns='method',values='dice')[STEPS]
    tables['sections']=grid.rename(columns=NAMES).rename_axis('Section').reset_index()
    for case,key in [(b,'marks'),(seven,'lower')]:
        sel=case.loc[STEPS].copy()
        sel['Prefilter rank']=sel.seed.astype(int)
        sel['FFT 1 parent']=[str(int(r.parent)) if r.level==2 else '–' for _,r in sel.iterrows()]
        sel['TIFF z']=sel.depth+400
        sel['Lower %']=100*sel.lower_recall
        cols=['Prefilter rank','FFT 1 parent','TIFF z','dice']+(['point_mean','curve_mean','balanced_px']
            if key=='marks' else ['Lower %','edge_f1','tissue_nmi'])
        tables[key]=bystage(sel[cols].rename(columns={'dice':'Dice','point_mean':'Points px','curve_mean':'Curves px',
                                                       'balanced_px':'Combined px','edge_f1':'Edge F1','tissue_nmi':'Tissue NMI'}))
    return tables

def publish(dpi,refresh):
    os.chdir(sp.BASE)
    assemble()
    results=build()
    if refresh:
        render(dpi)
    for name,table in results.items():
        table.to_csv(OUT/f'table_{name}.csv',index=False)
    source=DOC.read_text()
    assert sorted(re.findall(report.BLOCK,source,re.S))==sorted(results)
    source=re.sub(report.BLOCK,lambda m:f'<!-- table:{m[1]} -->\n\n{report.markdown_table(results[m[1]])}\n\n<!-- end -->',source,flags=re.S)
    setup=f"""from IPython.display import display, Image
from report_fft_layers import build, render
results = build()
regenerate_figures = False
if regenerate_figures:
    render(dpi={dpi})
def show(frame):
    display(frame.style.format(precision=4).hide(axis='index'))"""
    report.notebook(source,dpi,doc=DOC.with_name('fft_layers.ipynb'),heading='## 1.',setup=setup)
    DOC.write_text(source)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dpi',type=int,default=DPI)
    p.add_argument('--reuse-figures',action='store_true')
    args=p.parse_args()
    publish(args.dpi,not args.reuse_figures)
