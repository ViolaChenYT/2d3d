"""Generate the global pose figures, result tables and executed notebook."""
import argparse
import re
import os
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation
import evaluate_planes as ev
from evaluate_planes import sp,ep
import evaluation_report as report

DPI=130
FIG=sp.BASE/'figure/global_pose'
DOC=sp.BASE/'global_pose.md'
INK,ACCENT=report.NAVY,report.TEAL
CYAN,ORANGE='#0becff','#ff9f31'
ORDER=list(ev.LABEL)
SHORT=['Pre 9','Pre 49','Seed 9','Seed 49 axial','Seed 49','Seed + Dice','Wide 25','Wide 169','FFT4','Flat']
NAMES=dict(zip(ORDER,SHORT))

def save(fig,name,dpi):
    FIG.mkdir(exist_ok=True,parents=True)
    fig.savefig(FIG/(name+'.png'),dpi=dpi,bbox_inches='tight',pad_inches=.14)

def contour(ax,mask,pred=None):
    ax.contour(mask,levels=[.5],colors=CYAN,linewidths=1)
    if pred is not None and pred.any():
        ax.contour(pred,levels=[.5],colors=ORANGE,linewidths=1,linestyles='--')
    ax.axis('off')

def legend(fig,real=False):
    items=[Line2D([],[],color=CYAN,lw=2,label='Xenium channel 1 edges' if real else 'Query outline'),
           Line2D([],[],color=ORANGE,lw=2,ls='--',label='CT foreground')]
    if real:
        items+=[Patch(color='#858585',label='Resampled CT'),Patch(color='#571b39',label='Outside CT crop')]
    fig.legend(handles=items,ncol=len(items),loc='lower center',bbox_to_anchor=(.5,.002),frameon=False,fontsize=11)

def known(df,case,dpi):
    v,x,m,_=sp.sample(case)
    small=case in sp.QUERIES
    methods=['pre_more','seed_more'] if small else ['pre_base','pre_more','seed_more','wide_base','wide_more']
    nr,nc=(2,5) if small else (2,3)
    fig=Figure(figsize=(15,7.5 if small else 5.8))
    axes=fig.subplots(nr,nc)
    fig.subplots_adjust(left=.02,right=.98,top=.84,bottom=.085,wspace=.04,hspace=.32)
    if small:
        z,tx,ty,roll=sp.KNOWN[sp.QUERIES.index(case)]
        title=f'{case}    /    Tilt ({tx}°, {ty}°)    ·    roll {roll}°    ·    depth fraction {z}'
        entries=[]
        for key in methods:
            entries.append(None)
            entries.extend(df[df.method==key].sort_values('rank').head(4).to_dict('records'))
    else:
        title=case+'    /    Rigid retrieval against the generating base plane'
        entries=[None]+[df[(df.method==k)&(df['rank']==1)].iloc[0].to_dict() for k in methods]
    fig.suptitle(title,fontsize=17,color=INK,weight='bold',y=.995)
    for i,(ax,r) in enumerate(zip(axes.ravel(),entries)):
        if r is None:
            ax.imshow(x,cmap='gray')
            contour(ax,m)
            msg=('Query   /   '+('after prefilter' if i==0 else 'after FFT')) if small else 'Input section'
        else:
            q=ev.coords(r,x.shape)
            ct,valid=ep.sample_slice(v,q)
            ax.imshow(ct,cmap='gray')
            contour(ax,m,ep.section_mask(ct,ep.DEFAULT_THRESHOLD)&valid)
            key=NAMES[r['method']]
            msg=(f"{key}   #{r['rank']}    ·    IoU {r['iou']:.2f}" if small else key)
            msg+=f"\nMean {r['mean_vox']:.2f} vox   /   rotation {r['rotation_deg']:.1f}°"
        ax.set_title(msg,color=INK,weight='bold',fontsize=10.5)
    legend(fig)
    save(fig,case,dpi)

def section(frame,case,vol,dpi,ranked=False):
    root=sp.OUT/case
    edge=binary_dilation(np.load(ev.ms.ab.OUT/case/'edges.npy'))
    halo=binary_dilation(edge)
    x=np.load(sp.ROOT/case/'channel1.npy')
    query=np.clip(x/np.percentile(x,99.8),0,1)**.6
    if ranked:
        panels=[[('pre_more',i) for i in range(1,6)],[('pre_more',i) for i in range(6,11)],
                [('seed_more',i) for i in range(1,5)]+[('mixed_more',1)],
                [('wide_more',i) for i in range(1,5)]+[('wide_base',4)]]
    else:
        panels=[[('pre_base',1),('seed_base',1),('wide_base',1),('wide_base',4),('flat',1)],
                [('pre_more',1),('seed_more',1),('wide_more',1),('axial_more',1),('mixed_more',1)]]
    fig=Figure(figsize=(17,4.95*len(panels)+1))
    axes=fig.subplots(len(panels),6)
    fig.subplots_adjust(left=.015,right=.985,bottom=.58/fig.get_figheight(),top=1-1.28/fig.get_figheight(),
                        wspace=.05,hspace=.28)
    fig.suptitle(case+'   /   '+('Ranked candidates on the expanded grid' if ranked else 'Global search before deformation'),
                 y=.995,weight='bold',color=INK,fontsize=18)
    for j,panel in enumerate(panels):
        ax=axes[j,0]
        ax.imshow(query,cmap='gray')
        ax.axis('off')
        title=['Prefilter 1–5','Prefilter 6–10','Seeded FFT','Wide FFT'][j] if ranked else ['Original grid','Expanded grid'][j]
        ax.set_title('Xenium channel 1\n'+title,color=ACCENT,weight='bold',fontsize=12)
        for ax,(key,rank) in zip(axes[j,1:],panel):
            r=frame[(frame.method==key)&(frame['rank']==rank)].iloc[0]
            tag='fft4' if key=='wide_base' and rank==4 else key
            if rank==1 or tag=='fft4':
                ct=np.load(root/f'{tag}_ct.npy')
                valid=np.load(root/f'{tag}_valid.npy')
            else:
                ct,valid=ep.sample_slice(vol,ev.coords(r,x.shape,True))
            rgb=np.repeat(np.clip((ct-38)/132,0,1)[...,None],3,axis=2)
            rgb[~valid]=[.34,.105,.225]
            rgb[halo]=[0,.066,.08]
            rgb[edge]=[.09,.94,1.]
            ax.imshow(rgb)
            mask=ev.ms.tissue_mask(ev.ms.norm01(ct))&valid
            ax.contour(mask,levels=[.5],colors=ORANGE,linewidths=.8,linestyles='--')
            ax.axis('off')
            name=NAMES[tag]+(f'  #{rank}' if ranked and tag!='fft4' else '')
            extra=(f'P {r.point_mean:.1f}  /  C {r.curve_mean:.1f} px' if case==sp.REAL else
                   f'Lower recall {r.lower_recall:.1%}' if case==sp.SECTIONS[0] else f'z center {r.depth+400:.1f}')
            ax.set_title(f'{name}   ·   Dice {r.dice:.3f}\n{extra}',fontsize=10.5,color=INK,weight='bold')
    legend(fig,True)
    save(fig,case+('_ranks' if ranked else ''),dpi)

def render(dpi=DPI):
    all_rows,sim,real=ev.tables()
    for case in sp.QUERIES+sp.SYN:
        known(all_rows[all_rows.case==case],case,dpi)
    _,v,_,_=ev.inputs(sp.REAL)
    for c in sp.SECTIONS:
        frame=all_rows[all_rows.case==c]
        section(frame,c,v,dpi)
        if c in sp.SECTIONS[:2]:
            section(frame,c,v,dpi,True)

def build():
    candidates,sim,real=ev.tables()
    assert len(candidates)==587 and not candidates.duplicated(['case','method','rank']).any()
    t={}
    q=sim[sim.case.isin(sp.QUERIES)]
    small=['pre_base','pre_more','seed_base','seed_more']
    def label(df):
        return df.rename(index=NAMES).rename_axis('Search').reset_index()
    a=q.pivot(index='case',columns='method',values='mean_vox')[small]
    a.loc['Mean']=a.mean()
    t['queries']=a.rename(columns=NAMES).rename_axis('Query').reset_index()
    t['geometry']=label(q.groupby('method')[['center_vox','offset_vox','normal_deg','rotation_deg','p95_vox','iou']].mean().loc[small]).rename(
        columns=dict(center_vox='Center',offset_vox='Offset',normal_deg='Normal °',rotation_deg='Rotation °',p95_vox='Mean p95',iou='IoU'))
    b=sim[sim.case.isin(sp.SYN)].pivot(index='method',columns='case',values='mean_vox').loc[ORDER[:8],sp.SYN]
    t['sim']=label(b).rename(columns=dict(rigid='Rigid',nll0='W0',nll1='W1'))
    records=[]
    for c in sp.SYN+[sp.REAL]:
        sub=candidates[candidates.case==c]
        metric='balanced_px' if c==sp.REAL else 'mean_vox'
        seeds=sub[sub.method=='pre_more'].set_index('rank')
        chosen=sub[(sub.method=='seed_more')&(sub['rank']==1)].iloc[0]
        parent=int(chosen.seed)
        records.append([c,seeds.loc[1,metric],seeds[metric].min(),parent,seeds.loc[parent,metric],chosen[metric]])
    t['parents']=pd.DataFrame(records,columns=['Case','Pre 49 first','Lowest of 10','FFT parent rank','Parent error','Seed 49 result'])
    r=real[real.case==sp.REAL].set_index('method').loc[ORDER]
    t['marks']=label(r[['point_mean','curve_mean','balanced_px','dice','tissue_nmi']]).rename(
        columns=dict(point_mean='Points px',curve_mean='Curves px',balanced_px='Combined px',dice='Dice',tissue_nmi='Tissue NMI'))
    r=real[real.case==sp.SECTIONS[0]].set_index('method').loc[ORDER].copy()
    r['Lower recall %']=100*r.lower_recall
    t['sevenB']=label(r[['dice','Lower recall %','edge_f1','tissue_nmi','coverage']]).rename(
        columns=dict(dice='Dice',edge_f1='Edge F1',tissue_nmi='Tissue NMI',coverage='In bounds %'))
    cohort=real.groupby('method')[['dice','edge_f1','nmi','tissue_nmi','coverage']].mean().loc[ORDER]
    t['real']=label(cohort).rename(columns=dict(dice='Dice',edge_f1='Edge F1',nmi='NMI',tissue_nmi='Tissue NMI',coverage='In bounds %'))
    t['slices']=real.pivot(index='case',columns='method',values='dice')[ORDER[:8]].rename(
        columns=NAMES).rename_axis('Section').reset_index()
    t['slices'].Section=t['slices'].Section.str[-2:]
    for c in [sp.REAL,sp.SECTIONS[0]]:
        d=candidates[(candidates.case==c)&(candidates.method=='pre_more')].copy()
        d['TIFF z']=d.depth+400
        for k in ['rx','ry','rz']:
            d[k+' °']=np.degrees(d[k])
        cols=['rank','score','rx °','ry °','rz °','TIFF z','dice']
        if c==sp.REAL:
            cols+=['balanced_px']
        t['ranks'+c[-2:]]=d[cols].rename(columns={'rank':'Rank','score':'Search IoU','dice':'Dice','balanced_px':'Combined px'})
    np.testing.assert_allclose(t['queries'].iloc[-1,1:].to_numpy(float),[5.433,2.471,1.946,.602],atol=.001)
    np.testing.assert_allclose(t['marks']['Combined px'].iloc[:6],[75.8,254.11,39.44,33.18,37.91,54.12],atol=.01)
    return t

def publish(dpi,refresh=True):
    os.chdir(sp.BASE)
    results=build()
    if refresh:
        render(dpi)
    for key,t in results.items():
        t.to_csv(sp.OUT/f'table_{key}.csv',index=False)
    source=DOC.read_text()
    assert sorted(re.findall(report.BLOCK,source,re.S))==sorted(results)
    source=re.sub(report.BLOCK,lambda m:f'<!-- table:{m[1]} -->\n\n{report.markdown_table(results[m[1]])}\n\n<!-- end -->',source,flags=re.S)
    setup=f"""from IPython.display import display, Image
from global_pose import build, render
results = build()
# Set to True to refresh the figures from the saved search results.
regenerate = False
if regenerate:
    render(dpi={dpi})
def show(frame):
    display(frame.style.format(precision=4).hide(axis='index'))"""
    report.notebook(source,dpi,doc=DOC,heading='## 1.',setup=setup)
    DOC.write_text(source)
    print('Published',len(results),'tables and',len(re.findall(report.PICTURE,source)),'figures')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dpi',type=int,default=DPI)
    p.add_argument('--reuse-figures',action='store_true')
    args=p.parse_args()
    publish(args.dpi,not args.reuse_figures)
