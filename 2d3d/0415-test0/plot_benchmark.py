"""Rebuild benchmark panels and offline 3D scene from evaluated fields."""
import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import binary_dilation, gaussian_filter
from skimage.measure import marching_cubes
from eval_coords import (BASE,ROOT,DATA,METHODS,REAL,SIM,OFFSET,inputs,fit_rigid_plane_to_coords)
sys.path.insert(0,str(DATA/'benchmark_lib'))
import plotly.graph_objects as go

OUT=BASE/'figure/benchmark'
LABEL=dict(zip(METHODS,['Rigid FFT4','Ours · MJB','Planar MLP','MSE','NCC','Fixed depth','Jacobian only','Edge MIND only',
  'STalign · auto','STalign · FFT4','ITK MI · center','ITK MI · FFT4','ITK NMI · center','ITK NMI · FFT4',
  'TIRL · center','TIRL · FFT4']))
INK='#17304a'
TEAL='#007d78'
ORANGE='#d35127'
CYAN='#17efff'
DPI=140
GRID=40

def finish(fig,name,dpi):
    path=OUT/(name+'.png')
    fig.savefig(path,dpi=dpi,bbox_inches='tight',facecolor='white',pad_inches=.18)
    plt.close(fig)
    return path

def _grid_indices(length, stride):
    indices = list(range(0, length, stride))
    if indices[-1] != length - 1:
        indices.append(length - 1)
    return indices


def _make_plotly_surface_trace(coords, intensities, cmin, cmax, show_scale=False):
    return go.Surface(
        x=coords[:, :, 1],
        y=coords[:, :, 0],
        z=coords[:, :, 2],
        surfacecolor=intensities,
        colorscale="Gray",
        cmin=float(cmin),
        cmax=float(cmax),
        showscale=show_scale,
        colorbar={"title": "intensity"} if show_scale else None,
        hovertemplate="col=%{x:.2f}<br>row=%{y:.2f}<br>depth=%{z:.2f}<extra></extra>",
        name="sampled volume intensity",
        showlegend=False,
    )


def scene():
    ref,v,_,_=inputs(REAL)
    path=ROOT/REAL
    cells=np.load(path/'ours_cells.npz')
    q=np.load(path/'ours_coords.npy')+OFFSET
    verts,faces,_,_=marching_cubes(gaussian_filter(v[::6,::6,::6],1),level=87,spacing=(6,6,6))
    y,x,z=(verts+OFFSET).T
    fig=go.Figure(go.Mesh3d(x=x,y=y,z=z,i=faces[:,0],j=faces[:,1],k=faces[:,2],
                    color='#7e9db1',opacity=.14,name='microCT · level 87',showlegend=True,hoverinfo='skip'))
    good=np.load(path/'ours_valid.npy')
    surface=_make_plotly_surface_trace(np.where(good[...,None],q,np.nan)[::4,::4],ref[::4,::4],
                                       *np.percentile(ref,[1,99.7]),False)
    surface.update(name='Xenium average',showlegend=True)
    fig.add_trace(surface)
    keep=cells['valid']
    y,x,z=cells['rcd_tiff'][keep].T
    fig.add_trace(go.Scatter3d(x=x,y=y,z=z,text=cells['cell_id'][keep],mode='markers',name='Mapped cells',
       marker=dict(size=1.6,color='#ff964f',opacity=.66),hovertemplate='%{text}<br>col %{x:.1f} · row %{y:.1f} · depth %{z:.1f}<extra></extra>'))
    fig.update_layout(title='0040243-3B   /   FFT4 + MJB in microCT voxel coordinates',
      scene=dict(xaxis_title='Column',yaxis_title='Row',zaxis_title='Depth',aspectmode='data'),
      legend=dict(orientation='h'),template='plotly_white',margin=dict(l=0,r=0,t=65,b=0))
    fig.write_html(OUT/'cells_3B.html',include_plotlyjs=True)

def draw_grid(ax,q,stride):
    plane=fit_rigid_plane_to_coords(q,False)
    basis=np.stack([plane[k].numpy() for k in ('e2','e1','n0')],1)
    local=(q-plane['p'].numpy())@basis
    lines=[local[i] for i in _grid_indices(len(q),stride)]+[local[:,i] for i in _grid_indices(q.shape[1],stride)]
    points=np.concatenate([np.stack([line[:-1],line[1:]],1) for line in lines])
    colors=LinearSegmentedColormap.from_list('height',['#188ae1',INK,'#f35b29'])
    art=LineCollection(points[:,:,:2],array=points[:,0,2],cmap=colors,clim=(-30,30),linewidths=1.)
    ax.add_collection(art)
    ax.autoscale()
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.axis('off')
    return art

def panels(real,dpi,stride):
    folder=ROOT/REAL
    edge=binary_dilation(np.load(folder/'edges.npy'))
    halo=binary_dilation(edge)
    for index,methods in enumerate([METHODS[:4],METHODS[4:8],METHODS[8:12],METHODS[12:]]):
        fig,axes=plt.subplots(2,len(methods),figsize=(3.6*len(methods),10.8),squeeze=False)
        fig.subplots_adjust(wspace=.06,hspace=.12,bottom=.11,top=.91)
        for j,method in enumerate(methods):
            ax=axes[0,j]
            ct=np.load(folder/f'{method}_ct.npy')
            valid=np.load(folder/f'{method}_valid.npy')
            img=np.repeat(np.clip((ct-38)/132,0,1)[...,None],3,axis=2)
            img[~valid]=[.34,.105,.225]
            img[halo]=[0,.066,.08]
            img[edge]=[.09,.94,1.]
            ax.imshow(img,interpolation='antialiased')
            ax.axis('off')
            row=real.loc[method]
            ax.set_title(LABEL[method],weight='bold',color=TEAL if method=='ours' else INK,pad=23,fontsize=14)
            ax.text(.5,1.018,f'Points {row.point_med:.1f}  /  curves {row.curve_med:.1f} px',
                    transform=ax.transAxes,ha='center',fontsize=10)
            grid=draw_grid(axes[1,j],np.load(folder/f'{method}_coords.npy'),stride)
        fig.legend(handles=[Line2D([],[],color=CYAN,lw=4,label='Xenium channel 1 edges'),
            Patch(color='#858585',label='microCT'),Patch(color='#571b39',label='Out of bounds')],
            loc='center',bbox_to_anchor=(.5,.506),ncol=3,frameon=False)
        cax=fig.add_axes([.32,.064,.36,.012])
        fig.colorbar(grid,cax=cax,orientation='horizontal',label='Height from fitted plane (voxels)',extend='both')
        finish(fig,f'comparison_{index+1}_grid',dpi)

def simulations(df,dpi):
    fig,axes=plt.subplots(1,3,figsize=(13.8,6.9),sharey=True)
    for ax,case,title in zip(axes,SIM,['Warp 0','Warp 1','Warp 1 · contrast reversal']):
        d=df[df.case==case].set_index('method').loc[METHODS]
        y=np.arange(len(d))
        ax.axhspan(.55,1.45,color='#e1f4ee')
        for i in (7.5,9.5,11.5,13.5):
            ax.axhline(i,color='#d8e1e8',lw=1)
        ax.hlines(y,d['mean'],d.p95,color='#a1b0bc',lw=2)
        ax.scatter(d['mean'],y,color=TEAL,s=38,label='Mean',zorder=3)
        ax.scatter(d.p95,y,color=ORANGE,marker='D',s=26,label='95th percentile',zorder=3)
        ax.set_xscale('log')
        ax.set_xlim(1.6,600)
        ticks=[2,5,10,20,50,100,200,500]
        ax.set_xticks(ticks, list(map(str,ticks)))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_yticks(y,[LABEL[m] for m in METHODS])
        ax.set_title(title,weight='bold',color=INK,pad=14)
        ax.set_xlabel('3D error in voxels · log scale')
        ax.grid(axis='x',which='both',alpha=.16)
        ax.set_ylim(len(d)-.5,-.5)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1))
    finish(fig,'endpoint',dpi)
    fig,axes=plt.subplots(4,3,figsize=(14,7))
    for j,case in enumerate(SIM):
        gt=np.load(DATA/f'sample_nll_{int(case!="nll0")}_gt_coords.npy')
        for i,m in enumerate(['rigid','ours','planar','nmi_fft4']):
            error=np.linalg.norm(np.load(ROOT/case/f'{m}_coords.npy')-gt,axis=-1)
            ax=axes[i,j]
            im=ax.imshow(error,cmap='magma',vmin=0,vmax=35)
            ax.set_xticks([])
            ax.set_yticks([])
            if j==0: ax.set_ylabel(LABEL[m],rotation=0,ha='right',va='center',labelpad=12)
            if i==0: ax.set_title(['Warp 0','Warp 1','Warp 1 · contrast reversal'][j],weight='bold')
    fig.colorbar(im,ax=axes,shrink=.8,extend='max',label='3D endpoint error (voxels)')
    finish(fig,'error_maps',dpi)

def cohort(screen,dpi):
    f=screen.pivot(index='case',columns='method',values='edge_gain')
    fig,ax=plt.subplots(figsize=(12,5.2))
    x=np.arange(len(f))
    ax.bar(x-.19,f.fft4,.38,color=TEAL,label='FFT4')
    ax.bar(x+.19,f.z100,.38,color=ORANGE,label='Fixed z = 100')
    ax.axhline(0,color=INK,lw=.9)
    ax.axvline(14.5,color='#a3b0bd',ls='--')
    ax.set_xticks(x,[s.split('-')[1] for s in f.index])
    ax.set_ylabel('Change in channel 1 edge F1')
    for pos,title in [(.25,'0040240'),(.75,'0040243')]:
        ax.text(pos,1.035,title,ha='center',transform=ax.transAxes,weight='bold',size=13)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.23),ncol=2,frameon=False)
    ax.grid(axis='y',alpha=.16)
    finish(fig,'cohort',dpi)

def render(dpi=DPI,stride=GRID):
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(ROOT/'core.csv')
    screen=pd.read_csv(ROOT/'screen200.csv')
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'text.color':INK,
                         'axes.labelcolor':INK,'axes.titlecolor':INK,'font.size':11})
    panels(df[df.case==REAL].set_index('method'),dpi,stride)
    simulations(df,dpi)
    cohort(screen,dpi)
    scene()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dpi',type=int,default=DPI)
    p.add_argument('--stride',type=int,default=GRID)
    a=p.parse_args()
    render(a.dpi,a.stride)
