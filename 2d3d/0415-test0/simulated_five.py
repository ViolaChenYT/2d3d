"""Q1–Q5, top ten silhouette seeds and two MIND-only FFT layers."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import pandas as pd
import top5_pose as tp
import evaluate_planes as ev
from top5_pose import ep,sp,torch
from matplotlib.figure import Figure

OUT=sp.DATA/'simulated_five'
FIG=sp.BASE/'figure/simulated_five'
DEFAULTS=dict(tp.DEFAULTS,top_k=10,workers=4,dpi=300)

def search(case,a):
    torch.set_num_threads(a.threads)
    tp.run(case,a,output=OUT/'poses')
    with np.load(OUT/'poses'/f'{case}.npz') as z:
        v,x,m,t=sp.sample(case,a.threshold)
        assert len(z['prefilter'])==a.top_k
        poses=[]
        for key,label in [('prefilter','Prefilter'),('fft2','After FFT')]:
            assert np.all(np.diff(z[key+'_scores'])<=0)
            poses.append(dict(case=case,stage=label,seed=1 if key=='prefilter' else int(z['fft2_seed'][0]),
                              **dict(zip(ev.COLUMNS,z[key][0]))))
        ev.simulated(case,poses,a.threshold)
        gt=ep.plane_coords(x.shape,t.center,t.rotation.as_matrix())
        for r in poses:
            diff=np.linalg.norm(ev.coords(r,x.shape)-gt,axis=-1)
            np.testing.assert_allclose(diff.mean(dtype=float),r['mean_vox'],atol=1e-6)
        print(case,len(z['normals']),[(r['stage'],r['mean_vox']) for r in poses],flush=True)
        return poses

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k,v in DEFAULTS.items():
        parser.add_argument('--'+k,type=type(v),default=v)
    parser.add_argument('--tilts',type=float,nargs='+',default=sp.TILTS)
    parser.add_argument('--recompute',action='store_true')
    a=parser.parse_args()
    (OUT/'poses').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        df=pd.DataFrame([r for pair in pool.map(partial(search,a=a),sp.QUERIES) for r in pair])
    df.to_csv(OUT/'metrics.csv',index=False)
    (OUT/'settings.json').write_text(json.dumps(vars(a),indent=2))
    return df,a

def publish(df,a):
    import matplotlib as mpl
    FIG.mkdir(parents=True,exist_ok=True)
    stages=['Prefilter','After FFT']
    scores=df.pivot(index='case',columns='stage',values='mean_vox').loc[sp.QUERIES,stages].astype(float)
    scores.loc['Mean']=scores.mean()
    scores.index.name='Slide'
    scores.to_csv(OUT/'errors.csv')
    with np.load(OUT/'poses/Q1.npz') as z:
        count=len(z['normals'])
    lines=[r'% Requires booktabs',r'\begin{table}[t]',r'\centering',
        rf'\caption{{Mean 3D registration error in reduced voxels on five simulated sections ({count} normals, top {a.top_k} candidates). Lower is better.}}',
        r'\label{tab:simulated-five}',r'\begin{tabular}{lrr}',r'\toprule',
        r'Slide & Prefilter & After FFT \\',r'\midrule']
    for name,(pre,fft) in scores.iterrows():
        cells=[name,f'{pre:.3f}',f'{fft:.3f}']
        if name=='Mean':
            lines.append(r'\midrule')
            cells=[r'\textbf{'+s+'}' for s in cells]
        lines.append(' & '.join(cells)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    (OUT/'errors.tex').write_text('\n'.join(lines)+'\n')
    fig=Figure(figsize=(10.8,19.2))
    axes=fig.subplots(5,3)
    fig.subplots_adjust(left=.045,right=.998,bottom=.002,top=.974,hspace=.098,wspace=.017)
    native=sp.volume(sp.REAL)
    for case,row in zip(sp.QUERIES,axes):
        _,query,_,truth=sp.sample(case,a.threshold)
        shape=tuple(6*(s-1)+1 for s in query.shape)
        def render(pose):
            field=ep.plane_coords(shape,6*pose.center,pose.rotation.as_matrix())
            return ep.sample_slice(native,field)[0]
        target=render(truth)
        lo,hi=np.percentile(target[target>0],[1,99.8])
        row[0].text(-.075,.5,case,transform=row[0].transAxes,ha='center',va='center',
                    weight='bold',fontsize=14,color='#17364b')
        for ax,stage in zip(row,['Ground truth']+stages):
            if case=='Q1':
                ax.set_title(stage,fontsize=16,color='#17364b',weight='bold',pad=9)
            ct=target
            if stage in stages:
                r=df[(df.case==case)&(df.stage==stage)].iloc[0]
                ct=render(ep.Pose.from_6dof(r[ev.COLUMNS].to_numpy(float)))
                ax.text(.5,.037,f'{scores.loc[case,stage]:.3f} vox   |   {r.rotation_deg:.2f}°   |   IoU {r.iou:.3f}',
                        transform=ax.transAxes,ha='center',color='white',fontsize=11,
                        bbox=dict(fc='black',ec='none',alpha=.82,pad=3))
            ax.imshow(ct,cmap='gray',vmin=lo,vmax=hi,interpolation='none')
            ax.axis('off')
    with mpl.rc_context({'pdf.fonttype':42}):
        for ext in ['pdf','png']:
            fig.savefig(FIG/f'poses.{ext}',dpi=a.dpi,bbox_inches='tight',pad_inches=.08)
    print(scores.round(3))

if __name__=='__main__':
    df,a=main()
    publish(df,a)
