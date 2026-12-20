"""Consolidate archived Xenium results, without training or choosing new fits."""
import argparse
import paper_3b
import paper_ablation
from repeat_3b import SEEDS, TERMS, matched
import base64
from pathlib import Path
import re
import numpy as np
import pandas as pd
import mistune
import nbformat as nb
import consistency
import mixed_fft

BASE=Path(__file__).resolve().parent
DATA=BASE/'data'
FIG=BASE/'figure/evaluation_report'
OUT=DATA/'evaluation_report'
DOC=BASE/'evaluation_report.md'
DPI=300
REAL='0040243-3B'
SIM=['nll0','nll1','contrast']
NATIVE=['0040243-'+s for s in ('1A','2A','3A','5B','6B','7B')]
NAVY,TEAL,RUST,SLATE='#19354a','#00786f','#bd5029','#587086'
METRICS={'dice':'Dice','nmi':'NMI','nmi_tissue':'Tissue NMI','edge_f1':'Edge F1',
         'eta2':'Gene η²','sdLogJ':'sdLogJ','bend':'Bend × 10⁴'}
BLOCK=r'<!-- table:(\w+) -->.*?<!-- end -->'
PICTURE=r'!\[([^\]]+)\]\((figure/[^)]+\.png)\)'

def read(name):
    return pd.read_csv(DATA/(name+'.csv'))

def balanced(frame):
    return (frame.point_mean+frame.curve_mean)/2

def validate(df,keys,n):
    if len(df)!=n or df.duplicated(keys).any():
        raise ValueError(f'Expected {n} unique observations by {keys}')

def load_results():
    core=read('benchmark/core')
    scores=read('fft4_loss_ablation/scores')
    edge=read('fft4_loss_ablation/edge_comparison')
    native=read('multisection/focus')
    validate(core,['case','method'],64)
    validate(scores,['case','method','seed'],58)
    validate(edge,['method','seed'],9)
    validate(native,['case','method'],28)
    assert set(native.case)==set(NATIVE+[REAL])
    for df in [core,scores,edge,native]:
        rows=df[df.case==REAL]
        for prefix,key in [('P','point_mean'),('C','curve_mean')]:
            marks=rows[[prefix+str(k) for k in range(1,8)]].to_numpy()
            np.testing.assert_allclose(marks.mean(axis=1),rows[key],atol=1e-4)
        if 'balanced_px' in rows:
            np.testing.assert_allclose(balanced(rows),rows.balanced_px)
    # The same 3B fields appear in several reports. Never count them twice.
    aliases={'full':'ours','fft':'rigid','unit_mse':'mse','unit_edge':'edge_only',
             'planar':'planar','fixed':'fixed','no_bend':'jac_only'}
    common=['point_mean','curve_mean','bend','below_half_pct','edge_f1']
    a=scores.query('seed==42').set_index(['case','method'])
    b=core.set_index(['case','method'])
    for case in [REAL]+SIM:
        cols=common if case==REAL else ['mean','median','p95','maximum']
        for arm,old in aliases.items():
            np.testing.assert_allclose(a.loc[(case,arm),cols].astype(float),
                                       b.loc[(case,old),cols].astype(float),atol=1e-4)
    for row in native[native.case==REAL].itertuples():
        np.testing.assert_allclose([getattr(row,k) for k in common],a.loc[(REAL,row.method),common].astype(float),atol=1e-4)
    for row in edge.itertuples():
        if row.method=='unit_mse' and row.seed!=42:
            continue
        match=scores[(scores.case==REAL)&(scores.method==row.method)&(scores.seed==row.seed)]
        np.testing.assert_allclose(match.balanced_px.item(),row.balanced_px)
    return core,scores,edge,native

def build():
    core,scores,edge,native=load_results()
    tables={}
    real=pd.concat([core[core.case==REAL],pd.read_csv(paper_3b.TRIAL)]).set_index('method')
    assert real.index.is_unique
    real['px']=balanced(real)
    sim=core[core.case!=REAL].set_index(['method','case'])
    real_runs=[(name,key,start) for name,start,key in paper_3b.METHODS]
    rows=[]
    for label,m,start in real_runs:
        r=real.loc[m]
        rows.append([label,start,r.point_mean,r.curve_mean,r.px,r.point_med,r.curve_med])
    tables['external']=pd.DataFrame(rows,columns=['Method','Start','Points','Curves','Combined ↓','Point median','Curve median'])
    rows=[]
    for label,m,start in real_runs:
        r=real.loc[m]
        rows.append([label,start,r.nmi,r.edge_f1,r.coverage,r.fold_pct,r.below_half_pct,r.bend*1e4])
    tables['diagnostics']=pd.DataFrame(rows,columns=['Method','Start','NMI','Edge F1','Cover %','Fold %','Compressed %','Bend × 10⁴'])
    rows=[]
    sim_runs=[r for r in real_runs if r[1]!='histo2mri']
    sim_external=[r for r in sim_runs if r[1]!='ours']
    for label,m,start in sim_runs:
        rows.append([label,start]+[sim.loc[(m,c),k] for c in SIM for k in ['mean','p95']])
    tables['geometry']=pd.DataFrame(rows,columns=['Method','Start','W0 mean','W0 p95','W1 mean','W1 p95','Reversed mean','Reversed p95'])
    a=scores[(scores.case==REAL)&(scores.seed==42)].set_index('method')
    stages={'flat':'Flat plane','fixed':'Flat + refinement','fft':'FFT4 plane',
            'planar':'FFT4 + planar MLP','full':'FFT4 + 3D MLP'}
    rows=[]
    for k,label in stages.items():
        r=a.loc[k]
        rows.append([label,r.point_mean,r.curve_mean,r.balanced_px,r.point_med,r.curve_med])
    tables['stages']=pd.DataFrame(rows,columns=['Condition','Points','Curves','Combined ↓','Point median','Curve median'])
    tables['loss_grid']=paper_ablation.results()
    repeated,gains=matched()
    for row in edge.itertuples():
        np.testing.assert_allclose(repeated.loc[row.seed,row.method],row.balanced_px,atol=1e-4)
    rows=[]
    for k in gains.mean().sort_values(ascending=False).index:
        v=gains[k]
        rows.append([TERMS[k],*v,v.mean(),v.std(ddof=1),v.median()])
    tables['effects']=pd.DataFrame(rows,columns=['Term kept',*[f'Seed {seed}' for seed in SEEDS],
                                                'Mean gain ↑','SD','Median'])
    w=repeated[['unit_mse','no_edge','full']].copy()
    w['switch']=w.unit_mse-w.full
    w['addition']=w.no_edge-w.full
    w.loc['Mean']=w.mean()
    w.columns=['1.00 MSE','0.30 MSE','Full blend','Gain vs 1.00','Gain vs 0.30']
    tables['intensity']=w.rename_axis('Seed').reset_index()
    labels={'full':'Full blend','unit_mse':'1.00 MSE','no_edge':'0.30 MSE','unit_edge':'1.00 Edge MIND',
            'no_mse':'0.70 Edge MIND','no_bend':'No bending','no_jac':'No Jacobian','neither':'Neither penalty',
            'planar':'Planar MLP','fixed':'Flat + full loss','fft':'Rigid FFT4','flat':'Flat plane'}
    for case in SIM:
        details=[]
        for label,method,start in sim_external:
            details.append((label+' · '+start,sim.loc[(method,case)]))
        details.append(('Global NCC',sim.loc[('ncc',case)]))
        for k,label in labels.items():
            details.append((label,scores[(scores.case==case)&(scores.method==k)&(scores.seed==42)].iloc[0]))
        tables[case]=pd.DataFrame([[name,*[row[c] for c in
            ['mean','median','p95','maximum','angle_deg','offset_vox','in_bounds']]] for name,row in details],
            columns=['Variant','Mean','Median','p95','Max','Angle °','Offset vox','Inside %'])
    rows=[]
    for k,label in labels.items():
        r=a.loc[k]
        rows.append([label,r.balanced_px,r.below_half_pct,1e4*r.bend]+[
            scores[(scores.case==c)&(scores.method==k)&(scores.seed==42)]['mean'].item() for c in SIM])
    r=real.loc['ncc']
    rows.insert(2,['Global NCC',r.px,r.below_half_pct,1e4*r.bend]+[sim.loc[('ncc',c),'mean'] for c in SIM])
    tables['controls']=pd.DataFrame(rows,columns=['Condition','3B px','Compressed %','Bend × 10⁴','W0 vox','W1 vox','Reversed vox'])
    tables.update(consistency.tables(consistency.results()))
    tables['mixed_search']=mixed_fft.table()
    old=read('fft_simulation').pivot(index='method',columns='sample',values='mean_grid_distance_voxels')
    real0=read('fft_xenium').set_index('method')
    old['3B px']=(real0.mean_point+real0.mean_curve)/2
    tables['search']=old.loc[['Silhouette','Seeded FFT','Wide FFT','Wide MIND only']].rename(
        columns={'rigid':'Rigid vox','sample_nll_0':'W0 vox','sample_nll_1':'W1 vox'}).rename_axis('Search').reset_index()
    for path,name in [('fft4_mix','mix'),('fft4_7030','regularizers'),('fft4_ablation','pilots')]:
        t=read(path)
        t['3B px']=balanced(t)
        t['Variant']=t.setting if 'setting' in t else t['mode']+' · '+t.channels.astype(str)+' input(s)'
        t=t.rename(columns={'edge_weight':'edge'})
        tables[name]=t[['run','Variant','edge','jacobian','gradient','bending','3B px']].rename(
            columns=dict(run='ID',edge='Edge weight',jacobian='Jacobian',gradient='Gradient',bending='Bending'))
    # Narrative references a specific archive. Reject changed inputs before publishing it again.
    np.testing.assert_allclose([real.loc['ours','px'],real.loc['stalign_fft4','px'],w.loc['Mean','Gain vs 1.00'],
                                w.loc['Mean','Gain vs 0.30'],sim.loc[('ours','contrast'),'mean']],
                               [29.03,44.86,6.46,5.71,375.76],atol=.006)
    # Rigid search uses the base planes, separately from the MLP surface benchmark.
    search=read('global_pose/simulation')
    planes=read('global_pose/real')
    validate(planes,['case','method'],70)
    validate(search,['case','method'],44)
    assert set(planes.case)==set(NATIVE+[REAL])
    np.testing.assert_allclose(planes[planes.method=='fft4'].set_index('case').dice.sort_index(),
                               native[native.method=='fft'].set_index('case').dice.sort_index(),atol=1e-5)
    qu=search[search.case.str.startswith('Q')]
    names={'pre_base':'Pre 9','pre_more':'Pre 49','seed_base':'Seed 9','seed_more':'Seed 49'}
    tab=qu.pivot(index='case',columns='method',values='mean_vox')[list(names)]
    tab.loc['Mean']=tab.mean()
    tables['known_planes']=tab.rename(columns=names).reset_index().rename(columns={'case':'Query'})
    names={'pre_base':'Pre 9','pre_more':'Pre 49','seed_base':'Seed 9','axial_more':'Seed 49 axial',
           'seed_more':'Seed 49','mixed_more':'Seed + Dice','wide_base':'Wide 25','wide_more':'Wide 169'}
    val=search[search.case.isin(['rigid','nll0','nll1'])].pivot(index='method',columns='case',values='mean_vox')
    val=val.loc[list(names),['rigid','nll0','nll1']].rename(columns={'rigid':'Rigid','nll0':'W0','nll1':'W1'})
    val['3B px']=planes[planes.case==REAL].set_index('method').balanced_px
    val['7B Dice']=planes[planes.case=='0040243-7B'].set_index('method').dice
    val['Dice']=planes.groupby('method').dice.mean()
    val['Tissue NMI']=planes.groupby('method').tissue_nmi.mean()
    np.testing.assert_allclose(val['3B px'].loc[['pre_more','axial_more','wide_more']],[254.11,33.18,33.54],atol=.006)
    tables['global_search']=val.rename(index=names).rename_axis('Search').reset_index()
    layers=read('fft_layers/results')
    validate(layers,['case','method'],140)
    subset=layers[layers.case.isin(NATIVE+[REAL])]
    assert subset.groupby('case').size().eq(10).all()
    order=['pre','mind_1','mind_2','fixed_1','fixed_2','progressive_1','progressive_2','seed_more','mixed_more']
    names=['Prefilter','MIND · 1','MIND · 2','Fixed · 1','Fixed · 2','Progressive · 1','Progressive · 2',
           'Prior seeded MIND','Prior seeded mix']
    frame=subset.groupby('method')[['dice','edge_f1','tissue_nmi']].mean().loc[order]
    frame['3B px']=subset[subset.case==REAL].set_index('method').balanced_px
    s7=subset[subset.case=='0040243-7B'].set_index('method')
    frame['7B Dice']=s7.dice
    frame['7B lower %']=100*s7.lower_recall
    np.testing.assert_allclose(frame['3B px'].loc[['mind_2','fixed_2','progressive_2']],[33.48,56.48,54.47],atol=.006)
    tables['fft_layers']=frame.rename(columns=METRICS,index=dict(zip(order,names))).rename_axis('Stage').reset_index()
    return tables

def render(tables,dpi=DPI):
    FIG.mkdir(parents=True,exist_ok=True)
    paper_3b.main()
    paper_ablation.render()
    data=consistency.results()
    consistency.distributions(data,dpi)
    consistency.profiles(data,dpi)
    consistency.save(consistency.gallery(data,consistency.tp.REAL),'examples',dpi)
    mixed_fft.plot(mixed_fft.results(),dpi)

def fmt(x,col):
    if not isinstance(x,(float,np.floating)):
        return str(x)
    if not np.isfinite(x):
        raise ValueError(f'Missing result in {col}')
    if col=='Fold %' and 0<x<.1:
        return f'{x:.6f}'
    if col in ['NMI','Tissue NMI']:
        return f'{x:.4f}'
    if col in ['Dice','7B Dice','Edge F1','Gene η²','sdLogJ']:
        return f'{x:.3f}'
    if col.startswith('Δ'):
        return f'{x:+.3f}'
    return f'{x:.2f}'

def markdown_table(df):
    def line(xs):
        return '| '+' | '.join(xs)+' |'
    return '\n'.join([line(df.columns),line([':---']+['---:']*(len(df.columns)-1))]+[
        line([fmt(v,key) for key,v in zip(df.columns,row)]) for row in df.itertuples(index=False,name=None)])

def html_table(df):
    return df.to_html(index=False,border=0,formatters={col:lambda x,c=col:fmt(x,c) for col in df.columns})

def show(df):
    from IPython.display import HTML,display
    display(HTML(html_table(df)))

def notebook(md,dpi,*,doc=DOC,heading='### The common',setup=None):
    """Execute the report's visible code in a local IPython shell and embed its rich outputs."""
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    cells=[]
    def prose(body):
        if body.strip():
            cells.append(nb.v4.new_markdown_cell(body.strip()))
    def code(body):
        cells.append(nb.v4.new_code_cell(body))
    first,rest=md.split(heading,1)
    prose(first)
    code(setup or f"from IPython.display import display, Image\nfrom evaluation_report import build, render, show\nresults = build()\nrender(results, dpi={dpi})")
    body=heading+rest
    end=0
    for match in re.finditer(BLOCK+'|'+PICTURE,body,re.S):
        prose(body[end:match.start()])
        key,alt,path=match.groups()
        if key:
            code(f"show(results['{key}'])")
        else:
            width=540 if path=='figure/benchmark/3B_end_to_end.png' else 1010
            code(f"display(Image(filename='{path}', width={width}))")
        end=match.end()
    prose(body[end:])
    shell=InteractiveShell.instance()
    for i,cell in enumerate((c for c in cells if c.cell_type=='code'),1):
        with capture_output() as cap:
            result=shell.run_cell(cell.source)
        result.raise_error()
        if cap.stderr or cap.stdout:
            raise RuntimeError(cap.stderr+cap.stdout)
        cell.execution_count=i
        cell.outputs=[nb.v4.new_output('display_data',data=o.data,metadata=o.metadata) for o in cap.outputs]
    book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')})
    nb.validate(book)
    nb.write(book,doc.with_suffix('.ipynb'))

CSS="""
*{box-sizing:border-box}body{margin:0;background:#f4f7f8;color:#213e50;
font:16px/1.58 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
nav{position:sticky;top:0;z-index:10;color:#fff;background:#112f43;display:flex;
justify-content:center;gap:clamp(12px,4vw,58px);padding:15px 10px;align-items:center;font-size:14px}
nav a{color:white;text-decoration:none;font-weight:600}nav a:hover{color:#80e6d2}
main{max-width:1120px;margin:24px auto 70px;background:white;padding:32px clamp(16px,5vw,65px) 50px;border-radius:12px}
h1,h2,h3,h4{color:#153349;line-height:1.22;letter-spacing:-.025em}
h1{font-size:clamp(30px,4vw,44px);margin:10px 0 20px}h2{font-size:30px;
margin-top:54px;padding-top:24px;border-top:3px solid #00786f;scroll-margin-top:72px}
h3{font-size:22px;margin:35px 0 10px}h4{font-size:18px}p,ul,ol{max-width:90ch}
strong{color:#143448}a{color:#007269;text-underline-offset:3px}
blockquote{border-left:4px solid #00857b;background:#edf8f6;margin:18px 0;padding:1px 20px}
div.scroll{overflow-x:auto;margin:14px 0 19px}table{border-collapse:collapse;width:100%;
font-size:14px;font-variant-numeric:tabular-nums;line-height:1.35}
th,td{padding:10px 9px;text-align:right;border-bottom:1px solid #e1eaed}
th{background:#1c3f54;color:white;font-size:13px}td{white-space:nowrap}
td:first-child,th:first-child{text-align:left;font-weight:600}tr:nth-child(even){background:#f4f8fa}
main>div.scroll:first-of-type table{min-width:580px}
main>div.scroll:first-of-type td,main>div.scroll:first-of-type th{white-space:normal;text-align:left;vertical-align:top;line-height:1.55}
main>div.scroll:first-of-type td:first-child{width:25%}
main>div.scroll:first-of-type td:last-child{width:25%}
tr.reference td{color:#005d57;background:#e7f5f2;font-weight:650}
tr:hover td{background:#e5f3f0}img{display:block;width:100%;height:auto;margin:18px auto}
p:has(>img){max-width:100%}details{margin:15px 0;background:#f7f9fa;padding:14px 18px;border-radius:7px}
summary{cursor:pointer;color:#006f66;font-weight:650}code{font-size:.9em;overflow-wrap:anywhere}
@media(max-width:640px){nav{font-size:12px}main{margin:0;border-radius:0}td,th{padding:7px}h2{scroll-margin-top:96px}}
@media print{nav{display:none}body{background:white;font-size:11pt}main{padding:0;margin:0}
h2{break-before:page}table,img{break-inside:avoid}td,th{padding:5px;font-size:9pt}h3{break-after:avoid}}
"""

def web_report(md):
    convert=mistune.create_markdown(plugins=['table'],escape=False)
    body=convert(md)
    for i in (1,2,3):
        body=body.replace(f'<h2>{i}.',f'<h2 id="s{i}">{i}.')
    body=body.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    body=re.sub(r'<tr>\s*(<td[^>]*>(?:Our full method|Full blend(?: after FFT4)?|FFT4 \+ 3D MLP|Mean)</td>)',
                r'<tr class="reference">\1',body)
    def inline(match):
        picture=base64.b64encode((BASE/match[1]).read_bytes()).decode()
        return 'src="data:image/png;base64,'+picture+'"'
    body=re.sub(r'src="(figure/[^"]+\.png)"',inline,body)
    body=re.sub(r'<h4>(.*?)</h4>(.*?)(?=<h[234]>|<h2 |\Z)',r'<details><summary>\1</summary>\2</details>',body,flags=re.S)
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Xenium to microCT | Evaluation</title><style>'+CSS+'</style><body>'
            '<nav><a href="#s1">01  Existing methods</a><a href="#s2">02  Ablations</a>'
            '<a href="#s3">03  Robustness</a></nav><main>'+body+'</main></body></html>')

def publish(dpi=DPI):
    import os
    os.chdir(BASE)
    tables=build()
    OUT.mkdir(parents=True,exist_ok=True)
    for name,df in tables.items():
        df.to_csv(OUT/(name+'.csv'),index=False)
    source=DOC.read_text()
    keys=re.findall(BLOCK,source,re.S)
    # The 3B benchmark and term gains have dedicated figures and CSV exports.
    assert sorted(keys+['external','effects'])==sorted(tables)
    md=re.sub(BLOCK,lambda m:f'<!-- table:{m[1]} -->\n\n{markdown_table(tables[m[1]])}\n\n<!-- end -->',source,flags=re.S)
    notebook(md,dpi)
    DOC.write_text(md)
    DOC.with_suffix('.html').write_text(web_report(md))
    print(f'Published {len(tables)} tables in Markdown, notebook and HTML.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dpi',type=int,default=DPI)
    publish(parser.parse_args().dpi)
