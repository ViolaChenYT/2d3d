"""Publication panels for the annotated Xenium development section."""
import csv
import subprocess
import tempfile
from pathlib import Path
from statistics import mean
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figure/benchmark'
DATA = ROOT / 'data/benchmark'
TRIAL = ROOT/'data/slice_tools/3B_4/results.csv'
METHODS = [
    ('STalign', 'Auto', 'stalign_native'),
    ('SimpleITK MI', 'Center', 'sitk_center'),
    ('ITK + custom NMI', 'Center', 'nmi_center'),
    ('TIRL adaptation', 'Center', 'tirl_center'),
    ('histo2mri', 'Auto', 'histo2mri'),
    ('Ours', 'Internal FFT', 'ours'),
]

def scores():
    out = {}
    for path in [DATA/'core.csv',TRIAL]:
        with path.open() as f:
            rows=list(csv.DictReader(f))
        for row in rows:
            if row['case'] != '0040243-3B':
                continue
            key = row['method']
            values = [mean(float(row[f'{prefix}{i}']) for i in range(1,8))
                      for prefix in ('P','C')]
            if key in out or any(abs(a-float(row[b])) > 1e-4 for a,b in
                                 zip(values, ('point_mean','curve_mean'))):
                raise ValueError(key)
            out[key] = (*values, mean(values))
    return out

def chart(s):
    with plt.rc_context({'font.size':8, 'pdf.fonttype':42, 'text.color':'#172635',
                         'axes.labelcolor':'#172635'}):
        fig, ax = plt.subplots(figsize=(3.55,1.95))
        fig.subplots_adjust(left=.316,right=.98,top=.98,bottom=.277)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#dfe4e8', lw=.5)
        for i,(name,_,key) in enumerate(METHODS):
            v = s[key][-1]
            style = dict(weight='bold' if key=='ours' else 'normal', va='center')
            ax.barh(i,v,height=.60,color='#00786f' if key=='ours' else '#8195ab')
            ax.text(-6,i,name,ha='right',**style)
            ax.text(v+5,i,f'{v:.2f}',**style)
        ax.set(yticks=[], xticks=range(0,301,75), xlim=(0,338), ylim=(5.55,-.55))
        ax.spines[:].set_visible(False)
        ax.axvline(0,color='#576978',lw=.65)
        ax.tick_params(length=0,labelsize=7,pad=2,colors='#425465')
        ax.set_xlabel('Mean projected error (px) ↓',labelpad=3)
        for ext in ['pdf','png']:
            fig.savefig(FIG/f'3B_end_to_end.{ext}',dpi=600)
        plt.close(fig)

def table(s):
    keys = [s[key] for _,_,key in METHODS]
    best = list(map(min,zip(*keys)))
    lines = [r'\begin{tabular}{@{}llrrr@{}}',r'\toprule',
             r'Method & Start & Points & Curves & Mean $\downarrow$ \\',
             r'\midrule']
    for (name,start,_),row in zip(METHODS,keys):
        if name=='Ours':
            lines.append(r'\midrule')
        nums = [rf'\textbf{{{v:.2f}}}' if v==m else f'{v:.2f}' for v,m in zip(row,best)]
        lines.append(' & '.join([name,start,*nums])+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    tex = '\n'.join(lines)+'\n'
    (DATA/'3B_methods.tex').write_text(tex)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/'table.tex').write_text(
            '\\documentclass[border=3pt]{standalone}\n\\usepackage{booktabs}\n'
            '\\begin{document}\n'+tex+'\\end{document}\n')
        proc = subprocess.run(['pdflatex','-halt-on-error','table.tex'],cwd=tmp,
                              stdout=subprocess.PIPE,text=True)
        if proc.returncode:
            raise RuntimeError(proc.stdout)
        (FIG/'3B_methods.pdf').write_bytes((path/'table.pdf').read_bytes())
        subprocess.run(['pdftoppm','-singlefile','-png','-r','400','table.pdf',
                        str(FIG/'3B_methods')],cwd=tmp,check=True)

def overlays(s):
    import numpy as np
    from scipy.ndimage import binary_dilation
    from matplotlib.patches import Patch
    case='0040243-3B'
    edge=binary_dilation(np.load(DATA/case/'edges.npy'))
    fig,axes=plt.subplots(2,3,figsize=(10,10.9))
    fig.subplots_adjust(top=.94,bottom=.06,hspace=.20,wspace=.04,left=.02,right=.98)
    for ax,(name,_,key) in zip(axes.flat,METHODS):
        folder=(TRIAL.parent if key=='histo2mri' else DATA)/case
        ct=np.load(folder/f'{key}_ct.npy').astype(float)
        valid=np.load(folder/f'{key}_valid.npy')
        img=np.repeat(np.clip((ct-38)/132,0,1)[...,None],3,axis=2)
        img[~valid]=[.34,.105,.225]
        img[binary_dilation(edge)]=[0,.066,.08]
        img[edge]=[.09,.94,1.]
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(f'{name}\nPoints {s[key][0]:.1f}  /  Curves {s[key][1]:.1f} px',fontsize=11)
    fig.legend(handles=[Patch(color='#17efff',label='Xenium channel 1 edges'),
                        Patch(color='#571b39',label='Outside CT volume')],
               loc='lower center',ncol=2,frameon=False)
    fig.savefig(FIG/'3B_end_overlays.png',dpi=220)
    plt.close(fig)

def main():
    FIG.mkdir(parents=True,exist_ok=True)
    s = scores()
    overlays(s)
    chart(s)
    table(s)

if __name__ == '__main__':
    main()
