"""Repeat the 3B Edge MIND contrasts on preselected sections, with isolated outputs."""
import argparse
from types import SimpleNamespace
import torch
import fft4_loss_ablation as ab

SECTIONS = ['1A','2A','3A','5B','6B','7B']
CASES = ['0040243-'+s for s in SECTIONS]
ARMS = ['fft','full','unit_mse','no_edge']

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',default=CASES,choices=CASES)
    p.add_argument('--arms',nargs='+',default=ARMS,choices=ARMS)
    for k,v in ab.DEFAULTS.items():
        p.add_argument('--'+k,type=type(v),default=v)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    for case in args.cases:
        ab.run(case,SimpleNamespace(**vars(args),refit=True))

if __name__=='__main__':
    main()
