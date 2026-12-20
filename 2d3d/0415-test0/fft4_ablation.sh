#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON_BIN:-/opt/homebrew/Caskroom/miniconda/base/envs/cos429/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/patch-mpl}"
export MPLBACKEND=Agg
mode="${1:-all}"
case "$mode" in
    all|score|plot) ;;
    *) echo "Usage: ./fft4_ablation.sh [all|score|plot]" >&2; exit 2 ;;
esac
if [[ "$mode" == all ]]; then
    "$py" -u fft4_loss_ablation.py
    for seed in 7 123; do
        "$py" -u fft4_loss_ablation.py --cases 0040243-3B --seed "$seed" --arms full no_edge no_mse no_bend no_jac
    done
fi
if [[ "$mode" != plot ]]; then
    "$py" -u analyze_fft4_ablation.py
fi
"$py" plot_fft4_ablation.py
