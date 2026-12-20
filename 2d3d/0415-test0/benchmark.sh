#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
py="${PYTHON_BIN:-/opt/homebrew/Caskroom/miniconda/base/envs/cos429/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/patch-mpl}"
export MPLBACKEND=Agg
if [[ "${1:-all}" == all ]]; then
  for script in prepare_benchmark run_benchmark run_external run_sitk run_nmi run_tirl; do
    "$py" -u "$script.py"
  done
  "$py" -u run_cohort.py
fi
if [[ "${1:-all}" == all || "${1:-}" == cohort ]]; then
  "$py" -u run_cohort.py --steps 200 --folder screen200
  [[ "${1:-}" == cohort ]] && exit 0
fi
if [[ "${1:-all}" != figures ]]; then
  for suite in core screen screen200; do "$py" -u eval_coords.py --suite "$suite"; done
fi
"$py" plot_benchmark.py
