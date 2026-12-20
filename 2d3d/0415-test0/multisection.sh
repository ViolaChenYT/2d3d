#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON_BIN:-/opt/homebrew/Caskroom/miniconda/base/envs/cos429/bin/python}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/patch-mpl}"
export LOKY_MAX_CPU_COUNT="${LOKY_MAX_CPU_COUNT:-2}"
case "${1:-all}" in
  all)
    "$py" -u fit_sections.py
    "$py" -u run_cohort.py --steps 200 --folder drop200 --drop-edge
    "$py" -u multisection.py ;;
  score) "$py" -u multisection.py ;;
  figures) "$py" plot_multisection.py; exit 0 ;;
  notebook) ;;
  *) echo "Usage: bash multisection.sh [all|score|figures|notebook]" >&2; exit 2 ;;
esac
export JUPYTER_RUNTIME_DIR="${JUPYTER_RUNTIME_DIR:-/tmp/bee-jupyter}"
"$py" -m nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=300 multisection.ipynb
