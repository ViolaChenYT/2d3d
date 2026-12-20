#!/bin/sh
set -eu
cd "$(dirname "$0")"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/fft4-mpl}"
exec "${PYTHON_BIN:-/opt/homebrew/Caskroom/miniconda/base/envs/cos429/bin/python}" plot_fft4_stages.py "$@"
