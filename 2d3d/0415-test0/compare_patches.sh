#!/bin/sh
set -eu
cd "$(dirname "$0")"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/patch-mpl}"
exec "${PYTHON_BIN:-/opt/homebrew/Caskroom/miniconda/base/envs/cos429/bin/python}" compare_patches.py "$@"
