#!/bin/sh
set -eu
cd "$(dirname "$0")"
export MPLBACKEND=TkAgg
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/landmark-mpl}"
exec "${PYTHON_BIN:-/opt/homebrew/Caskroom/miniconda/base/envs/cos429/bin/python}" annotate_landmarks.py "$@"
