#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3}"

"$PYTHON_BIN" "$BASE_DIR/visualize_initial_pose.py" \
  --volume_path "$BASE_DIR/cropped_img.npy" \
  --reference_path "$BASE_DIR/data/sample_nll_0.npy" "$@"
