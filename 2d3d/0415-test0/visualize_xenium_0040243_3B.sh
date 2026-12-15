#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3"

"$PYTHON_BIN" "$BASE_DIR/visualize_grid.py" \
  --sample_name xenium_0040243_3B \
  --volume_path "$BASE_DIR/data/xenium_0040243_3B_volume.npy"
