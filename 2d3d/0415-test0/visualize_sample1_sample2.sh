#!/usr/bin/env bash
set -euo pipefail

# Render both sample visualizations using the parameterized visualize_grid.py entrypoint.
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3"

"$PYTHON_BIN" "$BASE_DIR/visualize_grid.py" --sample_name sample1
"$PYTHON_BIN" "$BASE_DIR/visualize_grid.py" --sample_name sample2
