#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="/opt/homebrew/Caskroom/miniconda/base/envs/cos429/bin/python"

"$PYTHON_BIN" "$BASE_DIR/train.py" \
  --volume_path "$BASE_DIR/data/xenium_0040243_3B_volume.npy" \
  --reference_path "$BASE_DIR/data/xenium_0040243_3B_ref.npy" \
  --init_guess=True \
  --init_x 0 \
  --init_y 0 \
  --init_z 100 \
  --alt_iters 3 \
  --epochs_per_alt 100 \
  --log_every 25 \
  --sigma_start 1 \
  --lambda_v 0.0005 \
  --device auto \
  --output_name xenium_0040243_3B
