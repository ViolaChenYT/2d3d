#!/usr/bin/env bash
set -euo pipefail

# Train the alternating rigid-fit / residual model on the nonlinear sample_nll_0 dataset.
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="/opt/homebrew/Caskroom/miniconda/base/envs/cos429/bin/python"

if [[ $# -ge 1 ]]; then
  DEVICE="$1"
else
  DEVICE="$("$PYTHON_BIN" -c 'import torch; print("cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else ""))')"
fi

if [[ -z "$DEVICE" ]]; then
  echo "No CUDA or MPS device detected. Refusing to train on CPU." >&2
  exit 1
fi

if [[ "$DEVICE" != cuda:* && "$DEVICE" != "mps" ]]; then
  echo "Requested device '$DEVICE' is not a CUDA or MPS device. Refusing to train on CPU." >&2
  exit 1
fi

echo "Using device: $DEVICE"

"$PYTHON_BIN" "$BASE_DIR/train.py" \
  --volume_path "$BASE_DIR/cropped_img.npy" \
  --reference_path "$BASE_DIR/data/sample_nll_0.npy" \
  --init_x 0 \
  --init_y 0 \
  --init_z 250 \
  --alt_iters 10 \
  --epochs_per_alt 5000 \
  --lambda_v 0.0002 \
  --device "$DEVICE" \
  --output_name sample_nll_0
