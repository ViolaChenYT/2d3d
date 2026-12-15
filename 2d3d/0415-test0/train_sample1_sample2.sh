#!/usr/bin/env bash
set -euo pipefail

# Keep train.py single-sample; this wrapper runs the two training jobs in order.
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
  --reference_path "$BASE_DIR/data/sample1.npy" \
  --init_x 0 \
  --init_y 0 \
  --init_z 250 \
  --device "$DEVICE"

"$PYTHON_BIN" "$BASE_DIR/train.py" \
  --volume_path "$BASE_DIR/cropped_img.npy" \
  --reference_path "$BASE_DIR/data/sample2.npy" \
  --init_x 0 \
  --init_y 0 \
  --init_z 250 \
  --device "$DEVICE"
