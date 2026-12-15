#!/usr/bin/env bash
# Usage: ./train_xenium.sh <SECTION> [extra train.py args...]
#   e.g. ./train_xenium.sh 3B
#        ./train_xenium.sh 5A --alt_iters 5
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <SECTION, e.g. 3B> [extra train.py args...]" >&2
  exit 1
fi
SECTION="$1"; shift
if [[ ! "$SECTION" =~ ^[0-9]+[AB]$ ]]; then
  echo "Section should look like 3B, got '$SECTION'" >&2
  exit 1
fi

case "$CHANNELS" in
  avg) SUFFIX="" ;;
  all) SUFFIX="_all_plus_avg" ;;
  *)   SUFFIX="_ch${CHANNELS}" ;;
esac

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSPECT_DIR="$BASE_DIR/../0414-inspects"
PYTHON_BIN="${PYTHON_BIN:-/opt/homebrew/Caskroom/miniconda/base/envs/cos429/bin/python}"

NAME="xenium_0040243_${SECTION}${SUFFIX}"
ALIGNED="$INSPECT_DIR/data/0040243-${SECTION}-avg-rough-aligned-z500.npy"
REF="$BASE_DIR/data/${NAME}_ref.npy"
VOL="$BASE_DIR/data/${NAME}_volume.npy"

# Prepare the cropped reference/volume pair if either is missing.
if [[ ! -f "$REF" || ! -f "$VOL" ]]; then
  if [[ ! -f "$ALIGNED" ]]; then
    echo "Missing rough-aligned input: $ALIGNED" >&2
    echo "Run: $PYTHON_BIN $INSPECT_DIR/rough_align_xenium_to_volume.py --labels 0040243-${SECTION}-avg" >&2
    exit 1
  fi
  echo "Preparing $NAME ..."
  "$PYTHON_BIN" "$INSPECT_DIR/prepare_xenium_train_input.py" \
    --reference-path "$ALIGNED" \
    --output-name "$NAME" \
    --channels "$CHANNELS"
fi

"$PYTHON_BIN" "$BASE_DIR/train.py" \
  --volume_path "$VOL" \
  --reference_path "$REF" \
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
  --output_name "$NAME" \
  "$@"
