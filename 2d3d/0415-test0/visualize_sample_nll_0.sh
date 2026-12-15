#!/usr/bin/env bash
set -euo pipefail

# Render the nonlinear sample visualization using the parameterized visualize_grid.py entrypoint.
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
suffix="${1:-}"

for sample in sample_nll_0 sample_nll_1; do
  "$PYTHON_BIN" "$BASE_DIR/visualize_grid.py" \
    --sample_name "${sample}${suffix}" --gt_sample_name "$sample"
done
