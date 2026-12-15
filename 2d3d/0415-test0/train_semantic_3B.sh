#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
python_bin="${PYTHON_BIN:-python3}"
sample=xenium_0040243_3B
prefix="data/${sample}_semantic_nn"
if [[ ! -f "${prefix}_volume.npy" || ! -f "${prefix}_starts.npz" ]]; then
    "$python_bin" prepare_semantic_training.py
fi
"$python_bin" -u train.py --volume_path "data/${sample}_volume.npy" \
    --reference_path "data/${sample}_ref.npy" --loss semantic --semantic_prefix "$prefix" \
    --alt_iters 3 --epochs_per_alt 100 --lr 0.0005 --seed 42 --device cpu \
    --log_every 25 --output_name "${sample}_semantic_nn_seed42" "$@"
