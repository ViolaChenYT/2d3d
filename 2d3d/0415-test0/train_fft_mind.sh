#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sample="${SAMPLE:-xenium_0040243_3B}"
python_bin="${PYTHON_BIN:-python3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-5}"
"$python_bin" -u estimate_initial_pose.py --volume_path "data/${sample}_volume.npy" \
    --reference_path "data/${sample}_ref.npy" --fft_wide --fft_dice_weight 0
run_fft_fit() {
    local output="${sample}_fftfit_$2"
    "$python_bin" -u train.py --volume_path "data/${sample}_volume.npy" \
        --reference_path "data/${sample}_ref.npy" --initial_pose_path "data/${sample}_ref_fft_mind_initial_pose.npz" \
        --loss "$1" --edge_mode warped --edge_weight "$3" --output_name "$output" --seed 42 \
        --alt_iters 2 --epochs_per_alt 25 --sigma_start 0 --lr .001 --device cpu --save_stages \
        --patience 0 --log_every 5 "${@:4}" | tee "data/${output}.log"
}
run_fft_fit mind blend .5 "$@"
run_fft_fit mind edge 1 "$@"
run_fft_fit mse mseblend .5 "$@"
