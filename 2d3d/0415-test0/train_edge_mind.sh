#!/usr/bin/env bash
# Controlled comparison on the first automatically estimated pose.
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON_BIN:-python3}"
sample="${SAMPLE:-xenium_0040243_3B}"
start="${START:-first}"
mode="${EDGE_MODE:-fixed}"
if [[ "$mode" == warped && "$start" != contour ]] || [[ "$mode" != fixed && "$mode" != warped ]]; then
    echo "Use EDGE_MODE=fixed or EDGE_MODE=warped with START=contour" >&2
    exit 1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-5}"
"$python_bin" - "$sample" "$start" <<'PY'
import sys, numpy as np
base='data/'+sys.argv[1]
with np.load(base+'_ref_initial_pose.npz') as saved:
    if sys.argv[2]=='contour':
        from estimate_initial_pose import Pose
        from edge_mind import contour_pose
        ref=np.load(base+'_ref.npy')
        volume=np.load(base+'_volume.npy',mmap_mode='r')
        pose=contour_pose(ref,volume,Pose.from_6dof(saved['candidate_poses'][0]))
        np.savez(base+'_contour_auto.npz',**pose.as_plane(),pose6d=pose.as_6dof(),
                 reference_shape=ref.shape,volume_shape=volume.shape)
        sys.exit(0)
    if sys.argv[2]!='first':
        raise ValueError('START must be first or contour')
    np.savez(base+'_first_auto.npz',**{
        k:saved[k][:1] if k in ('candidate_poses','candidate_ious') else saved[k]
        for k in saved.files})
PY
prefix=edgepilot
if [[ "$start" == contour ]]; then prefix=arcfit; fi
pose="data/${sample}_${start}_auto.npz"
if [[ "$mode" == warped ]]; then
    prefix=warped
    cp "$pose" "data/${sample}_warped_start.npz"
    pose="data/${sample}_warped_start.npz"
fi
run_comparison() {
    local output="${sample}_${prefix}_$2"
    "$python_bin" -u train.py --volume_path "data/${sample}_volume.npy" \
        --reference_path "data/${sample}_ref.npy" --initial_pose_path "$pose" --edge_mode "$mode" \
        --loss "$1" --edge_weight "$3" --output_name "$output" --seed 42 \
        --alt_iters 2 --epochs_per_alt 25 --sigma_start 0 --lr .001 --device cpu \
        --patience 0 --log_every 5 "${@:4}" | tee "data/${output}.log"
}
if [[ "$mode" == fixed ]]; then run_comparison mind intensity 0 "$@"; fi
run_comparison mind edge 1 "$@"
run_comparison mind blend .5 "$@"
if [[ "$mode" == fixed ]]; then run_comparison mse mse 0 "$@"; fi
run_comparison mse mseblend .5 "$@"
