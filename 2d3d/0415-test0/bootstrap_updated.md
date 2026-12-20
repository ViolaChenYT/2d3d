# Unimodal microCT bootstrapping

The input image in the supplied slide matches `data/sample_nll_1.npy` (Pearson correlation 0.965 after resizing the screenshot panel, versus 0.759 for sample 0). The experiment registers this 300 × 900 image to its source microCT volume, `cropped_img.npy`.

Run from `0415-test0` with the project Python environment:

```sh
MPLBACKEND=Agg python bootstrap_updated.py
```

The simulation archive `data/sample_nll_1_anchors.npz` records `init_xyz = [0, 0, 250]`. Training starts from the horizontal grid `R_init(h,w) = (h,w,250)` using the shared benchmark's fixed-start simulation mode. This bypasses the silhouette and FFT searches. The optimizer uses 200 Adam AMSGrad steps, learning rate 0.001, seed 42, 0.7 warped Edge MIND + 0.3 z-scored MSE, Jacobian weight 2.5 and bending weight 1. Use `--help` for overrides.

The simulation's known generating plane supplies a common reference for the six residual panels. Each predicted/true pair shares a symmetric voxel color scale covering both fields. The input and reconstruction share a grayscale range. Reconstruction uses trilinear sampling of the source volume with border replication, as in training. The lower panels show the two absolute coordinate maps in the same view and axis ranges, with the reconstruction and input as their respective textures. Ground truth enters after fitting, for plotting and coordinate error measurement.

The script saves the coordinate map and training settings to `data/bootstrap_updated/`, and the PNG and PDF to `figure/bootstrap_updated/`.

The original training launcher in `../legacy/0415-test0/train_sample_nll_1.sh` sets all three offsets explicitly. The original fit archive also records the same initialization. Mean Euclidean 3D coordinate error over the full image was 38.93 voxels for the starting plane and 27.39 voxels after updated training.

## MSE-only ablation

Run `MPLBACKEND=Agg python bootstrap_updated.py --edge 0` from `0415-test0`. This sets the image objective to unit-weight z-scored MSE and keeps both regularization penalties, the starting plane, seed, and training budget as above. The script saves separate `nll1_mse` coordinates and settings and `unimodal_mse` figures. Across figure files, residual color limits are computed independently for each predicted/true pair.

| Image loss | Mean 3D error (voxels) | p95 (voxels) |
|---|---:|---:|
| Mixed | 27.39 | 70.99 |
| MSE only | 11.99 | 56.07 |

## Longer MSE training

From `0415-test0`, run:

```sh
MPLBACKEND=Agg python bootstrap_updated.py --edge 0 --steps 2000 --checkpoints 200 500 1000
```

This reruns the same seeded trajectory from the horizontal plane at depth 250. The optimizer keeps its Adam state throughout. Each field is evaluated after the indicated number of updates. The final figure uses the same layout as the 200-step run. Checkpoint coordinates, settings and error summaries are under `data/bootstrap_updated/`. The darker region uses input intensity ≤80, as in the earlier depth-error diagnostic.

| Updates | Mean 3D | p95 3D | Depth MAE | Mean 3D in darker region |
|---:|---:|---:|---:|---:|
| 200 | 11.99 | 56.07 | 10.12 | 18.91 |
| 500 | 10.50 | 59.44 | 9.22 | 17.05 |
| 1000 | 9.57 | 58.03 | 8.65 | 15.52 |
| 2000 | 9.12 | 58.06 | 8.22 | 14.77 |

## What an epoch counts on this simulation

Both loops process the entire 300 × 900 image in one forward/backward pass and one Adam update per candidate. One legacy inner epoch and one current step count the same unit of optimization work. The legacy launcher sets 5,000 epochs **per outer block** and allows ten blocks, for a budget of up to 50,000 updates. The archived trainer supports plateau stopping, and the saved MSE coordinate map does not record its stopping step.

At each block boundary the archived trainer refits a rigid reference plane to its current coordinates, carries the MLP weights forward, and creates a new Adam optimizer. Its smoothing schedule changes across blocks. The current fit uses one initial plane, one Adam state, and a constant learning rate throughout. The regularizers also differ: the legacy launcher penalizes residual magnitude relative to the fitted plane, while the updated fit penalizes bending. Matching update counts alone does not reproduce the legacy trajectory.

To regenerate the 5,000-step figure and checkpoint table, run from `0415-test0`:

```sh
MPLBACKEND=Agg python bootstrap_updated.py --edge 0 --steps 5000 --checkpoints 200 500 1000 2000 3500
```

| Updates | Mean 3D error (voxels) | p95 (voxels) | Depth MAE (voxels) | Input–reconstruction correlation |
|---:|---:|---:|---:|---:|
| 2,000 | 9.12 | 58.06 | 8.22 | 0.9965 |
| 3,500 | 9.95 | 70.09 | 8.98 | 0.9979 |
| 5,000 | 10.20 | 73.95 | 9.30 | 0.9984 |

Step 2,000 had the lowest mean 3D error among the saved checkpoints. The 2,000-step coordinates reproduced the preceding run byte for byte. Later updates improved the intensity match and increased the error in the recovered coordinates on this simulation.
