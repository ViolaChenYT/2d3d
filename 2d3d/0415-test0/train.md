# Fit the FFT4 surface

[run_benchmark.py](run_benchmark.md) runs the optimizer. It uses the fourth
wide MIND-only FFT candidate, the expanded 900 × 600 Xenium reference and
1013 × 700 × 300 CT crop. Run from this directory in the benchmark environment.

```bash
python run_benchmark.py --cases 0040243-3B --methods ours --refit
```

This replaces the benchmark coordinates and JSON in
`data/benchmark/0040243-3B/`. Omit `--refit` to export the reference MJB
field from `data/fft4_7030_fields.npz` with the CT crop offset restored.
[The training notebook](fft4_components.ipynb) contains the original fit
and regularizer comparisons.

`train.py` provides the network wrapper, target normalization and loss.
The seeded network starts with zero displacement. Adam with AMSGrad takes
200 updates at 0.001 with seed 42. The objective is

    0.70 × warped Edge MIND + 0.30 × standardized MSE
    + 2.5 × signed-area penalty + 1.0 × bending energy

The area term uses the initial plane normal and a 0.5 threshold. Bending
uses second differences of displacement. The [ablation study](fft4_loss_ablation.md)
holds the remaining coefficients fixed for each deletion. Manual landmarks
enter scoring only. See [the equations](registration_methods.tex) and
[benchmark protocol](benchmark.md) for coordinates and controls.

# train.py

## Purpose

`train.py` is the main entry point for alternating rigid-plane fitting and
residual alignment.

Given a 3D source volume `(H_vol, W_vol, D_vol)` and a 2D reference image
`(H, W)`, it alternates between:

1. fitting a rigid plane

       G(h, w) = p + u(h) * e1 + v(w) * e2

   to the current absolute sampling coordinates `R(h, w)`, and

2. continuing to train a persistent coordinate-MLP whose output always means
   residual coordinates relative to the fixed initialization plane `R_init`,
   so that

       R(h, w) = R_init(h, w) + Delta(h, w)

   reconstructs the reference.

The rigid fit is still used inside each alternation block, but only to define:

- the reference normal for the Jacobian barrier
- the local residual magnitude penalty `R - G`

At the start of each outer block, the image term can also be coarse-to-fine
smoothed with a Gaussian schedule shared by the 3D source volume and the 2D
reference image, decaying linearly from `sigma_start` to `0`.

## Loss

For each inner training block:

    L = L_mse + lambda_J * L_neg_Jdet + lambda_v * L_magnitude

- **L_mse**: z-score normalized MSE between the warped source slice and the
  reference image. This is evaluated on the per-block smoothed volume/query
  pair when `sigma_start` is nonzero.
- **L_neg_Jdet**: orientation barrier on the absolute sampling surface using
  the rigid-fit normal `n0 = e1 x e2`.
- **L_magnitude**: mean squared local residual magnitude `mean((R - G)^2)`.

## Outputs

| File | Description |
|---|---|
| `data/{output_name}_coords.npy` | `(H, W, 3)` float32 absolute sampling coordinates `(row, col, depth)` |
| `data/{output_name}_residual.npy` | `(H, W, 3)` float32 residual coordinates relative to the final rigid plane |
| `data/{output_name}_baseline.npy` | `(H, W, 3)` float32 final rigid baseline coordinates |
| `data/{output_name}_plane_fit.npz` | final plane parameters `p, e1, e2, n0` and initialization metadata |
| `figure/{output_name}_result.png` | three-panel target / pose-only / final warped image with final plane parameters |

## Usage

```bash
python3 train.py \
    --volume_path /path/to/cropped_img.npy \
    --reference_path /path/to/data/sample1.npy \
    --init_x 0 \
    --init_y 0 \
    --init_z 250 \
    --alt_iters 6 \
    --epochs_per_alt 500 \
    --lr 0.005 \
    --lambda_J 2.5 \
    --lambda_v 0.0005 \
    --device cpu
```

## Estimated initial plane

Pass `--initial_pose_path data/<reference_stem>_initial_pose.npz` to initialize from a specific saved pose. This enables pose initialization by itself.

Add `--init_guess=True` to the training command to start from the saved rigid
plane in `data/<reference_stem>_initial_pose.npz`. If the file is missing,
training calls the standalone estimator entry point's shared estimation and save
function with the loaded volume, full reference, and optional nominal origin. Omitting all three origin flags passes `None` to the estimator. Flat initialization with `--init_guess=False` retains its original defaults. The network's
zero initial displacement then samples the estimated plane. Each rigid refit
preserves its fitted row and column directions, including downward-facing normals.
The nominal flat origin remains the convention for simulation ground-truth flows.
Pose files with a candidate shortlist enter the screening phase below.
See [estimate_initial_pose.md](estimate_initial_pose.md) for the pose convention.

A channel-first reference `(C,H,W)` supplies all channels to pose estimation. For deformation training and its result figure, the target is the arithmetic channel mean, matching the average-reference convention in the Xenium export. A singleton channel gives the original grayscale target.

## Candidate selection and stopping

Candidates start with identical network weights and independent Adam state. Every 20% of the per-path budget (rounded up to a whole update), training ranks active candidates by unsmoothed z-scored image MSE plus the Jacobian and freshly refitted rigid residual penalties. It keeps the better half, rounding the survivor count up. Ties favor the earlier prefilter rank. For ten candidates and 300 updates, the pool sizes are 10, 5, 3, 2 and 1 at steps 0, 60, 120, 180 and 240 if all remain unconverged. The total is at most 1,260 Adam updates across those paths.

Each candidate checks its own plateau every `--check_every` updates from the start. An absolute loss improvement greater than `--min_delta` resets its patience counter. On a shared checkpoint, converged candidates finish first, then halving applies to those still running. A sole remaining candidate continues until convergence or its step limit. Set `--patience 0` to disable plateau stopping while keeping halving.

The final output uses the coordinates with the lowest finite loss at the update where a candidate actually finished, including pruning, convergence, and the step limit. The plane-fit NPZ stores per-rank `terminal_losses`, `terminal_steps`, `terminal_reasons`, the one-based `selected_rank`, and its `selected_loss`. The `screen_steps` array and `screen_losses` matrix record halving rounds (columns in original rank order, NaN for inactive ranks). `steps_run` and `output_step` describe the winner and `last_global_step` records when the final active path finished.

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--volume_path` | required | Path to `(H_vol, W_vol, D_vol)` `.npy` volume |
| `--reference_path` | required | Path to `(H, W)` or `(C, H, W)` `.npy` reference image |
| `--screen_fraction` | `0.2` | Fraction of the update cap between halving rounds |
| `--check_every` | `10` | Updates between convergence checks |
| `--patience` | `5` | Consecutive checks allowed without significant improvement |
| `--min_delta` | `0.0001` | Minimum absolute loss decrease for resetting patience |
| `--init_guess` | `False` | Enable pose initialization with `--init_guess=True` or `--init_guess` |
| `--init_x` | `0.0` | Initial top-left coordinate along the first volume axis |
| `--init_y` | `0.0` | Initial top-left coordinate along the second volume axis |
| `--init_z` | `250.0` | Initial plane depth coordinate |
| `--alt_iters` | `6` | Number of rigid-fit / residual-training alternations |
| `--epochs_per_alt` | `500` | Optimization iterations in each residual-training block |
| `--lr` | `0.005` | Base Adam learning rate |
| `--lr_decay` | `1.0` | Per-alternation multiplicative LR decay when rebuilding the optimizer |
| `--sigma_start` | `1.0` | Gaussian smoothing sigma at the first outer block for both volume and query |
| `--lambda_J` | `2.5` | Weight of the orientation barrier |
| `--lambda_v` | `0.0005` | Weight of the residual magnitude loss |
| `--jac_eps` | `0.5` | Hinge threshold for the orientation barrier |
| `--device` | `cuda:0` | PyTorch device string |
| `--log_every` | `100` | Print frequency within each inner training block |
| `--output_name` | stem of `reference_path` | Output file stem |

## Notes

- The network weights are preserved across alternations.
- Adam optimizer state is rebuilt after each rigid refit, using learning rate
  `lr * lr_decay**alt_idx`. This keeps the residual field persistent while
  avoiding stale moments after the fitted rigid plane changes.
- At outer block `k`, the smoothing sigma decays linearly from `sigma_start`
  to `0`. The final outer block always uses `0`.
- Gaussian smoothing is recomputed only once per outer block, not inside the
  inner optimization loop.
- Pixel and voxel spacing are assumed isotropic and equal.

## Idempotency

Output directories are created with `exist_ok=True`, and existing output files
are overwritten on rerun.

With `--init_guess true`, the pose search accepts `--normal_sign` and
`--row_sign` as described in `estimate_initial_pose.md`. For example,
`--normal_sign 1 --row_sign 1` selects a positive-depth normal and a
positive row direction. These priors apply to initialization. When an explicit
pose file is supplied, every candidate must satisfy any requested signs.

For MIND, the residual penalty coefficient in the objective is automatically
0.25 times the configured `--lambda_v`. MSE uses the configured value directly.
Both training and candidate evaluation use this scaling. The log and saved
plane NPZ report the configured and effective coefficients.

## Semantic neural registration on Xenium 0040243 section 3B

From this folder, run these commands with the project Python environment active.

```bash
bash train_semantic_3B.sh
python3 evaluate_semantic_3B.py
```

The wrapper prepares missing inputs. Rerun `python3 prepare_semantic_training.py`
after changing the saved pose shortlist, masks, stains or volume. The default
run uses CPU, seed 42, Adam at 0.0005, three blocks of 100 updates,
50% pruning every 60 steps, and the standard early stopping checks.
Outputs use the stem `xenium_0040243_3B_semantic_nn_seed42`.

Each silhouette candidate receives the notebook's membrane/nuclear semantic
affine refinement. Its affine coordinates form the network's zero-output start.
The full displacement is measured from that start, while the saved residual
is measured from a refitted rigid plane. The training loss is one minus
the mean compatible soft Dice over present target channels, plus the existing
Jacobian and rigid-plane residual penalties. CT tissue, neuropil, cell-body
and layered maps come from 101 uniformly spaced axial sections including both
endpoints. The maps use fixed Gaussian smoothing (sigma 4 voxels in each
direction) in place of the raw-intensity smoothing schedule. Training samples
them trilinearly in original voxel coordinates, with border extension.
The CT classes are estimated from axial slices and can differ from those
estimated on an oblique plane during initialization.

The evaluator uses full-grid overlap for every stage. The projected control
removes neural displacements normal to the initial plane. The affine-fit
control approximates the final surface with a least-squares affine map.
Both are post hoc comparisons. The notebook's initial pose ranking uses
a different evaluation mask and 2D CT segmentation.

## Optional MIND on contour shape context

Set `--edge_weight` from 0 (default, unchanged image loss) to 1 (edge MIND alone). For example, `--loss mind --edge_weight 0.5 --edge_stride 8` averages intensity MIND and edge MIND. The same option works with `--loss mse`. These terms differ in scale. The existing residual penalty follows the base loss choice, including the quarter factor for mind. Training, candidate screening and stopping use the same mixture. Semantic map mode is separate.

The fixed descriptor grid is computed per initial plane. Only the image term can directly constrain normal motion. See [edge_mind.md](edge_mind.md) for the historical controlled experiment and [registration_methods.tex](registration_methods.tex) for the current method. No manual data is needed for training.

### Computing shape context on the deformed image

With a positive edge weight, use --edge_mode warped to compute the morphology loss on the current sampled CT image in both training and evaluation. The default mode fixed retains the original plane descriptors. Example settings are --loss mind --edge_weight 0.5 --edge_mode warped --edge_stride 8. See [warped_mind.ipynb](warped_mind.ipynb) for the depth gradient and evaluation. A separate 3D descriptor volume is unnecessary.

## Wide FFT followed by learned deformation

Run `./train_fft_mind.sh` from this directory with PYTHON_BIN pointing to the project Python. It refreshes the separate wide FFT shortlist with zero Dice and trains all four candidates using the existing warped morphology objectives. The default sample is xenium_0040243_3B. Model outputs use data/<sample>_fftfit_<key> with keys blend, edge and mseblend. The previous silhouette and contour experiments retain their own filenames.

The optional --save_stages flag saves each active candidate's post-update coordinates before screening and at block ends, named <output_name>_rank<R>_step<S>.npy. It has no effect on the objective, optimizer, screening or stopping. The [results notebook](fft_deformation.ipynb) uses the default 50-update schedule with screening at steps 10 and 20, rigid refitting after step 25 and final output at step 50. Its rigid fit panel isolates the rigid component of the final surface. It reads the manual annotations only after the trained fields have been selected.

See [stage figures](figure/xenium_0040243_3B_fftfit/) and [evaluation CSV](data/xenium_0040243_3B_fftfit_metrics.csv). Errors are relative to projections on the original annotated plane, whose depth can differ from the estimated surface.

## Bending energy for a full 3D field

Use --lambda_b 235.05659777651385 --lambda_v 0 --lambda_J 2.5 --jac_eps 0.5 to reproduce the selected regularization setting in [the sweep](bending_sweep.md). This coefficient was calibrated on one simulation. It is not a recommended universal default. A positive --lambda_b switches off magnitude regularization unless --lambda_v is explicitly supplied. A Jacobian-only control needs both --lambda_v 0 and --lambda_b 0. Omitting both options preserves the old baseline. MIND's quarter factor applies only to the magnitude coefficient.

The implementation differences all three displacement channels on the unit reference grid before adding the absolute sampling coordinates. The same coefficient applies during training, candidate screening, validation and termination. The rigid fit still sets the reference normal. When magnitude is off, uniform translations and affine changes have zero bending cost. Check the displacement, orientation and strain maps separately.

Use --trace_every 5 for a diagnostic CSV under data/ named <output_name>_trace.csv. Rows record completed updates before the next step, including step 0 and the last pre-update state. Component gradients are unweighted Euclidean norms over network parameters. The total loss uses the training weights. Computing gradients of inactive terms costs additional time and does not contribute to the optimizer update.
