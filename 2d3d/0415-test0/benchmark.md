# Xenium to microCT registration benchmark

[Consolidated evaluation](evaluation_report.md) · [Full report with figures](evaluation_report.html) · [Executed summary notebook](evaluation_report.ipynb)

[Multi-section follow-up](multisection.ipynb) · [Protocol and paired results for six new sections and the 30-section screen](multisection.md)

[Executed notebook](benchmark.ipynb) · [Full results](data/benchmark/core.csv) · [30 sections at 200 steps](data/benchmark/screen200.csv) · [50-step sensitivity](data/benchmark/screen.csv) · [Interactive 3B cells](figure/benchmark/cells_3B.html)

[Global pose benchmark](global_pose.ipynb) · [Prefilter and FFT results](global_pose.md)

## What was tested

The reference method is the result in [fft4_best_stages.png](figure/fft4_best_stages.png). It matches [fft4_7030_stages.png](figure/fft4_7030_stages.png) byte for byte. Both have SHA-256 digest `3305fdf7015241d769bda0721646f0b8ed12a6f4689e1f0d5b314f5584104c01`. The generating [stage script](plot_fft4_stages.py) and [training notebook](fft4_components.ipynb) identify the saved field as **MJB**. This matters because the reference combines warped Edge MIND with MSE. A comparison against MSE alone removes the edge term and changes the intensity weight.

The benchmark asks three separate questions.

1. **Can refinement recover a known surface?** Use both existing nonlinear CT simulations and a contrast-reversed version of the second. Rank by 3D error on the entire lattice. Examine p95 and maximum alongside mean and median.
2. **Does the improvement carry over to another bee?** Use the complete annotated section 0040243-3B, seven point pairs and seven curves, image metrics on channel 1, geometry, mapped cells and overlays. This is a previously explored development case. Its annotations have been inspected in earlier work. No marks or mark-derived transforms enter this benchmark's optimization, pose search, checkpoint choice or stopping.
3. **How sensitive is refinement to initialization?** Compare FFT candidate 4 with a flat start on all 30 available sections at two iteration budgets. Use the same optimizer within each pair. The 30-section comparison has image-based criteria only. No manual 3D success labels exist for the cohort.

All core conditions export a dense field. The core has 16 rows per case, including eight internal conditions and two starts for each of four external configurations. The two SimpleITK configurations share a library. The sample size is two synthetic geometries and one annotated real case. Reversing contrast does not create an independent geometry. The cohort includes 3B. These are descriptive comparisons, with one training seed and no independent test cohort.

## Reproduce the run

Run from `2d3d/0415-test0` in the repository. Use the existing `cos429` environment. The launcher resolves paths from its own directory. It honors `PYTHON_BIN`. The existing data files, prepared averages, rough affines, H5AD files, CT TIFF and saved 3B archives must be present.

```bash
export PYTHON_BIN=/opt/homebrew/Caskroom/miniconda/base/envs/cos429/bin/python
export MPLCONFIGDIR=/tmp/patch-mpl
export MPLBACKEND=Agg
./benchmark.sh all
"$PYTHON_BIN" test_benchmark.py
JUPYTER_RUNTIME_DIR=/tmp/bee-jupyter "$PYTHON_BIN" -m nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=300 benchmark.ipynb
```

To rescore existing maps, use `./benchmark.sh score`. To regenerate all new figures and the HTML alone, use `./benchmark.sh figures` or `python plot_benchmark.py`. The notebook reads the saved tables and panels. Run the figure command first after replacing any fields. The original three-panel image can be regenerated separately with `python plot_fft4_stages.py --dpi 180 --output figure/fft4_7030_stages.png`.

The local installation uses Python 3.12.14, PyTorch 2.15.0 on CPU, NumPy 2.5.2, SciPy 1.18.0, scikit-image 0.26.0, h5py 3.16.0, pandas 3.0.6, tifffile 2026.7.31 and Matplotlib 3.11.0. Additional packages are isolated in the ignored directory `data/benchmark_lib`. No user environment needs to be replaced. For a fresh copy with the project environment installed, these are the additional setup commands.

```bash
mkdir -p data/benchmark_lib/home/.config
python -m pip install --target data/benchmark_lib --no-deps SimpleITK==2.6.0 plotly==7.2.0 narwhals==2.31.0
mkdir -p data/benchmark_lib/STalign
rev=8a84bf1facc5173f7155400867a09c302125904e
for f in __init__ STalign _cells _lddmm _lddmm_common _lddmm_cpp _lddmm_torch _prefit _raster _transforms; do
  curl -LsS --fail "https://raw.githubusercontent.com/JEFworks-Lab/STalign/$rev/STalign/$f.py" -o "data/benchmark_lib/STalign/$f.py"
done
conda create --override-channels -c https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/ -c conda-forge -p "$PWD/data/benchmark_lib/tirl-env" python=3.12 fsl-tirl=3.6.2 -y
```

### Execution order and inputs

| Script | Action and output |
|---|---|
| [prepare_benchmark.py](prepare_benchmark.py) | Discover 30 section IDs in `../0414-inspects/data`, prepare channel 1 in the average frame, build the synthetic contrast case, run wide FFT and save poses. |
| [run_benchmark.py](run_benchmark.py) | Read the exact 3B MJB and MJ fields. Train all other required MLP fits and export rigid controls. Use `--refit` to train the archived arms too. |
| [run_external.py](run_external.py) | Run STalign in automatic and FFT4 modes using the official Python backend. |
| [run_sitk.py](run_sitk.py) | Run native SimpleITK Mattes MI and save the composite transform and dense field for each start. |
| [run_nmi.py](run_nmi.py) | Optimize an explicit NMI objective and verify that the exported SimpleITK transform agrees with the differentiable sampler. |
| [run_tirl.py](run_tirl.py) | Prepare coarse arrays and invoke the isolated FSL TIRL interpreter for MIND registration. |
| [run_cohort.py](run_cohort.py) | Run paired reduced-resolution fits across all 30 sections at 50 steps, then repeat with `--steps 200 --folder screen200`. |
| [eval_coords.py](eval_coords.py) | Independently evaluate `--suite core`, `--suite screen` and `--suite screen200`. Save images, validity, points and result tables. |
| [plot_benchmark.py](plot_benchmark.py) | Save panels under `figure/benchmark` and an offline interactive HTML file. |
| [test_benchmark.py](test_benchmark.py) | Check coordinate conventions, simulation reconstruction, coverage of the experiment matrix, planarity, transforms and 3B regression values. |

### Common coordinates and preparation

Use `data/benchmark/<case>/<method>_coords.npy` as the only registration output required by the evaluator. Cohort results have the additional directory `screen/` or `screen200/`. Arrays are float32 with shape `(H,W,3)`. Indices are zero-based, pixel centers are integers and the last axis follows the array axes. Every method maps **query to volume**. Fields contain absolute voxel coordinates, never displacements. Keep out-of-volume coordinates unchanged.

| Case | Image | CT axes and extent | Start |
|---|---|---|---|
| nll0, nll1 | `data/sample_nll_{0,1}.npy`, 300 × 900 | `cropped_img.npy`, 300 × 900 × 500. Its axes physically correspond to TIFF depth, row, column. | Fourth wide FFT pose or constant last coordinate 250. |
| contrast | `1 − sqrt(nll1 / max(nll1))` | Same CT, mask and `sample_nll_1_gt_coords.npy` as nll1. | FFT rerun after contrast change. |
| Xenium | 900 × 600. Rows 100–999 and columns 200–799 of the rough-aligned average. | Channel 0 of `Z1224-18TF_Segmentation-Interpolated.tif`. Rows 0–1012, columns 150–849, depths 400–699. | Fourth pose or row = h + 100, column = w + 50, depth = 100. |

The simulation controls are CT-derived. The intensity stress test changes contrast without changing anatomy. It cannot reproduce all differences between Xenium and microCT. Trilinear sampling at both known surfaces with border replication reproduces the two supplied images exactly.

For real images add **(0, 150, 400)** to get full TIFF row, column, depth. Permute to column, row, depth for display as x, y, z. The original 3B training archive stores coordinates relative to the smaller CT crop. Add **(100, 100, 0)** to those fields to sample the expanded CT. Remove 50 image columns from each side and subtract this CT shift only when reusing the historical annotation evaluator. The old standalone `ch1_ref` was prepared with a different rough transform. Here channel 1 is regenerated with the average affine using the repository's channel selector. The average contains channel 1, so that evaluation channel is correlated with training.

Every real input has already undergone rough affine preprocessing against TIFF depth 500. Fixed depth 100 is depth 500 in that frame. The comparison removes the subsequent FFT search only. Native or centered starts still benefit from the shared rough preprocessing.

### Initialization and objective

Use the original saved wide MIND-only FFT shortlist for 3B and its fourth candidate. On the other cases use the existing `initial_pose_candidates` wide search, zero Dice weight, beam 4, tilt knots −18°, 0°, 18° and three levels with initial spacing 20 voxels. Select index 3 by design to match the figure's rank, without consulting labels or evaluating alternative ranks. Rank 4 has no guarantee of being the best or even of matching the same orientation across sections. The original 3B pose is a historical choice, so performance from that start does not establish automatic pose selection on new cases.

The reference MLP maps normalized coordinates through three 64-unit ReLU layers and a zero-initialized 3-vector output layer. For the expanded Xenium field, multiply normalized horizontal inputs by 599/499 and scale outputs by (900, 500, 300). For simulations use the volume shape. Optimize one persistent network with AMSGrad Adam, seed 42, learning rate 0.001 and 200 updates. No early stopping or magnitude penalty. Use the final iterate. The initial Procrustes fit retains the orientation of the row and column basis even when the normal points downward.

- **Rigid** uses only the fitted plane. **Ours** adds a learned 3D displacement to the starting plane.
- The loss is 0.70 × warped Edge MIND + 0.30 × z-scored MSE + 2.5 × mean squared positive part of (0.5 − signed area) + 1 × bending. The reference edge term uses the repository's Sato ridges, hysteresis, proximity weights and shape contexts on an 8-pixel lattice. CT gradient energy is calibrated on the start, then soft edges, shape contexts and MIND are recomputed after each warp. The training sampler replicates border intensities.
- **Planar** subtracts the projection of each displacement onto the fixed initial normal before sampling or penalizing it. **MSE** replaces the entire mixture with z-scored MSE. **NCC** uses one minus global Pearson correlation. Those two objectives differ mostly by a scale factor after standardization, which changes the relative penalty weight. Neither uses edge terms.
- **Fixed** uses the same full objective from the flat start. **Jacobian only** removes bending and retains both data terms and the area penalty. Its archived 3B key is MJ. **Edge MIND only** removes the MSE term and gives the edge term unit weight. This additional exploratory control was run after observing failure under contrast reversal. It keeps the same penalties, seed and 200 steps. Report all conditions even when the expected benefit is absent.

### External baselines

All external methods receive the same average intensity image and CT domain as the MLP. Their optimized maps are evaluated on the original lattice. Their fitting resolution, update rules and budgets differ. Interpret the comparison as an evaluation of these concrete configurations. It cannot isolate the parameterization from all other implementation choices.

- [STalign 2.0.0](https://github.com/JEFworks-Lab/STalign/tree/8a84bf1facc5173f7155400867a09c302125904e) uses `LDDMM_3D_to_slice` with 5,000 iterations, CPU torch, defaults for the deformation prior and step controls, 5× block means, and clipping/scaling between the 0.5th and 99.9th percentiles. Physical centered axes use the CT pitch. Automatic prefit is enabled for native and disabled for the FFT4 start. In the latter case the forward affine is the inverse of the centered slice-to-volume pose in depth, row, column order. Use `build_transform3D(direction='b')` on the dense slice grid. This implementation uses a 3D velocity field. The planar MLP is the direct curvature control. A 200-step exploratory run is excluded from the primary tables.
- **SimpleITK 2.6.0 MI** uses a geometry-centered or FFT4 Euler rigid start, affine initialized from the rigid solution, then a cubic B-spline with mesh (5,5,1) before the affine. Only the central plane of a five-plane fixed lattice is unmasked. This gives the transform domain thickness without scoring fictitious observations. Native Mattes MI uses 32 bins, linear interpolation, physical-shift scaling and regular-step descent for up to 60 iterations per stage. The first ITK axis is the repository row. The CT and query are block averaged by five. Metadata records stop reasons.
- **SimpleITK transforms with NMI** use a separate PyTorch optimizer. Fit the same three stages with 60 Adam iterations each, learning rate 0.8, smooth 32-bin histograms with Gaussian width 0.65 bins and entropy ratio (H(X)+H(Y))/H(X,Y). Use the best training objective within each stage. Use the STalign intensity scaling, 5× block means and border sampling. The B-spline has three displacement components and coefficients tied across depth. Export the affine and cubic spline as an ITK composite. The code checks agreement at training locations with absolute tolerance 0.0004 voxel. This custom optimizer is distinct from native Mattes MI.
- [FSL TIRL](https://git.fmrib.ox.ac.uk/ihuszar/tirl) 3.6.2 is a custom library-based slice registration. Use `TxEmbed`, `TxAffine` and `CostMIND` on 10× block averages, with a centered or FFT4 start. NLopt BOBYQA optimizes the rigid correction and then 3D displacements at 3 × 3 nodes interpolated by SciPy thin-plate splines. The loss adds 0.00001 × mean squared control displacement. Budgets are 84 and 336 objective evaluations, initial step 10, tolerance 0.05, bounds ±80 and ±50 respectively. The rotation vector is scaled by 1/300 radians per parameter unit. This is a transparent adaptation of TIRL primitives, not a reproduction of a published MRI protocol. An initial finite-difference trial stalled and was replaced by BOBYQA for all cases.
- **xVI-LDDMM** is named in `../NOTICE.txt` without an implementation or citation. The similarly named [xIV-LDDMM-Particle](https://github.com/kstouff4/xIV-LDDMM-Particle) documents same-dimensional particle matching. No verified implementation for the requested continuous 2D-to-3D task was identified. Its result is missing. If an external map becomes available, save it as `xvi_fft4_coords.npy` in the matching case and run `python eval_coords.py --cases 0040243-3B --methods xvi_fft4 --output data/benchmark/xvi.csv`.

## Read the outputs

Each method has `*_coords.npy`, `*_ct.npy` and `*_valid.npy`. Resampling uses the same trilinear interpolation for every method. Invalid image samples are zero. The masks distinguish invalid samples from true zeros. In the main table, `in_bounds` is the percentage of the entire lattice inside CT and `coverage` is the percentage inside the reference tissue mask. On real data that mask is computed by the channel-1 Xenium edge pipeline. All simulations use the corresponding original CT section mask.

### Geometry

- For simulations compute Euclidean distance to the true 3D coordinate at **every** lattice location, including out-of-bounds predictions. Report the arithmetic mean, median, 95th percentile and maximum in original voxels. Fit rigid planes independently to the predicted and true warped surfaces by the repository's ordered-lattice Procrustes routine. The unsigned angle uses the cross-product norm and absolute dot product. Offset is the absolute projection of the fitted center difference onto the true fitted normal. This is a center-to-plane distance, not the minimum distance between infinite nonparallel planes.
- At each forward-difference cell take the cross product of row and column tangents and project onto the prediction's own fitted normal. Report the fraction below zero times 100, the percentage below 0.5 and the minimum signed area. This 2D surface has a 3 × 2 derivative. The signed projection is a local fold indicator, not a volumetric determinant or a test of global one-to-one correspondence. A globally flipped orientation can have zero folds.
- Bending is the mean interior sum across components of squared row and column second differences plus twice the squared centered mixed difference. It is evaluated in float64 on the exported field. An affine trend has zero second derivatives up to export rounding. Bending and folds cannot establish anatomical accuracy.

### Image metrics and 30-section screen

Channel 1 is evaluated consistently across methods. The evaluator computes NMI as the sum of marginal entropies divided by joint entropy using a 64 × 64 hard histogram over in-bounds pairs. The histogram range follows the valid data. NMI is related to the training criterion of the ITK arms. Edge F1 uses the existing Xenium ridge detector and CT Canny/outline detector with the repository's edge parameters. CT edges within five pixels of invalid support or the frame are suppressed. Precision and recall each allow a nearest-edge distance of five pixels. Reference edges outside the predicted volume still count against recall. This score shares some edge information with MJB. It is possible to match a silhouette in the wrong orientation.

The 30 pairs are an accelerated sensitivity experiment. Use the same architecture, seed, penalties, physical coordinate scaling and edge mixture at both starts. Pool reference intensities, starting grids and MLP inputs in 4 × 4 blocks. Sample the full CT at predicted block centers. Keep the full reference edge descriptor and reduce the CT edge stride from 8 to 2 and blur sigma from 3 to 0.75. Normalize tangent areas by 4² and bending by 4⁴. Evaluate the final network on the full grid. Repeat at 50 and 200 updates. The 3B cohort row therefore differs from the full-resolution MJB reference. For a full-resolution cohort use `python run_cohort.py --factor 1 --steps 200 --folder full200` and score it with `python eval_coords.py --suite full200`.

The screen requires a positive F1 change versus the same unrefined z=100 plane, coverage ≥95% and negative area <0.1%. Denominator is every available section. The criterion is an exploratory, deliberately permissive check and is sensitive to the starting orientation. The counts do not measure anatomical success. Inspect the paired changes, the 3B projected counterexample and the per-section values before drawing a conclusion.

### Points and cells

Each `*_cells.npz` contains `cell_id`, query `hw`, global TIFF `rcd_tiff`, zero-origin `xyz_um` and a Boolean `valid`. Read H5AD `obsm/spatial` in micrometers. Divide x and y by 0.2125 and subtract `uns/crop_coords/min`. Convert positions to five-pixel block centers with (p + 0.5)/5 − 0.5, apply the stored average moving-to-fixed affine in x,y order, reverse to row,column and subtract the expanded image origin (100,200). Bilinearly interpolate the coordinate field. Out-of-image positions produce NaNs. Out-of-volume coordinates are preserved and flagged. The TIFF ImageJ pitch is approximately 4.530526 μm per voxel, treated as isotropic. These coordinates specify relative positions without an independently measured world origin. The [3D scene](figure/benchmark/cells_3B.html) uses a lightly smoothed, 6× subsampled CT isosurface at intensity 87, the valid part of the MJB-warped Xenium average and all valid mapped 3B cells. Toggle layers in the legend and hover over cells for IDs.

For 3B, `*_marks.csv` stores the seven mapped positions, their target positions on the chosen CT plane and projected errors. The existing annotation evaluator projects onto that plane, measures point distances in pixels and averages the two directions of nearest-sample distances for each pair of curves with 64 arc-length samples per curve. Report mean and median over seven pairs per type. `P1…P7` and `C1…C7` retain each pair. The additional `plane_gap_um` is a distance to the selected plane's marks in 3D. **It is not independent landmark TRE.** A wrong choice of CT depth affects every proxy target.

For independent expert 3D landmarks, supply a CSV with columns `case,h,w,row,col,depth`. Use expanded query indices and global TIFF target voxels. Run `python eval_coords.py --cases 0040243-3B --targets independent.csv --output data/benchmark/tre.csv`. The evaluator writes mapped positions and per-pair 3D TRE in μm plus mean, median and p95. This path is unit-tested with a known one-voxel offset. No independent target file was available here.

## Quality checks and interpretation

The tests cover exact ground-truth image recovery, translations and local inversions, a linear subpixel field, points outside the query, a known one-voxel TRE, ITK row ordering and STalign affine inversion. The completed-run tests require each case × method row, finite shared scores, four planar projections with maximum normal residual below 0.001 voxel, STalign initialization flags and reproduction of the archived 3B medians. All cells and images are generated after registration. No mapped cell or annotation is used to tune an individual run.

The plotted grids use each recovered surface's own fitted frame. Color shows distance along its normal, clipped at ±30 voxels. Grid views autoscale to show the full surface. The upper panels use identical CT gray windows, cyan channel-1 edges and a separate color for invalid support. A low geometric error, good texture agreement, and plausible deformation are different observations. Read the tables together.

## Results of this run

The [notebook](benchmark.ipynb) includes all 64 core rows and both initialization screens. On the seven projected 3B point pairs and seven curves the reference had the lowest mean errors in this experiment. Curve and point medians tell a different story.

| 3B method | Point median | Point mean | Curve median | Curve mean |
|---|---:|---:|---:|---:|
| FFT4 rigid | 36.86 | 37.72 | 23.35 | 33.67 |
| MJB | 26.98 | 31.82 | 26.57 | 26.23 |
| Planar MLP | 22.59 | 35.89 | 27.22 | 33.08 |
| Jacobian only | 38.49 | 39.37 | 40.31 | 34.98 |
| Fixed depth | 188.19 | 252.04 | 261.87 | 241.35 |
| STalign from FFT4 | 44.73 | 46.23 | 41.30 | 43.48 |
| SimpleITK MI from FFT4 | 31.02 | 50.94 | 54.33 | 50.40 |
| ITK NMI from FFT4 | 33.02 | 46.51 | 49.63 | 48.82 |
| TIRL from FFT4 | 111.09 | 106.10 | 79.71 | 90.06 |

All table entries are projected pixels. The MJB field maps 20,195 of 20,197 3B centroids inside the CT crop. This counts positions without validating cell identity or depth.

On the original two CT warps the planar-to-curved change lowered mean error from 13.05 to 7.80 and from 20.04 to 8.78 voxels. MSE and NCC both did better on these same-contrast controls. Removing bending slightly lowered p95 on both original simulations while increasing measured bending. The results provide no consistent evidence that the bending penalty lowers tail error. Native SimpleITK MI from FFT4 reached 158.35 voxels mean error on warp 1, whereas centered MI reached 6.11. No failed fit was discarded.

Under contrast reversal, MJB reached **375.76 voxels** mean error and just **40.22%** full-grid support despite zero negative projected areas. Edge MIND alone reached 24.32, the rigid start 19.60 and ITK NMI from FFT4 4.92. This severe drift makes contrast sensitivity and lack of an explicit field-of-view constraint priorities for further testing. It does not establish that an extra penalty would solve the failure.

The 50-step image screen passed 17/30 FFT4 and 27/30 fixed-depth fits. At 200 steps it passed 28/30 and 30/30. FFT4 exceeded fixed-depth F1 on 9/30 sections at 200 steps. Both 3B runs passed, yet their projected point medians were 31.61 and 169.47 pixels respectively. More annotated sections and independently localized CT targets are required to estimate anatomical success.
