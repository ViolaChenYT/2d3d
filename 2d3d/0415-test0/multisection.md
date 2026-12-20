# Edge MIND after FFT4 across Xenium sections

[Consolidated evaluation](evaluation_report.md) · [Full report with figures](evaluation_report.html) · [Executed summary notebook](evaluation_report.ipynb)

[Executed notebook](multisection.ipynb) · [Full-resolution results](data/multisection/focus.csv) · [30-section results](data/multisection/screen.csv) · [Full-resolution differences](data/multisection/focus_pairs.csv) · [30-section differences](data/multisection/screen_pairs.csv)

## What the comparisons show

**Refining the FFT4 plane helped on all six new sections by whole-image Dice and NMI.** The isolated Edge MIND effect is smaller and varies by section. In the fixed-weight comparison, 1A, 2A and 3A improve on Dice, NMI and edge F1 together. 5B improves on Dice alone among these three. 6B and 7B lose on all three. Those differences are descriptive and do not establish an A/B grouping effect.

| Six new sections, mean | Dice ↑ | NMI ↑ | Tissue NMI ↑ | Edge F1 ↑ | sdLogJ ↓ | Bending × 10⁴ ↓ | J < 0.5 (%) ↓ | Gene η² ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rigid FFT4 | 0.743 | 1.0412 | 1.0169 | 0.290 | 0.00003 | <0.001 | 0.00 | 0.180 |
| 1.00 MSE | 0.866 | 1.0818 | 1.0161 | 0.435 | 0.334 | 8.81 | 6.36 | 0.277 |
| 0.30 MSE | 0.861 | 1.0805 | 1.0157 | 0.420 | 0.324 | 7.62 | 3.83 | 0.279 |
| Full blend | 0.869 | 1.0788 | 1.0149 | 0.444 | 0.290 | 8.70 | 2.08 | 0.256 |

**The most consistent benefit of Edge MIND was lower area variability.** sdLogJ fell in 4/6 native fits and 22/30 pooled fits. The native blend reduced the mean fraction of strongly compressed cells by 1.76 percentage points relative to 0.30 MSE. Native bending improved on only 3/6 and increased on average. In pooled training, bending fell in 29/30, with a mean drop from 0.000990 to 0.000419. Every evaluated map had zero nonpositive projected cells.

**Image and gene metrics do not support a general accuracy gain from Edge MIND.** In pooled training Dice fell from 0.867 to 0.849 and NMI from 1.0799 to 1.0738 versus matched deletion. Expression η² improved on only 1/6 native and 11/30 pooled sections. Raw within-cluster variance fell on average, but CT contrast also fell. The refined flat start beat the FFT4 blend on Dice in 27/30, whereas the FFT4 blend had higher gene η² in 25/30. Even though pooled refinement increased whole-image NMI over rigid FFT4 in 30/30, tissue-only NMI increased in only 2/30. The large outline effect deserves separate treatment from internal anatomical agreement.

### What to inspect in the overlays

The [1A comparison](figure/multisection/0040243-1A_grid.png) shows closer outline agreement at the top of the displayed section with the blend. In [7B](figure/multisection/0040243-7B_grid.png), the bottom of the Xenium mask extends well beyond the CT foreground in both the FFT4 plane and the blend. Both intensity-only fits recover part of that foreground. The blend has 99.77% tissue coverage but only 0.770 Dice. Nearly all tissue pixels sample inside the CT crop, yet many hit background. The [6B comparison](figure/multisection/0040243-6B_grid.png) also has a large unmatched area at the bottom.

**7B follow-up.** The lower foreground is already missing on the rigid FFT4 plane. In a [matched full-resolution test](diagnose_7b.md), keeping the blend fixed and changing the starting pose raises Dice from 0.770 (FFT4) to 0.841 (FFT1) or 0.891 (rough flat). The original 7B comparison measures recovery from a poor initial outline. The rough affine uses masks at TIFF 500, so higher overlap on the flat start alone cannot validate depth. See [the three starts and both losses](figure/diagnose_7b.png).

For a diagnostic landmark study, 1A, 5B and 7B span a gain with Edge MIND, a mixed result and a suspected pose error. This would be a deliberately selected subset. Blind the annotator to the fits, record uncertainty and use a separately sampled set for an unbiased estimate. The maps alone cannot assign anatomical truth.

## Design

The main question is what changes when 0.70 warped Edge MIND is added to 0.30 z-scored MSE after FFT4. A second question is how the blend compares with standard 1.00 MSE. The first holds the MSE coefficient constant. The second also changes the balance between MSE and regularization. Neither holds the total gradient magnitude constant. Do not assign the entire gain over the rigid initialization to a single term.

1. **Full-resolution replication.** The requested labels occur in two series. Use 0040243 to match the original 3B case. Train on the six specified additional sections 1A, 2A, 3A, 5B, 6B and 7B. This produces 18 new MLP fits and six FFT4 planes. Include 3B for context with its original archived `fft4_best_stages` MJB field and three previously computed controls. Keep the six-section results separate from the seven-section summary. Compare each section with itself.
2. **All 30 sections.** Include all 15 labels in each of 0040240 and 0040243. Reuse the [saved 200-step screen](benchmark.md) for unrefined z100, refined z100 and refined FFT4. Add the unrefined rigid FFT4 plane and train a matched 0.30 MSE deletion from FFT4 for each case. The five conditions give 150 rows. The six new sections and 3B occur in this screen as well. Never sum these sample sizes.
3. **Reference checks.** Read the simulated fields' existing errors from the [loss study](fft4_loss_ablation.md), including the contrast reversal, which reuses the second geometry. These have true Euclidean errors over every pixel, plus fitted plane angle and offset. The existing 3B points and curves measure projection onto an annotated plane. Only the simulation has dense geometric truth. See the [external benchmark](benchmark.ipynb) for STalign, SimpleITK and TIRL. The extra sections test the loss and start choices.

## Training and outputs

All registrations use the saved rough alignment toward TIFF depth 500, followed by the section's fourth candidate from a wide FFT MIND search for FFT4 runs. Search uses a 900 × 500 window, and refinement uses the expanded 900 × 600 image. The input is the prepared **channel average**, matching the figure. The candidate rank comes from previous work on 3B. Its reuse across cases avoids selecting an initialization using evaluation scores. Manual marks, gene counts and post-fit metrics do not enter training or stopping.

The loss is a weighted sum of the warped edge descriptor and z-scored intensity MSE plus a 2.5 weighted squared hinge below oriented area 0.5 and unit bending penalty. Use the original three hidden layers of width 64, zero output initialization, 200 Adam AMSGrad updates at 0.001, seed 42, edge stride 8. The final iteration is evaluated. The flat start is at local crop depth 100, corresponding to global TIFF depth 500. Both starts inherit the same rough preprocessing.

The 30-section screen uses the same coefficients and update count but pools 4 × 4 blocks of inputs and starting coordinates, evaluates CT samples at predicted block centers, scales the CT descriptor blur and stride with the coarser lattice, and normalizes derivatives for grid spacing. The MLP exports full-resolution fields. This changes optimization. Report screen and native training separately. In the screen the refined FFT4 blend is `fft4`, in the full experiment it is `full`. In both, `fft` is the rigid plane and `no_edge` is the matched deletion.

Each map is a float32 array in local CT **row, column, depth** order. Add [0,150,400] for global TIFF coordinates. Channels are in array order. Physical xyz uses column, row, depth multiplied by 4.530525767 µm. Trilinear interpolation in the CT crop yields the resampled CT and a validity mask. The [coordinate evaluator](eval_coords.md) transforms H5AD cell locations using the crop origin, pixel size, downsampling and saved rough affine, then interpolates the three map components at each 2D cell location. Each `*_cells.npz` includes cell ID, query pixel, TIFF location, µm position and validity.

## Annotation-free measurements

- **Overlap.** Reuse the shared semantic alignment pipeline. The log-adjusted channel 1 density uses Gaussian σ=6 and 0.6 times the Otsu threshold. CT uses percentile normalization (1 to 99.5), Gaussian σ=4 and Otsu. Both discard components of at most 2,000 pixels, close with a radius-7 disk and fill holes. Outside-volume CT pixels are set to zero on resampling and excluded from the final CT mask. Xenium foreground there counts as a miss. Dice is twice the intersection over the sum of areas. IoU divides the intersection by the union. These describe the same overlap in two scales. Coverage reports the percent of Xenium foreground sampled inside the crop.
- **Similarity.** Use 64-bin empirical NMI, (H(X)+H(Y))/H(X,Y), with NumPy histogram ranges from the samples. Compare on the intersection of all valid CT supports for that section within that experiment. `common_pct` measures that fraction of the grid. `nmi_tissue` also requires Xenium tissue. `nmi_valid` uses each field's own support for comparison with earlier tables. NMI is a held-out metric. The channel contributes to training, so this is not an independent acquisition. Edge F1 with a five-pixel tolerance reuses the shared edge detectors and is a secondary diagnostic related to the optimized descriptor.
- **Regularity.** A 2D-to-3D derivative is rectangular. For each grid cell take the dot product of the cross product of forward row and column differences with the oriented unit normal of the fitted rigid plane for that map. Report percent J ≤ 0, percent J < 0.5, and population SD of natural log J over positive J. The projected area can detect local reversals and misses global flips and some self-intersections. It is not a volumetric deformation determinant. Bending averages the squared Hessian norm over all interior grid positions, summing all components and counting the mixed derivative twice. Subtracting an affine plane leaves second derivatives unchanged up to roundoff. Units are voxel² per pixel⁴. Nearly zero rigid values reflect float32 storage.
- **Expression.** Within each section, remove zero-library cells, normalize gene counts to 10,000 and take log1p. Perform centered PCA retaining 15 components and K-means with eight clusters, ten starts and seed 42. These descriptive groups have no cross-section identity. Registration never sees gene counts. Freeze labels and restrict all arms to identical in-bounds cells, verifying ID order. Sample CT trilinearly at continuous mapped cell locations. Save cluster codes, eligibility and intensities. `within_var` divides pooled within-cluster squared deviations by the cell count. η² = 1 − within_var / total variance adjusts for overall CT contrast. A constant signal is undefined. Compare against rigid and the mean of 99 reproducible label permutations. Shuffling breaks spatial autocorrelation and supplies only a descriptive null. Even high η² can reflect cell density or tissue boundaries. The 30-section screen uses 683,774 shared cells among 689,455 cells with positive counts. Each section has one vote.
- **Serial consistency.** The [dataset notes](../NOTICE.txt) describe different bee brains. Region and crop identifiers do not show that a pair forms adjacent sections in one bee. The T and flow files therefore cannot establish expected section spacing. No adjacency score is reported.

Report means over sections, raw paired differences, medians of differences and exact counts higher, lower and tied. Lower is preferred for folding, area dispersion, bending, strong compression and raw within-cluster variance, with the contrast caveat above. CT standard deviation has no preferred direction. The study is descriptive, with a single training seed on new sections and several correlated outcomes. The [3B sensitivity experiment](edge_mind_contribution.md) shows why the effect can change with seed.

## Reproduce the experiment

From this directory, use the existing cos429 environment and [benchmark](benchmark.md) inputs including the prepared 30 cases, `screen200` fields, companion sampling arrays, `screen200.csv` and [original ablation](fft4_loss_ablation.md) fields and scores. The launcher uses the local cos429 interpreter unless PYTHON_BIN overrides it. It runs both experiments, scores, then executes the notebook, which calls the plotting script.

```bash
bash multisection.sh all
```

The component commands, suitable for rerunning just one step, are

```bash
python fit_sections.py
python run_cohort.py --steps 200 --folder drop200 --drop-edge
python multisection.py --suite screen
python multisection.py --suite focus
MPLBACKEND=Agg python plot_multisection.py
bash multisection.sh notebook
```

The [fit guide](fit_sections.md) includes case-level commands. [Plot instructions](plot_multisection.md) explain the nine PNGs. The score CLI supports `--clusters 8 --pcs 15 --seed 42 --n_init 10 --permutations 99 --target_sum 10000 --bins 64 --radius 5 --threads 2`. Use the same label settings for both suites. These control evaluation only. To regenerate tables and the notebook without refitting use `bash multisection.sh score`.

- Native fields, CT images, validity and cell arrays live under `data/fft4_loss_ablation/<case>/`. Cohort inputs live under `data/benchmark/<case>/{screen200,drop200}/`.
- Scores and settings live in `data/multisection/{focus,screen}.{csv,json}`. Each suite's case directory contains `masks.npz` and `expression.npz`, with −1 for cells without counts. Screen case directories also contain the rigid and deletion outputs evaluated on the same grid as the saved screen.
- For a future blinded landmark subset, collect 5–10 paired targets per case from independently selected images. Use a CSV with `case,h,w,row,col,depth` columns. The first pair indexes the expanded query grid and the last triple indexes the full TIFF, all zero-based. Run `python multisection.py --targets targets.csv` and then `bash multisection.sh notebook`. The evaluator bilinearly interpolates the map and computes Euclidean distances in µm. Do not use projected 3B plane annotations as true volumetric targets.
