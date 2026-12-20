# What matters after FFT initialization?

[Consolidated evaluation](evaluation_report.md) · [Full report with figures](evaluation_report.html) · [Executed summary notebook](evaluation_report.ipynb)

[Multi-section follow-up](multisection.ipynb) · [Protocol and paired results for six new sections and the 30-section screen](multisection.md)

[Executed study](fft4_loss_ablation.ipynb) · [Per-fit measurements](data/fft4_loss_ablation/scores.csv) · [Paired changes](data/fft4_loss_ablation/effects.csv) · [Three-seed ranking](data/fft4_loss_ablation/ranking.csv)

## The question

How much does the starting plane help, how much does subsequent optimization add, and which component of that optimizer matters most? The target method is the 3B field shown in `fft4_best_stages.png`. The comparison holds the fourth FFT candidate fixed when removing loss terms. There is no further search or reranking. The flat-plane runs are separate controls for initialization.

### Endpoints

For 0040243-3B we measure each of the seven annotated point pairs and seven curve pairs on the entire original annotation frame. The summary in pixels gives equal weight to **mean point error** and **mean curve error**. With seven of each, this also equals the average of all 14 pair errors. It is one descriptive ranking choice. Point and curve results are also provided separately, with medians and per-pair changes. These annotations are projected onto a previously selected CT plane and cannot validate the true 3D depth. This is a previously studied development section.

For each loss term compute the error after removing the term **minus** the full model error, matched by case and seed. Positive values mean that including the term helped. Report the averages of those paired differences over seeds 42, 7 and 123, their observed ranges, and how often they are positive. All three seeds use the same anatomy. The range measures optimization variability, not uncertainty across specimens. The leave-one-out check removes each annotation pair once, recomputing the affected group mean from the six remaining pairs while retaining equal weight for the two groups. These extrema are sensitivity checks, not confidence limits.

For each simulation we report original-voxel distances between predicted and known 3D coordinates on the full lattice. Mean and p95 are separate endpoints. Warp 0 and warp 1 are two distinct nonlinear deformations of the same CT. The contrast stress case reuses warp 1 with an inverted square-root remapping. These controls are not pooled with real projected errors.

## Experiment design

All main runs start with the same FFT4 plane per case. The coordinate MLP has three width-64 ReLU hidden layers and a zero-initialized output layer. Training uses the full section, AMSGrad Adam at 0.001 for exactly 200 steps, without early stopping. Every run in a seed starts with the same network parameters. The reference objective is

```text
0.70 × warped Edge MIND + 0.30 × z-scored MSE
+ 2.5 × mean(max(0, 0.5 − signed area)²) + 1.0 × mean bending energy
```

The edge term recalculates CT descriptors on each sampled surface, with a stride of eight pixels. The area penalty uses forward differences projected onto the starting normal. Bending sums squared pure second differences and twice the squared mixed second difference of displacement. There is no magnitude penalty. Annotation data are read only at evaluation time. The stored FFT4 initialization and the reference fit were chosen in earlier development work.

| Condition | Edge MIND | MSE | Jacobian | Bending | Purpose |
|---|---:|---:|---:|---:|---|
| FFT4 start | 0 | 0 | 0 | 0 | Rigid plane before learning |
| Full MJB | .70 | .30 | 2.5 | 1 | Exact reference |
| Remove Edge MIND | 0 | .30 | 2.5 | 1 | Contribution of the edge term |
| Remove MSE | .70 | 0 | 2.5 | 1 | Contribution of direct intensity matching |
| Remove Jacobian | .70 | .30 | 0 | 1 | Area protection |
| Remove bending | .70 | .30 | 2.5 | 0 | Smoothness |
| Remove both penalties | .70 | .30 | 0 | 0 | Interaction of the two penalties |
| Planar MLP | .70 | .30 | 2.5 | 1 | Displacement projected into the initial plane |
| Flat start | 0 | 0 | 0 | 0 | Constant initial depth before learning |
| Flat + MJB | .70 | .30 | 2.5 | 1 | Same model trained without the FFT search |
| MSE at weight 1 | 0 | 1 | 2.5 | 1 | Alternative normalization from the earlier benchmark |
| Edge at weight 1 | 1 | 0 | 2.5 | 1 | Alternative normalization from the earlier benchmark |

All 12 conditions are evaluated on 3B, warp 0, warp 1 and the contrast case at seed 42. The full fit and four individual removals are repeated on 3B for two more seeds. The 58 rows comprise 48 main conditions and 10 seed checks. For exact one-term deletions, all surviving coefficients stay fixed. This intentionally changes the total strength of data fitting relative to regularization. The unit-weight rows show how results change if the lone data term is instead rescaled. Effects are conditional on the other terms. Adding the four deletion effects would double-count interactions.

For a comparison independent of the refinement loss, the 3B initialization experiment starts from either the existing flat z=100 plane or the historical FFT4 pose in the same expanded CT frame. For the simulations the flat last coordinate is 250. Real sections share the earlier rough affine alignment to TIFF depth 500, including in the flat arm. This estimates the added value of the specific FFT4 initialization on 3B. It does not test how to choose the best candidate for a new specimen.

### Data and scoring

The [benchmark protocol](benchmark.md) defines the source files, coordinate axes, crop offsets, channel handling, exact definitions of the secondary metrics and environment. The real training image is the 900 × 600 rough-aligned average. Coordinates map to the expanded CT in row, column, depth order. The 3B archive offset is applied before sampling. For the projected marks, remove the extra 50 reference columns per side and undo the CT offset, matching the established 900 × 500 evaluator. Curves are sampled at 64 equally spaced arc-length locations and scored by the symmetric mean nearest-sample distance. For qualitative overlays use channel 1 in the same spatial frame. The CT display uses one gray window across methods.

The scoring code checks matched settings and initial poses. It validates reused fields against the earlier benchmark table and writes dense fields, validity masks, sampled images, landmark files and mapped cells beneath `data/fft4_loss_ablation`. Each field has a JSON file with its source, actual loss coefficients, settings and pose. The main 3B full and no-bending fits correspond to MJB and MJ in the original archive. MB and M0 supply the no-Jacobian and no-penalty fits. The older unit-weight deletion arms remain separate controls. The fixed-coefficient data deletions are trained anew, as are missing simulation controls and all ten repeat fits.

The bending metric measures actual curvature on the exported coordinates. The area statistic is the fraction of forward-difference cells with signed area below 0.5 relative to the fitted normal. Negative projected area is counted separately. The compression fraction is sensitive to shrinking even if no negative cells occur. Grid panels autoscale to show the entire fitted surface and use color for height relative to its own fitted plane. In-bounds coverage uses all query pixels. The separate tissue-coverage column uses the reference mask. NMI and edge F1 are diagnostics and do not determine the ranking.

## Reproduce

Run from `2d3d/0415-test0`. The launcher uses the existing cos429 Python environment. Set `PYTHON_BIN` to override it. Use the [benchmark setup](benchmark.md) to generate prerequisites if necessary.

```bash
./fft4_ablation.sh all
```

This command regenerates missing experimental conditions using matching benchmark fields where available, scores them, and writes the figures. For the individual stages, use the following commands with the project environment activated.

```bash
python fft4_loss_ablation.py
python fft4_loss_ablation.py --cases 0040243-3B --seed 7 --arms full no_edge no_mse no_bend no_jac
python fft4_loss_ablation.py --cases 0040243-3B --seed 123 --arms full no_edge no_mse no_bend no_jac
python analyze_fft4_ablation.py
python plot_fft4_ablation.py
python -m nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=300 fft4_loss_ablation.ipynb
```

The default experiment uses predictable output paths. Repeating an arm replaces only its study outputs. Use `--refit` to train the main fields again instead of using matching historical files. The default seed and the two repeat seeds have separate output folders. Other command-line overrides are for exploration and change the corresponding study files. Run the full default study again before interpreting the archived narrative. To score saved fields only, run `./fft4_ablation.sh score`. To regenerate figures only, run `./fft4_ablation.sh plot`. The notebook loads those outputs and can call the same figure renderer.

## Findings for the figure run

For 3B at seed 42, the flat starting plane gave 252.91 px, the rigid FFT4 plane 35.69 px, and the refined FFT4 result 29.03 px. The FFT4 step accounts for 217.22 px of the 223.89 px reduction along this path. After giving both starting planes equal 200-step optimization budgets, FFT4 still led by 217.67 px. Allowing normal motion reduced the combined error by 5.46 px relative to the planar MLP. The point median alone favored the planar fit.

| Term kept | Point gain, px | Curve gain, px | Combined gain, px | Improved pairs |
|---|---:|---:|---:|---:|
| MSE | +4.70 | +19.13 | +11.92 | 9/14 |
| Bending | +7.55 | +8.75 | +8.15 | 11/14 |
| Edge MIND | +8.97 | +4.89 | +6.93 | 12/14 |
| Jacobian | −2.64 | −0.80 | −1.72 | 4/14 |

MSE had the largest average gain on this run, driven by improvements on curves 2 and 3. Edge MIND improved the most individual pairs. Keeping the Jacobian penalty reduced the fraction of cells with area below 0.5 from 6.15% to 0.82%. Neither fit had negative projected areas. Removing bending increased measured bending from 0.00077 to 0.00130. Together the two penalties improved the combined error by 7.56 px compared with removing both.

On the two same-contrast simulations, dropping Edge MIND improved the mean 3D error by 5.51 and 5.70 voxels. The Jacobian deletion yielded identical coordinates on both. With reversed contrast the full model drifted to 375.76 voxels. Removing MSE brought it to 26.87, still above the rigid 19.60. The earlier 24.32-voxel result uses Edge MIND at unit weight. The discrepancy illustrates why the coefficient convention matters.

## Stability over three seeds

Averaging the paired 3B gains across seeds 42, 7 and 123 puts MSE first at +7.82 px (positive on 3/3). Bending gave +3.30 px (2/3), Edge MIND +0.98 px (2/3) and the Jacobian penalty −0.76 px (0/3). The last term reduced strong compression by 3.77 percentage points on average. MSE's mean gain was 2.87 px for points and 12.78 px for curves. The stage comparison and simulation controls use the figure seed only. Evaluate multiple specimens before treating this ranking as a general property of the method.

Run `python test_fft4_ablation.py` after scoring to check the weights, original fields, stage accounting and ranking directly from the individual annotation errors.


[Edge MIND follow-up](edge_mind_contribution.md) adds two standard MSE controls. See section 7 of the same notebook. The original 58-row tables remain unchanged.
