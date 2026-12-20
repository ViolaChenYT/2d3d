# Replace the coarse FFT pass with the silhouette prefilter

[Executed notebook](fft_layers.ipynb) · [Stage scores](data/fft_layers/results.csv) · [Every candidate](data/fft_layers/candidates.csv) · [Winning paths](data/fft_layers/ancestry.csv) · [Earlier three-pass benchmark](global_pose.md)

**On 3B, the two FFT levels improved projected alignment. On 7B, the scoring weights determined whether the lower region stayed aligned.** On the two warped simulations, the independent wide search still recovered much closer planes. The original registration pipeline remains unchanged.

## 1. What changed at each stage?

The first operation is the **prefilter**. It takes the place of FFT level 0. The next two operations are **FFT 1** and **FFT 2**, using the existing finer grids. There is no additional coarse FFT pass, wide search or MLP refinement in these runs.

| Stage | Input and search | Output |
|---|---|---|
| Prefilter | Retrieve the archived silhouette search over 49 normals, from −27° to 27° every 9° on two axes, scanning depths and fitting in-plane transformations. | Ten poses ranked by silhouette IoU. |
| FFT 1 | Start from all ten poses. Search depth ±3 cells and in-plane shifts ±4 cells. Test nine combinations of −4°, 0° and 4° local tilts, each with five in-plane angles within ±4°. | Four distinct poses ranked across all seeds. |
| FFT 2 | Start from the four retained poses. Keep the same radii in grid cells. Halve the angular ranges to ±2°. | Four final poses. Return rank one. |

The stride sequence is 12 → 6 → 3 voxels for 3B and the full-scale simulations, 20 → 10 → 5 for the other six real sections, and 2 → 1 → 1 reduced voxels for the five small queries. On the small grid, FFT 2 narrows angles at the minimum stride. Every search requires at least 85% of query tissue inside the search volume. Each schedule starts from exactly the same ten candidates.

| Schedule | FFT 1 score | FFT 2 score |
|---|---|---|
| MIND | MIND only | MIND only |
| Fixed | 75% MIND + 25% Dice | 75% MIND + 25% Dice |
| Progressive | 50% MIND + 50% Dice | 75% MIND + 25% Dice |

MIND here measures similarity of descriptors on rigid planes. The Edge MIND deformation loss is outside this experiment. The two mixed schedules have identical final scoring, so differences arise from which poses survive FFT 1.

## 2. Seven real sections

Use the 0040243 channel average in the 900 × 500 search window. Evaluate the selected planes over the 900 × 600 grid. Score each stage's first-ranked pose. These winners can come from different parents. The first four measurement columns average all seven cases equally. Only 3B has projected points and curves. The last column is the fraction of the 7B lower-third Xenium foreground that overlaps CT tissue.

<!-- table:layers -->

| Stage | Dice | Edge F1 | Tissue NMI | NMI | 3B px | 7B lower % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefilter | 0.851 | 0.347 | 1.0145 | 1.0682 | 254.11 | 75.44 |
| MIND · 1 | 0.771 | 0.280 | 1.0162 | 1.0474 | 38.31 | 43.98 |
| MIND · 2 | 0.772 | 0.297 | 1.0170 | 1.0471 | 33.48 | 45.64 |
| Fixed · 1 | 0.851 | 0.345 | 1.0136 | 1.0626 | 51.33 | 79.86 |
| Fixed · 2 | 0.849 | 0.330 | 1.0137 | 1.0616 | 56.48 | 78.02 |
| Progressive · 1 | 0.861 | 0.356 | 1.0125 | 1.0665 | 51.84 | 76.54 |
| Progressive · 2 | 0.849 | 0.332 | 1.0147 | 1.0625 | 54.47 | 86.57 |
| Prior seeded MIND | 0.753 | 0.283 | 1.0167 | 1.0462 | 37.91 | 6.41 |
| Prior seeded mix | 0.846 | 0.333 | 1.0143 | 1.0615 | 54.12 | 76.12 |
| Prior wide MIND | 0.758 | 0.283 | 1.0161 | 1.0453 | 39.09 | 5.15 |

<!-- end -->

The last three rows are archived controls. Prior seeded MIND and prior seeded mix use the same prefilter followed by **three** FFT passes, including level 0. The mix uses 25% Dice throughout. Prior wide MIND independently searches 25 initial frames and reports rank one. This differs from the rank-four pose used in the original MLP benchmark.

**Effect of removing level 0.** MIND-only 3B error drops from 37.91 to **33.48 px** and mean Dice rises from 0.753 to 0.772. Four of seven sections improve on Dice. With fixed weights, 3B error increases from 54.12 to 56.48 px. These are comparisons within a schedule.

**Effect of the score.** Fixed weights improve final Dice against MIND alone on all seven sections. Tissue NMI improves on only one. Progressive FFT 1 has the highest mean Dice (0.861). The second pass lowers it to 0.849. Neither mask overlap nor image dependence validates anatomical depth.

### 3B · the winner changes during search

P and C are mean projected errors across the seven points and seven curves. Combined error averages these two means in pixels. The prefilter rank identifies the source pose. The FFT 1 parent column identifies which member of the first FFT shortlist led to the final winner.

<!-- table:marks -->

| Stage | Prefilter rank | FFT 1 parent | TIFF z | Dice | Points px | Curves px | Combined px |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefilter | 1 | – | 479.72 | 0.876 | 256.38 | 251.85 | 254.11 |
| MIND · 1 | 3 | – | 531.87 | 0.789 | 40.25 | 36.37 | 38.31 |
| MIND · 2 | 3 | 3 | 542.03 | 0.771 | 35.92 | 31.05 | 33.48 |
| Fixed · 1 | 3 | – | 496.01 | 0.858 | 53.45 | 49.22 | 51.33 |
| Fixed · 2 | 3 | 1 | 492.21 | 0.861 | 59.44 | 53.53 | 56.48 |
| Progressive · 1 | 3 | – | 495.59 | 0.862 | 54.50 | 49.19 | 51.84 |
| Progressive · 2 | 3 | 1 | 492.61 | 0.859 | 57.35 | 51.59 | 54.47 |

<!-- end -->

The top silhouette match has 254.11 px error. **All three final winners descend from prefilter rank three**, whose initial error was 52.26 px. The MIND winner went through FFT 1 rank three (36.97 px) and reached 33.48 px. The improvement from 254.11 px includes changing the selected candidate. The smaller change from 52.26 px measures refinement along the winning path.

![3B ranked stage winners with point and curve error](figure/fft_layers/0040243-3B.png)

### 7B · overlap and orientation

The lower region was chosen after inspecting the earlier failure. The fixed blend has the best final whole-section Dice (0.857). The progressive schedule has the highest final lower recall (86.6%). The two winners descend from different prefilter orientations. No independent 7B landmarks determine which is anatomically correct.

<!-- table:lower -->

| Stage | Prefilter rank | FFT 1 parent | TIFF z | Dice | Lower % | Edge F1 | Tissue NMI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefilter | 1 | – | 510.21 | 0.848 | 75.44 | 0.366 | 1.0189 |
| MIND · 1 | 7 | – | 504.37 | 0.786 | 43.98 | 0.289 | 1.0181 |
| MIND · 2 | 7 | 3 | 514.29 | 0.777 | 45.64 | 0.311 | 1.0160 |
| Fixed · 1 | 3 | – | 500.86 | 0.859 | 79.86 | 0.347 | 1.0153 |
| Fixed · 2 | 3 | 1 | 505.29 | 0.857 | 78.02 | 0.348 | 1.0149 |
| Progressive · 1 | 3 | – | 500.63 | 0.857 | 76.54 | 0.353 | 1.0148 |
| Progressive · 2 | 2 | 3 | 519.50 | 0.841 | 86.57 | 0.343 | 1.0211 |

<!-- end -->

![7B progression from prefilter to each FFT level](figure/fft_layers/0040243-7B.png)

### All sections · foreground Dice

Each row uses the same image for every method. All panels show the entire evaluation crop. Cyan marks channel 1 edges and dashed orange marks CT foreground. The rough affine already uses tissue masks at TIFF depth 500, which favors silhouette agreement.

<!-- table:sections -->

| Section | Prefilter | MIND · 1 | MIND · 2 | Fixed · 1 | Fixed · 2 | Progressive · 1 | Progressive · 2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0040243-1A | 0.88 | 0.80 | 0.80 | 0.87 | 0.86 | 0.88 | 0.86 |
| 0040243-2A | 0.84 | 0.79 | 0.78 | 0.86 | 0.85 | 0.86 | 0.85 |
| 0040243-3A | 0.81 | 0.71 | 0.75 | 0.82 | 0.82 | 0.83 | 0.82 |
| 0040243-3B | 0.88 | 0.79 | 0.77 | 0.86 | 0.86 | 0.86 | 0.86 |
| 0040243-5B | 0.87 | 0.74 | 0.76 | 0.84 | 0.84 | 0.87 | 0.85 |
| 0040243-6B | 0.84 | 0.78 | 0.77 | 0.84 | 0.85 | 0.86 | 0.86 |
| 0040243-7B | 0.85 | 0.79 | 0.78 | 0.86 | 0.86 | 0.86 | 0.84 |

<!-- end -->

![1A stage results](figure/fft_layers/0040243-1A.png)

![2A stage results](figure/fft_layers/0040243-2A.png)

![3A stage results](figure/fft_layers/0040243-3A.png)

![5B stage results](figure/fft_layers/0040243-5B.png)

![6B stage results](figure/fft_layers/0040243-6B.png)

## 3. Known geometry

**Five clean queries.** Reuse the five original simulated planes. Report mean Euclidean grid distance in reduced voxels, each spanning six source voxels. MIND alone goes from 2.47 to 0.81 to 0.605 reduced voxels. The earlier three-pass seeded result was 0.602. The additional coarse FFT pass had little effect on the mean for this small test. The figures show mean distance and full rotation error.

<!-- table:clean -->

| Query | Prefilter | MIND · 1 | MIND · 2 | Fixed · 1 | Fixed · 2 | Progressive · 1 | Progressive · 2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q1 | 1.18 | 1.18 | 0.55 | 1.18 | 0.55 | 1.18 | 0.55 |
| Q2 | 0.87 | 0.87 | 0.87 | 0.87 | 0.96 | 0.84 | 0.96 |
| Q3 | 2.65 | 0.76 | 0.76 | 0.76 | 0.76 | 0.76 | 0.76 |
| Q4 | 2.75 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| Q5 | 4.90 | 0.99 | 0.59 | 0.99 | 0.59 | 0.99 | 0.59 |
| Mean | 2.47 | 0.81 | 0.60 | 0.81 | 0.62 | 0.80 | 0.62 |

<!-- end -->

![Five clean simulated planes at all three stages](figure/fft_layers/queries.png)

**Full scale.** These are mean distances to the undeformed base plane in source voxels. W0 and W1 share a generating plane but differ in deformation. MIND alone reaches 3.51 voxels on the rigid control. Its W0 and W1 errors remain above 140 voxels. The prior wide search reaches 13.43 and 16.11 voxels. The ten prefilter poses are all far from the correct region in both warped cases.

<!-- table:warped -->

| Stage | Rigid | W0 | W1 |
| :--- | ---: | ---: | ---: |
| Prefilter | 425.09 | 464.68 | 174.07 |
| MIND · 1 | 5.26 | 152.26 | 160.51 |
| MIND · 2 | 3.51 | 156.83 | 149.19 |
| Fixed · 1 | 5.26 | 168.01 | 165.51 |
| Fixed · 2 | 3.51 | 163.67 | 141.71 |
| Progressive · 1 | 5.26 | 167.15 | 147.43 |
| Progressive · 2 | 3.51 | 158.50 | 137.53 |
| Prior seeded MIND | 3.39 | 148.70 | 118.15 |
| Prior seeded mix | 3.47 | 129.42 | 145.18 |
| Prior wide MIND | 3.49 | 13.43 | 16.11 |

<!-- end -->

![Rigid and warped queries at all three stages](figure/fft_layers/simulations.png)

**Conclusion.** Keep the two-level search as a candidate source. On this evidence a pipeline that relies entirely on the silhouette shortlist risks missing the correct plane. A combined search would need a separately validated rule for choosing between its candidates.

## Reproduction

From `0415-test0` with the cos429 environment and the existing [global search archives](search_planes.md), run the commands below. The first command reads saved prefilter candidates, without using annotations or ground truth in ranking. It writes separate per-case beams and settings under `data/fft_layers/`. The next two commands [score the results](score_fft_layers.md) and [build the illustrated report](report_fft_layers.md).

```bash
python fft_layers.py
MPLBACKEND=Agg python score_fft_layers.py
MPLBACKEND=Agg python report_fft_layers.py
```

Run `python search_planes.py` first if rebuilding the original archives. Use `--cases 0040243-7B` for one search, `--recompute` to replace matching cached runs, and `--axial-only` for single-axis offsets. Default search options are `--threads 3 --beam 4 --depth 3 --shift 4 --angle 8 --min_overlap 0.85 --fixed 0.25 --first 0.50 --second 0.25`. The base angle is divided by two and four at levels 1 and 2. Shift is capped at four cells in the finer levels. The published notebook checks the default configuration. Restore defaults after custom runs.
