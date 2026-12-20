# Global pose estimation before deformation

[Executed notebook](global_pose.ipynb) · [All candidates](data/global_pose/candidates.csv) · [Simulation scores](data/global_pose/simulation.csv) · [Seven-section scores](data/global_pose/real.csv) · [Consolidated evaluation](evaluation_report.md)

**Should FFT use the prefilter?** Keep the silhouette shortlist as one source of poses and retain an independent wide search. On the five clean queries the denser prefilter plus FFT recovers the plane within one reduced voxel on average for every query. On the two warped controls the shortlist misses the correct region. Independent wide FFT recovers much closer planes.

**What was tested.** Every output here is a rigid plane. No MLP, deformation or Edge MIND refinement enters these scores. In the original `fft4_best_stages` pipeline, wide FFT bypasses the prefilter and FFT4 denotes its fourth candidate. All new comparisons use the first result in search-score order. The original FFT4 and flat plane are labeled separately.

## 1. Does sampling more normals help the silhouette prefilter?

**Input.** Reproduce the five known queries from the earlier `estimate_initial_pose.ipynb`. Generate each section from the same reduced CT and keep the true plane for scoring. Q3 and Q5 fall between the original directions. Q1, Q2 and Q4 use original directions.

**Change.** Pre 9 crosses −18°, 0° and 18° on two axes. Pre 49 crosses seven angles from −27° to 27° at 9° intervals. Both retain ten silhouette matches, ranked by IoU. Seed 9 and Seed 49 refine the respective shortlists with MIND-only FFT. Seed 49 also adds joint local tilts at the two finer levels. Every FFT keeps four candidates.

**Output.** Mean 3D distance across the full grid, in reduced voxels. Lower is better. A reduced voxel spans six original voxels. The last row weights each query equally.

<!-- table:queries -->

| Query | Pre 9 | Pre 49 | Seed 9 | Seed 49 |
| :--- | ---: | ---: | ---: | ---: |
| Q1 | 1.18 | 1.18 | 0.55 | 0.55 |
| Q2 | 0.87 | 0.87 | 0.53 | 0.53 |
| Q3 | 13.14 | 2.65 | 5.05 | 0.75 |
| Q4 | 2.75 | 2.75 | 0.34 | 0.18 |
| Q5 | 9.22 | 4.90 | 3.27 | 1.00 |
| Mean | 5.43 | 2.47 | 1.95 | 0.60 |

<!-- end -->

**Finding.** More normals reduce prefilter error from **5.43 to 2.47**. The reduction comes from Q3 and Q5. After seeded FFT the corresponding errors are **1.95 and 0.60**. These five generated queries share one CT and do not establish performance on Xenium.

The geometry summary averages distances, angles and mask IoU across queries. Offset is measured along the true normal. Normal error treats opposite normals as the same plane direction. Full rotation also detects an incorrect in-plane orientation. Each p95 is computed on one grid before averaging.

<!-- table:geometry -->

| Search | Center | Offset | Normal ° | Rotation ° | Mean p95 | IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre 9 | 2.29 | 1.11 | 5.08 | 5.81 | 9.96 | 0.91 |
| Pre 49 | 1.32 | 1.05 | 1.62 | 2.33 | 4.61 | 0.94 |
| Seed 9 | 0.53 | 0.29 | 2.13 | 2.20 | 3.69 | 0.94 |
| Seed 49 | 0.38 | 0.29 | 0.42 | 0.48 | 1.03 | 0.97 |

<!-- end -->

### Inspect each stage on the same query

The upper row shows the first four of ten expanded prefilter candidates. The lower row shows the four FFT results ordered by score. The query is repeated at left. Cyan traces the observed outline and dashed orange traces the resampled CT mask. Ranks can change between stages. Overlay IoU uses the image grid.

![Q1 prefilter and seeded FFT](figure/global_pose/Q1.png)

![Q2 prefilter and seeded FFT](figure/global_pose/Q2.png)

![Q3 prefilter and seeded FFT](figure/global_pose/Q3.png)

![Q4 prefilter and seeded FFT](figure/global_pose/Q4.png)

![Q5 prefilter and seeded FFT](figure/global_pose/Q5.png)

## 2. What happens when the initial shortlist misses the plane?

**Input.** Test an off-grid rigid plane and two warped slices W0 and W1 at the original resolution. Report mean grid distance in original voxels to the underlying rigid plane. The two warped images share a base plane.

**Change.** Seed 49 axial changes only the prefilter bank relative to Seed 9. Seed 49 adds four diagonal tilts to the five original local directions. Seed + Dice keeps the expanded bank and adds 25% foreground Dice to 75% MIND. Wide 25 and Wide 169 search the full depth range independently with four sign choices. Both use MIND alone. Wide 169 adds initial frames and local diagonal tilts. The same in-plane angular windows and beam size apply.

<!-- table:sim -->

| Search | Rigid | W0 | W1 |
| :--- | ---: | ---: | ---: |
| Pre 9 | 70.15 | 464.68 | 176.50 |
| Pre 49 | 425.09 | 464.68 | 174.07 |
| Seed 9 | 13.12 | 271.15 | 110.76 |
| Seed 49 axial | 4.71 | 148.70 | 119.86 |
| Seed 49 | 3.39 | 148.70 | 118.15 |
| Seed + Dice | 3.47 | 129.42 | 145.18 |
| Wide 25 | 3.49 | 13.43 | 16.11 |
| Wide 169 | 2.96 | 14.47 | 18.47 |

<!-- end -->

**Finding.** The expanded wide search reduces rigid error from 3.49 to 2.96 voxels. The original wide search wins on both warped controls. With the expanded shortlist the best available prefilter candidates on W0 and W1 are still more than 150 voxels away. More local tilts cannot reliably recover such a large error.

### Candidate quality versus ranking

The first two error columns below compare the top-ranked prefilter hit to the closest of ten by evaluation error. That minimum is an optimistic diagnostic computed after the search. The last three columns trace which prefilter hit produced the winning Seed 49 pose, its starting error and its final error. The 3B row uses projected pixels and the three simulation rows use voxels.

<!-- table:parents -->

| Case | Pre 49 first | Lowest of 10 | FFT parent rank | Parent error | Seed 49 result |
| :--- | ---: | ---: | ---: | ---: | ---: |
| rigid | 425.09 | 24.49 | 4 | 24.49 | 3.39 |
| nll0 | 464.68 | 155.11 | 4 | 155.11 | 148.70 |
| nll1 | 174.07 | 170.45 | 1 | 174.07 | 118.15 |
| 0040243-3B | 254.11 | 52.26 | 8 | 83.47 | 37.91 |

<!-- end -->

![Full-resolution rigid query and rank-one planes](figure/global_pose/rigid.png)

![W0 rigid estimation on a deformed section](figure/global_pose/nll0.png)

![W1 rigid estimation on a deformed section](figure/global_pose/nll1.png)

## 3. Do the results transfer to real sections?

**Input and output.** Use the rough-aligned channel average for the search. Resample each selected plane across the full 900 × 600 evaluation grid. Cyan traces channel 1 edges and dashed orange traces CT foreground. Dark red indicates locations outside the crop. Channel 1 contributes to the training average. All plots are before deformation.

### 3B · projected anatomical agreement

P and C are whole-section mean errors for seven point pairs and seven curves. Combined averages the two means. Only 3B has these marks. They test projected alignment in the original annotation plane. They cannot validate true 3D depth.

<!-- table:marks -->

| Search | Points px | Curves px | Combined px | Dice | Tissue NMI |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Pre 9 | 79.65 | 71.94 | 75.80 | 0.851 | 1.0106 |
| Pre 49 | 256.38 | 251.85 | 254.11 | 0.876 | 1.0103 |
| Seed 9 | 41.40 | 37.49 | 39.44 | 0.766 | 1.0138 |
| Seed 49 axial | 35.45 | 30.91 | 33.18 | 0.760 | 1.0124 |
| Seed 49 | 39.88 | 35.94 | 37.91 | 0.767 | 1.0139 |
| Seed + Dice | 57.05 | 51.19 | 54.12 | 0.851 | 1.0091 |
| Wide 25 | 41.22 | 36.96 | 39.09 | 0.765 | 1.0137 |
| Wide 169 | 36.08 | 31.01 | 33.54 | 0.746 | 1.0133 |
| FFT4 | 37.72 | 33.67 | 35.69 | 0.783 | 1.0130 |
| Flat | 255.07 | 250.76 | 252.91 | 0.864 | 1.0079 |

<!-- end -->

**Finding.** The expanded prefilter raises Dice to 0.876 but selects a pose with **254.11 px** projected error. Seed 49 recovers from the eighth-ranked candidate and achieves **37.91 px**. The strongest tested 3B projected result is **33.18 px** with the 49-normal bank and axial local tilts. Expanded wide FFT reaches **33.54 px**. A single development section gives little evidence for ranking those two.

![3B full-section comparison, with mean point and curve errors](figure/global_pose/0040243-3B.png)

### 7B · where the lower region disappears

Lower recall measures how much Xenium foreground in the bottom third overlaps CT tissue. This region was chosen after seeing the earlier mismatch. In-bounds percentage measures how much Xenium tissue lies within the CT crop.

<!-- table:sevenB -->

| Search | Dice | Lower recall % | Edge F1 | Tissue NMI | In bounds % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Pre 9 | 0.834 | 72.55 | 0.345 | 1.0172 | 100.00 |
| Pre 49 | 0.848 | 75.44 | 0.366 | 1.0180 | 100.00 |
| Seed 9 | 0.685 | 0.00 | 0.246 | 1.0127 | 100.00 |
| Seed 49 axial | 0.731 | 6.41 | 0.282 | 1.0154 | 100.00 |
| Seed 49 | 0.731 | 6.41 | 0.282 | 1.0154 | 100.00 |
| Seed + Dice | 0.810 | 76.12 | 0.286 | 1.0187 | 100.00 |
| Wide 25 | 0.731 | 5.15 | 0.271 | 1.0155 | 100.00 |
| Wide 169 | 0.713 | 6.26 | 0.273 | 1.0225 | 100.00 |
| FFT4 | 0.681 | 0.00 | 0.273 | 1.0142 | 98.78 |
| Flat | 0.846 | 77.19 | 0.353 | 1.0161 | 100.00 |

<!-- end -->

**Finding.** The first expanded prefilter result covers **75.4%** of the lower region. MIND-only seeded FFT descends from that same plane and retains **6.4%**. Wide 169 covers **6.3%**. Including Dice changes the winner to a descendant of prefilter rank three and restores **76.1%**. The latter pose also changes orientation. This result locates a problem in the FFT scoring and search on 7B. It does not establish the correct anatomy.

![7B full-section comparison before any deformation](figure/global_pose/0040243-7B.png)

### All seven sections

The first table averages the seven sections equally. The second shows foreground Dice individually. All methods use the same valid pixels within each section for NMI. The flat baseline benefits from earlier silhouette matching to TIFF depth 500.

<!-- table:real -->

| Search | Dice | Edge F1 | NMI | Tissue NMI | In bounds % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Pre 9 | 0.846 | 0.342 | 1.0672 | 1.0142 | 100.00 |
| Pre 49 | 0.851 | 0.347 | 1.0685 | 1.0143 | 100.00 |
| Seed 9 | 0.742 | 0.284 | 1.0470 | 1.0165 | 100.00 |
| Seed 49 axial | 0.749 | 0.291 | 1.0455 | 1.0165 | 100.00 |
| Seed 49 | 0.753 | 0.283 | 1.0463 | 1.0166 | 99.84 |
| Seed + Dice | 0.846 | 0.333 | 1.0619 | 1.0141 | 100.00 |
| Wide 25 | 0.758 | 0.283 | 1.0457 | 1.0160 | 100.00 |
| Wide 169 | 0.746 | 0.278 | 1.0451 | 1.0165 | 100.00 |
| FFT4 | 0.748 | 0.294 | 1.0438 | 1.0163 | 99.83 |
| Flat | 0.854 | 0.340 | 1.0656 | 1.0137 | 100.00 |

<!-- end -->

<!-- table:slices -->

| Section | Pre 9 | Pre 49 | Seed 9 | Seed 49 axial | Seed 49 | Seed + Dice | Wide 25 | Wide 169 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1A | 0.88 | 0.88 | 0.78 | 0.78 | 0.80 | 0.86 | 0.78 | 0.78 |
| 2A | 0.84 | 0.84 | 0.70 | 0.70 | 0.71 | 0.86 | 0.79 | 0.75 |
| 3A | 0.81 | 0.81 | 0.76 | 0.76 | 0.76 | 0.80 | 0.76 | 0.75 |
| 3B | 0.85 | 0.88 | 0.77 | 0.76 | 0.77 | 0.85 | 0.76 | 0.75 |
| 5B | 0.87 | 0.87 | 0.79 | 0.81 | 0.79 | 0.88 | 0.76 | 0.76 |
| 6B | 0.84 | 0.84 | 0.71 | 0.72 | 0.72 | 0.85 | 0.73 | 0.73 |
| 7B | 0.83 | 0.85 | 0.68 | 0.73 | 0.73 | 0.81 | 0.73 | 0.71 |

<!-- end -->

**Finding.** Adding Dice to the expanded seeded search improves Dice and edge F1 on **7/7** sections, while tissue NMI improves on **2/7** and projected error on 3B grows from 37.91 to 54.12 px. The mixed objective directly rewards mask overlap. The expanded wide search also lowers mean Dice compared with Wide 25. These results support testing several pose sources and evaluating which structures they align before choosing a default.

![1A global search](figure/global_pose/0040243-1A.png)

![2A global search](figure/global_pose/0040243-2A.png)

![3A global search](figure/global_pose/0040243-3A.png)

![5B global search](figure/global_pose/0040243-5B.png)

![6B global search](figure/global_pose/0040243-6B.png)

### Inspect all ten prefilter hits and the final FFT candidates

For each section the first two rows are the full 49-normal shortlist. The third and fourth show expanded seeded and independent wide FFT, with Seed + Dice and the historical FFT4 at right. The tables give the original silhouette search IoU, Euler angles and absolute TIFF center depth. Angles are active xyz Euler angles and can wrap around ±180°.

<!-- table:ranks3B -->

| Rank | Search IoU | rx ° | ry ° | rz ° | TIFF z | Dice | Combined px |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.79 | -9.00 | -0.19 | -1.22 | 479.72 | 0.876 | 254.11 |
| 2 | 0.78 | -180.00 | 0.00 | -179.56 | 477.50 | 0.851 | 75.80 |
| 3 | 0.76 | -180.00 | 0.00 | 173.52 | 513.50 | 0.855 | 52.26 |
| 4 | 0.76 | 171.00 | -0.24 | 178.47 | 514.14 | 0.853 | 65.05 |
| 5 | 0.76 | -179.14 | 17.98 | -177.22 | 526.88 | 0.819 | 65.59 |
| 6 | 0.75 | 171.03 | 0.71 | -175.54 | 479.54 | 0.839 | 94.96 |
| 7 | 0.75 | -17.95 | -1.33 | -4.08 | 486.17 | 0.849 | 253.84 |
| 8 | 0.74 | 162.03 | 0.99 | -176.95 | 503.07 | 0.843 | 83.47 |
| 9 | 0.74 | -168.84 | 16.77 | -172.79 | 514.37 | 0.831 | 67.93 |
| 10 | 0.74 | 26.60 | -4.80 | 9.48 | 507.87 | 0.829 | 258.83 |

<!-- end -->

![3B ranked prefilter and FFT candidates](figure/global_pose/0040243-3B_ranks.png)

<!-- table:ranks7B -->

| Rank | Search IoU | rx ° | ry ° | rz ° | TIFF z | Dice |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.78 | 8.99 | -0.32 | 2.03 | 510.21 | 0.848 |
| 2 | 0.77 | 0.00 | 0.00 | 1.13 | 489.50 | 0.834 |
| 3 | 0.75 | -171.10 | 1.32 | 171.62 | 491.13 | 0.824 |
| 4 | 0.74 | 17.92 | -1.74 | 5.37 | 511.08 | 0.824 |
| 5 | 0.74 | -1.51 | -17.94 | 4.90 | 553.86 | 0.767 |
| 6 | 0.74 | -8.47 | -9.50 | -3.30 | 557.67 | 0.800 |
| 7 | 0.73 | 0.94 | -8.95 | -6.00 | 520.78 | 0.817 |
| 8 | 0.73 | -10.67 | -17.08 | 5.55 | 542.71 | 0.761 |
| 9 | 0.73 | 153.16 | 3.07 | -173.95 | 505.35 | 0.818 |
| 10 | 0.73 | 160.91 | 6.27 | 171.80 | 491.91 | 0.781 |

<!-- end -->

![7B ranked prefilter and FFT candidates](figure/global_pose/0040243-7B_ranks.png)

## Reproduction

From `0415-test0` in the cos429 environment run the following commands. The final command independently regenerates all figures, Markdown tables and executed notebook from the scored files. Use `--dpi 130` to specify resolution or `--reuse-figures` to use the existing PNGs.

```bash
python search_planes.py
MPLBACKEND=Agg python evaluate_planes.py
MPLBACKEND=Agg python global_pose.py
```

[Search settings and inputs](search_planes.md) · [Scoring and coordinate frames](evaluate_planes.md) · [Earlier FFT experiments](fft_initial_pose.ipynb) · [7B deformation comparison](diagnose_7b.md)
