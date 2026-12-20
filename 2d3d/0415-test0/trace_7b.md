# Why the lower third of 0040243-7B disappears

[Four-way overlay](figure/consistency/diagnosis_7B.pdf) · [All candidates and controls](data/trace_7b/trace.csv)

Run `MPLBACKEND=Agg python trace_7b.py` from `0415-test0` after `MPLBACKEND=Agg python consistency.py`. Regenerate the notebook with `MPLBACKEND=Agg python evaluation_report.py`. The diagnostic uses the frozen shortlist, both saved beams and search settings. The two additional searches use identical images, spacing, search neighborhoods and beam size. The default control uses `--weight 0.25` from FFTConfig. Use `--threads 3 --dpi 300` for the original compute and export settings. Maps in this analysis are rigid throughout. The main cohort retains its original selected rigid planes and trained maps.

The prefilter ranks silhouette IoU. FFT ranks masked MIND similarity with zero Dice weight. Its 85% overlap gate checks whether query foreground is inside the CT volume. Samples can be inside the crop and still hit background. The lower third of the Xenium mask is entirely in bounds on every saved candidate. Lower recall measures the percentage of channel 1 tissue pixels in rows 600–899 hitting automatically segmented CT tissue on the full 900 × 600 grid. It is a diagnostic only.

| Candidate | Source rank | Search score | Whole Dice | Lower recall |
|---|---:|---:|---:|---:|
| Top prefilter | 1 | 0.775862 | 0.848 | 84.5% |
| Fourth prefilter | 4 | 0.751871 | 0.832 | 81.0% |
| Layer 1, first | 1 | 0.843825 | 0.822 | 90.6% |
| Layer 1, second | 4 | 0.843242 | 0.753 | 46.1% |
| Layer 2, first | 4 | 0.832877 | 0.735 | 42.8% |
| Layer 2, third | 1 | 0.832649 | 0.772 | 56.3% |

Compare scores only within a layer. The layer 2 third-ranked plane descends from layer 1 rank 4, another proposal from the top seed. Restricting the entire search to seed 1 reproduces this third-ranked plane. The loss already occurs on the winning branch at layer 1. Layer 2 promotes that branch by a MIND margin of 0.000229 over the best surviving seed 1 proposal.

Relative to the first prefilter plane the selected center changes by (+37.85, +5.65, −30.07) CT voxels in row, column and depth. Tilt goes from 0° to 11.42°. Substituting just the final rotation gives 86.3% lower recall. Substituting just the final center gives 45.4%. Changing just the row gives 61.9% and just the depth gives 60.8%. These controls isolate the center shift as the main cause of the lower-third loss for this pair. The effects need not add.

Using 75% MIND and 25% Dice for both layers, with all five seeds, selects a descendant of rank 1 with 91.4% lower recall and 0.846 Dice. This post hoc experiment directly rewards the outline. It cannot verify 3D pose or justify a cohort-wide method change on its own.
