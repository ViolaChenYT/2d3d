# Does adding Dice to the global search help across sections?

[Executed report, Section 3.5](evaluation_report.ipynb) · [Paired changes (PDF)](figure/mixed_fft/paired_changes.pdf) · [Summary](data/mixed_fft/summary.csv) · [Individual scores](data/mixed_fft/scores.csv) · [Changes by section](data/mixed_fft/changes.csv)

## Reproduce the comparison

From `0415-test0` in the cos429 environment, use `MPLBACKEND=Agg python mixed_fft.py` followed by `MPLBACKEND=Agg python evaluation_report.py`. To render the paired chart and summary from saved scores, run `MPLBACKEND=Agg python mixed_fft.py --stage plot`. The first command expects the [full-resolution consistency run](consistency.md) and [7B control](trace_7b.md). Recreate those inputs with `MPLBACKEND=Agg python consistency.py` and `MPLBACKEND=Agg python trace_7b.py` if needed.

Run phases individually with `--stage search`, `--stage fit`, `--stage score` and `--stage plot`. Scoring also renders the figure. Matching searches and fits are reused unless `--recompute` is set. Defaults are `--weight 0.25 --workers 4 --threads 3 --bins 64 --draws 10000 --bootstrap_seed 42 --dpi 300`. The weight is the Dice coefficient, with the remainder assigned to MIND. Alternative weights reuse the experiment directory. Regenerate all stages and update the report interpretation if changing that coefficient. Baseline training and search settings come from the original run and must match for the comparison.

## Matched experiment

- Use all 30 prepared Xenium sections across series 0040240 and 0040243. Treat each section as one observation. The 7B case that motivated this test is 0040243-7B. The summary includes a separate estimate excluding that case.
- Reuse the exact five silhouette candidates for each section. They came from the 277-normal hemisphere search at spacing 12. Verify equality of the saved pose arrays. Keep the spatial grid, two FFT layers, four-candidate beam, rotation and translation neighborhoods and 85% in-volume gate fixed. Both arms use the winning final candidate. The only search change is replacing MIND similarity with 0.75 MIND + 0.25 mask Dice at both FFT layers. This includes the selection of candidates passed to layer 2.
- Use the archived 900 × 600 rigid and refined maps for MIND alone. Reconstruct the rigid plane and verify the original CT reslices. For the mixed search, save both FFT beams, the selected rigid plane and a new full-resolution refinement. Confirm that 0040243-7B reproduces the diagnostic pose.
- Train from the selected plane with the existing coordinate network, seed 42, 200 Adam updates with AMSGrad and learning rate 0.001. The refinement loss stays at 0.30 standardized MSE + 0.70 warped Edge MIND + 2.50 Jacobian penalty + 1.00 bending. Check the training configuration against each corresponding archived fit. Retain the last update. Manual landmarks and curves play no role.

## Read the results

Resample CT by trilinear interpolation. Use the same channel 1 tissue mask and CT segmentation as the consistency study. Dice compares full-frame binary masks, counting invalid CT pixels as background. The optimization uses a related coarse silhouette score, so foreground Dice is not independent evidence of correct depth.

Within each section intersect the four valid footprints (two objectives × two outputs). Score both forms of normalized mutual information on identical pixels for all four maps. The whole-image version includes background. Tissue NMI further restricts the comparison to Xenium foreground. Both use the sum of marginal entropies divided by joint entropy with 64 bins per image. Channel 1 contributes to the training average. NMI is excluded from both objectives. The support differs from the three-map comparison in Section 3.1, so its NMI values can differ slightly. The scores CSV includes common support and in-bounds coverage to audit exclusions.

The plot reports mixed minus MIND for each section. The table averages paired changes with equal section weights. Each 95% interval uses the 2.5th and 97.5th percentiles of 10,000 bootstrap section means, resampling matched pairs together. These descriptive intervals capture variation among the sampled sections. They do not account for repeat training seeds or dependence within acquisition series. The CSV also reports the median change, strict improvements, ties, declines, and separate results by series. No method is selected per section, and no change is made to the main consistency cohort.
