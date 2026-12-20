# Ten matched training seeds on section 0040243-3B

The contribution analysis uses seeds 42, 7, 123, 0, 1, 2, 3, 4, 5 and 6. The first three are archived. Seven were added before inspecting their results. We use all ten for the same six configurations. The experimental unit is a training seed on one fixed section.

Run from 0415-test0 with the cos429 Python environment.

```bash
MPLBACKEND=Agg python repeat_3b.py --workers 4
MPLBACKEND=Agg python evaluation_report.py
```

Use `python repeat_3b.py --score-only` to validate and score existing fields. The launcher checks for the coordinate array and metadata before starting a fit. It preserves the archived CSVs. The number of concurrent processes can be reduced with `--workers`. Each uses three CPU threads.

## Design

The original [training script](fft4_loss_ablation.py) uses the prepared Xenium average and microCT crop, fourth FFT pose, 3 × 64 ReLU network, 200 AMSGrad Adam steps at 0.001 and an eight-pixel descriptor stride. Within each seed the full fit and all controls start with matched weights. The full objective uses 0.70 warped Edge MIND, 0.30 standardized MSE, 2.50 Jacobian barrier and 1.00 bending energy. For each deletion, only the coefficient being tested becomes zero. A sixth configuration replaces the mixture with unit-weight MSE and retains both penalties. The separate overlay comparison with unregularized single losses remains a seed-42 illustration.

## Analysis

Check configuration, pose, loss coefficients and the shape and finiteness of each saved field. Recompute projected distances for seven point pairs and seven curve pairs with the benchmark scorer after fitting. Check the three archived seeds against the original score tables. Average the point mean and curve mean within each fit. For each seed subtract the full model error from the error after deleting a term. Positive values indicate a lower error with the term included. Report the arithmetic mean of these paired differences, their sample standard deviation and median in pixels. The plotted bars show the means. The effects are conditional on the other terms and do not add up to the total gain.

[All 60 scores](data/paper_ablation/matched_3b.csv) · [Paired effects](data/evaluation_report/effects.csv) · [MSE control](data/evaluation_report/intensity.csv) · [Contribution figure](figure/paper_ablation/term_gains.pdf)
