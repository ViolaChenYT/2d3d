# Image losses and deformation penalties on 0040243-3B

[Whole-section alignment](figure/paper_ablation/alignments.pdf) · [Error and compression](figure/paper_ablation/errors.pdf) · [Ten-seed sensitivity](figure/paper_ablation/term_gains.pdf) · [Scores](data/paper_ablation/comparison.csv)

## Reproduce

From 0415-test0 in cos429, regenerate the figures from saved scores and resampled images with

```bash
MPLBACKEND=Agg python paper_ablation.py
MPLBACKEND=Agg python evaluation_report.py
```

To train missing unregularized controls and score them, run `MPLBACKEND=Agg python paper_ablation.py --train`. Use `--refit` to repeat both fits, `--score` to rescore the two saved maps, `--threads 3` for CPU threads and `--dpi 360` for raster resolution. The experiment fixes the optimizer and model to the archived run. It reads DEFAULTS from fft4_loss_ablation.py. Existing rigid, unit-weight regularized, unregularized mixed and full results come from data/fft4_loss_ablation. The two new controls live under data/paper_ablation to preserve the older edge_only benchmark, which included penalties.

## Design and interpretation

All fits use the same 900 × 600 Xenium average, microCT crop and historical fourth FFT candidate. The rigid control keeps that plane fixed. The 3D displacement MLP uses three 64-unit hidden layers, seed 42, 200 AMSGrad Adam steps and learning rate 0.001. MSE and Edge MIND receive weight one when used separately. The mixture uses 0.30 z-scored mean squared error and 0.70 warped Edge MIND. The lower row adds 2.50 times the mean squared shortfall of signed area below 0.5 and 1.00 times the mean squared Hessian norm of displacement. The left column shows the input above the rigid plane.

The scorer projects seven annotated point pairs and seven curve pairs onto the reference CT plane after training. It averages the point and curve means. Compressed grid cells have signed area below 0.5. Negative area counts as folding. The chart uses both zero-based axes. Accuracy and regularity can favor different fits. The full model has the lowest projected error among the seven displayed conditions on this seed.

The separate seed plot shows error without a term minus error with it, holding the remaining coefficients fixed. Horizontal bars show signed mean gains in pixels across ten matched seeds on section 3B. See the [repeat protocol](repeat_3b.md) for training, validation and per-seed scores. The chart measures sensitivity to initialization of network weights on this section. The unregularized single-term fits were run only for seed 42.
