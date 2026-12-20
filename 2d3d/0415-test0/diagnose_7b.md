# Where does the lower section of 0040243-7B go?

The [original 7B overlay](figure/multisection/0040243-7B_grid.png) compares losses from one starting plane. To test whether the mismatch already exists at initialization, compare the planes before any MLP updates, then hold refinement constant across starts. This is a post hoc investigation of one unusual section. It leaves the main benchmark and cohort summaries unchanged.

## Reproduce

From `0415-test0` with the same Python environment as [multisection](multisection.md), run the following command to fit the missing fields, score all variants and generate [the comparison](figure/diagnose_7b.png).

```bash
MPLBACKEND=Agg python diagnose_7b.py
```

The script uses the archived poses in `data/benchmark/0040243-7B/avg_poses.npz`, the full-resolution FFT4 maps from `data/fft4_loss_ablation/0040243-7B`, and the tissue mask and expression groups from `data/multisection/focus/0040243-7B`. The source images and cell coordinates come from the same loaders as the benchmark. It checks the default FFT4 settings and reuses the three original fields. It caches the new fits in `data/diagnose_7b/0040243-7B/`. Use `--refit` to rebuild the diagnostic cache, still copying the original FFT4 maps for default settings. The training options are `--seed 42 --steps 200 --lr 0.001 --edge 0.70 --jac 2.5 --bend 1 --stride 8 --threads 3`. Figure resolution defaults to `--dpi 160`. Nondefault runs replace diagnostic outputs, so restore the default run before publishing the report.

## Controls and interpretation

1. **Rigid poses.** Use all four saved FFT poses and a flat plane at local depth 100. The rough affine already matches tissue masks at TIFF 500, which favors the flat start on Dice. Convert FFT centers from the search crop to the full evaluation crop by adding (100, 100, 0) in row, column and depth. Check that the flat construction matches the original fixed grid exactly.
2. **Pose components.** Reset one FFT4 parameter group at a time to its flat counterpart. Test row, column, depth and the entire rotation. Keep the other parameters unchanged. [Rigid measurements](data/diagnose_7b/rigid.csv) include angles in radians, local center coordinates, Dice and lower-third measurements. These probes examine sensitivity, with no optimization or reranking.
3. **Matched fits.** Cross the reported rank 4, the search winner at rank 1 and the original rough flat pose with three conditions. First use the rigid grid. Then fit the full blend or fit 0.30 MSE after deleting Edge MIND. Both fits begin at the same grid with identical 3D network initialization, regularization and training schedule. Each uses a fresh seed-42 network. The warped descriptor calibration follows the starting plane as in the original optimizer. The rank 2 and 3 poses are evaluated only as rigid grids. Image or landmark results never select a start or checkpoint.
4. **Outputs.** [Scores](data/diagnose_7b/scores.csv) include global mask Dice, edge F1, NMI, area variation and gene coherence. NMI and gene coherence use the intersection of valid pixels or cells across these nine maps, so values can differ from earlier comparisons. Every condition has a dense coordinate map, sampled CT, valid mask and mapped cells. No manual point or curve pairs are available on 7B.
5. **Lower recall.** The visible mismatch motivated this exploratory region. Among channel 1 foreground pixels in rows 600–899 of the 900 × 600 crop, compute the fraction hitting valid CT foreground. Outside-crop pixels count as misses. Report the fraction inside the crop separately. A high recall can also result from excess CT foreground, so read it alongside whole-image Dice and the overlay. Neither measure establishes anatomical depth.
