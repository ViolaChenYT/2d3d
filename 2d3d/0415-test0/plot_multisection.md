# Visual checks for the multi-section evaluation

After [scoring](multisection.md), regenerate all nine figures in the cos429 environment from this directory.

```bash
MPLBACKEND=Agg python plot_multisection.py
```

Use `--suite focus` or `--suite screen` to render one experiment, `--stride 40` for grid spacing in pixels and `--dpi 140` for output resolution. The [notebook](multisection.ipynb) calls the same renderer. Figures are in `figure/multisection/`.

- `focus_pairs.png` contains six new sections and the development case in a shaded row. Both symbols subtract a different MSE control from the full blend. Only the circles hold the MSE coefficient fixed.
- `screen_pairs.png` contains both sample series, including the seven cases above. Circles compare the FFT4 blend with its matched deletion. Diamonds compare two starting planes with the same blended objective. Each column has its own horizontal scale and a zero line. Arrows give the preferred direction. All signs are raw blend minus comparator.
- `0040243-<section>_grid.png` contains all four arms on the complete 900 × 600 grid. The same grayscale CT window of 38 to 170 is used throughout. Cyan shows the channel 1 edges from the shared detector. Dark red indicates out-of-crop samples. 3B labels give mean point and curve errors in projected pixels across the full annotation set. Other labels give common-support NMI and edge F1. Foreground panels show false negatives and false positives relative to the automatically derived Xenium mask. Grids use the original benchmark's plane projection and a common height range of ±30 voxels. Each grid is centered on its own fitted plane, so it does not communicate absolute depth.
