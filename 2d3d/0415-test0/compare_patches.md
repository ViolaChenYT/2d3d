# Compare Xenium and microCT patches

The [notebook](compare_patches.ipynb) now detects bends and junctions. See [edge_landmarks.md](edge_landmarks.md) for the matching method and outputs. The original patch experiment remains available through the command line.

## Tune the edges in the notebook

Run setup once. Section 1A controls only microCT pose, Canny quantiles, smoothing and component size. Section 1B independently shows Xenium log density, Gaussian blur, contrast-enhanced Sato input, Sato response and directional maxima. Its second cell applies hysteresis and shows the final matching mask. Rerun just that cell to change low_pct, high_pct or min_length. The two rightmost panels are previews only.

Percentiles refer to the original Sato response in tissue. Lower low_pct to extend faint segments connected to strong seeds. Raise high_pct to reject weak seeds. The matching masks are the complete step 6 hysteresis output and microCT Canny + outline. No extra border exclusion or Xenium component filtering is applied.

Run sections 2 onward after tuning to refresh landmarks and tentative pairs. The same-scale diagnostic shows which maxima survive each step.

## Optional four-method command-line comparison

The standalone launcher retains its original defaults, including single-threshold ridges and the three MIND comparisons. It is independent of notebook tuning.

Run the default batch from this directory with `./compare_patches.sh`. Override PYTHON_BIN for another interpreter with the project dependencies. For a separate experiment use a fresh output directory.

```sh
./compare_patches.sh --poses 1 2 4 --sizes 64 128 256 --count 4 \
  --radius 90 --alpha 0.5 --output figure/trial_patches
```

The default sample is xenium_0040243_3B. The script reads the prepared 2D reference, 3D volume and saved pose shortlist from `data/<sample>_{ref.npy,volume.npy,ref_initial_pose.npz}`. It writes edge diagnostics, a selection plot, one review figure per pose and query, and matches.csv in `figure/<sample>_patches/`. Reruns replace matching filenames. The CSV lists the current run. Query IDs depend on settings.

## Reading the experiment

- The script and notebook use `xenium_edges`, `ct_edges` and the default `Params` from `semantic_align.py`. Internal edges exclude an 8 px silhouette band. MIND uses the full smoothed images with the existing 8 and 16 px offsets. Background can still influence MIND near boundaries.
- Every 8 px, score windows with at least 65% tissue and over 0.5% internal edges. Average five features scaled by their 95th percentiles. Local orientation variation approximates bending. Keep centers at least 0.75 patch widths apart per scale.
- Search integer translations within ±radius along each axis. Require a CT center inside tissue, at least half the patch in tissue and internal edge support. Shape averages both directions of Chamfer distance capped at 20 px. Full-image distance transforms allow nearby edges outside the window to contribute.
- MIND averages squared descriptor distances. Weighted uses weights 0.05 + exp(−d²/50) for distance d from a Xenium edge. Combined assigns alpha to shape and the remainder to MIND after subtracting the second percentile and dividing by the 2–98 percentile span for each map. Tails remain unclipped, so negative combined costs are possible.
- Lower costs rank higher within a query, method and pose. Peaks must be separated by at least 20 px or a quarter patch width, whichever is larger. All coordinates are zero-based row and column. A rank alone provides no rejection threshold. No deformation or registration is fitted.
- The launcher checks a synthetic translation before running.
