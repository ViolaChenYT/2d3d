# Plot the fixed-start experiment

Run `python plot_fft4_ablation.py` in this directory with the project environment after scoring. The equivalent launcher command is `./fft4_ablation.sh plot`. The notebook calls the same renderer when its rebuild switch is enabled.

The script reads `scores.csv`, `effects.csv`, resampled images, edges and coordinate fields from `data/fft4_loss_ablation`. It writes five PNGs under `figure/fft4_loss_ablation`. The stage comparison and grid panels show channel 1 edges on resampled CT, with mean whole-section projected errors. The seed plot shows per-seed paired changes. The annotation heatmap shows individual point and curve changes. The simulation heatmap separates mean and p95 changes for each geometry and contrast. Use `--dpi` and `--stride` to change resolution or grid line spacing.
