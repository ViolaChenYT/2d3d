# Global pose estimation on five simulated sections

[Figure](figure/simulated_five/poses.pdf) · [LaTeX table](data/simulated_five/errors.tex) · [CSV](data/simulated_five/errors.csv) · [Full metrics and winning seed ranks](data/simulated_five/metrics.csv)

From `0415-test0` in the cos429 environment, run `MPLBACKEND=Agg python simulated_five.py`. Add `--recompute` to repeat the full search. The script defaults to `--top_k 10 --normal_step_deg 10 --small_spacing 2 --beam 4 --threads 3 --workers 4 --dpi 300`. It keeps a separate cache in `data/simulated_five/poses`.

The search uses 277 distinct normals spanning a hemisphere. Retain the ten highest-ranked silhouette candidates after suppression and pass them to MIND-only FFT layer 1. Advance a beam of four to layer 2. Report the top-ranked prefilter and final rigid planes. No training or landmark selection enters this comparison.

Each error is the mean 3D Euclidean distance between corresponding predicted and true coordinates across the full 180 × 176 grid. One reduced voxel spans six native voxels along each axis. The mean row weights the five sections equally. The figure shows native-resolution CT reslices, with the same reduced-voxel errors, full rotation error in degrees and tissue IoU. The figure and table share the same score matrix and three-decimal formatting.

Use `\usepackage{booktabs}` and `\input{data/simulated_five/errors.tex}` for the complete table. The older files `data/fft_layers/table_clean.csv` (49 normals, top ten) and `data/top5_pose/errors.csv` (277 normals, top five) record different protocols. Use the paired files linked above for Q1–Q5.
