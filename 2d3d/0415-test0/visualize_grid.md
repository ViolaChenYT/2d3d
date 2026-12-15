# visualize_grid.py

Visualizes both absolute sampling coordinates and residual coordinates for a
saved sample, side-by-side with their simulation ground truth.

## What it produces

`figure/{sample_name}_grid.png` — a `3 x 4` figure:

| rows | meaning |
|---|---|
| 0 | first volume axis / row coordinate |
| 1 | second volume axis / col coordinate |
| 2 | depth coordinate |

| columns | meaning |
|---|---|
| 0 | predicted absolute coordinates |
| 1 | ground-truth absolute coordinates |
| 2 | predicted residual coordinates |
| 3 | ground-truth residual coordinates |

Each row uses a symmetric `RdBu_r` color scale within its predicted/GT pair,
with one shared colorbar per predicted/GT pair rather than one colorbar per
panel.

`figure/{sample_name}_grid3d.html` — a two-panel interactive 3D plane rendering:

- left: predicted absolute sampling grid
- right: ground-truth absolute sampling grid

The rendering uses an initial fixed view and draws:

- the full sampled plane intensity from the 3D source volume
- horizontal query-grid lines in `red`
- vertical query-grid lines in `green`

at a stride of 50 pixels, with the last row/column always included.

Both panels live in the same HTML file and their cameras are linked: dragging
or zooming one panel updates the other panel to the same view.

The HTML is exported through the local `plotly` Python package with the
Plotly JavaScript bundle embedded directly in the file, so it does not depend
on a remote CDN at view time.

## Plane-fit annotations

The script prints plane-fit parameters for both the predicted coordinates and
the ground-truth coordinates:

- `p`
- `e1`
- `e2`
- `n0 = e1 x e2`

These appear both in the console output and as monospace text under the saved
figure.

## Comparison construction

The simulation stores `data/{sample_name}_gt_flow.npy`. The visualization
rebuilds the ground-truth absolute coordinates from:

- the training initialization `(init_x, init_y, init_z)` saved in
  `data/{sample_name}_plane_fit.npz`
- the saved forward-sampling ground-truth flow

If `data/{sample_name}_gt_coords.npy` exists, the visualization loads those
absolute ground-truth coordinates directly and only derives `gt_flow` from them
for reporting.

It then fits a rigid plane to those ground-truth absolute coordinates and
computes the ground-truth residuals relative to that fitted plane.

For real-data samples without `*_gt_coords.npy` or `*_gt_flow.npy`, the script
compares the predicted surface against the flat initialization plane instead.
This lets the coordinate maps and interactive 3D grid render even when there is
no simulation ground truth.

## Usage

```bash
python3 visualize_grid.py --sample_name sample1
```

or, if the predicted output stem differs from the simulation sample stem:

```bash
python3 visualize_grid.py --sample_name sample1_smoketest --gt_sample_name sample1
```

The script reads:

- `data/{sample_name}_coords.npy`
- `data/{sample_name}_residual.npy`
- `data/{sample_name}_plane_fit.npz`
- `data/{gt_sample_name or sample_name}_gt_flow.npy`
- `cropped_img.npy` by default, or `--volume_path`

and writes:

- `figure/{sample_name}_grid.png`
- `figure/{sample_name}_grid3d.html`
