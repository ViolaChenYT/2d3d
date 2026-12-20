# generate_nll_sim.py

## Purpose

Generate a nonlinear simulation sample named `sample_nll_0` by default.

The query image has the same shape `(H, W)` as the first two axes of the source
volume. The ground-truth sampling surface is built as:

1. a rigidly tilted base plane through the center of the 3D volume
2. plus a smooth nonlinear displacement field defined by sparse anchors in the
   query plane and interpolated with a thin-plate spline kernel

## Base Plane

The rigid base plane matches the old rigid `sample1` default:

- center: `((H - 1)/2, (W - 1)/2, D//2)`
- tilt angle: `atan(0.1)`
- rotation axis: `(1, -1, 0) / sqrt(2)`

This gives a rigid plane with basis vectors `e1, e2` and normal
`n0 = e1 x e2`.

## Nonlinear Residual

The nonlinear component is defined in native `(row, col, depth)` voxel axes.

### Anchor sampling

- Sample `N_A` random anchor points in the query plane.
- Default `N_A = 12`.
- Random anchors are required to be at least `125` query-plane pixels apart in
  Euclidean distance by default.
- For each anchor, sample independent drifts:
  - row drift in `[-drift0 * H, +drift0 * H]`
  - col drift in `[-drift1 * W, +drift1 * W]`
  - depth drift in `[-drift2 * D, +drift2 * D]`

Defaults:

- `drift0 = 0.03`
- `drift1 = 0.03`
- `drift2 = 0.02`

### Corner constraints

Four extra anchors are added at:

- `(0, 0)`
- `(0, W - 1)`
- `(H - 1, 0)`
- `(H - 1, W - 1)`

with exactly zero displacement.

### Interpolation

Each of the three displacement channels is interpolated over the full query
grid using `scipy.interpolate.RBFInterpolator` with kernel
`thin_plate_spline`.

The resulting dense field is the nonlinear residual `Delta(h, w)`.

## Final Ground Truth

Let `G(h, w)` be the rigid base coordinates. The final absolute sampling
coordinates are:

```text
R(h, w) = G(h, w) + Delta(h, w)
```

The image is generated in the forward-sampling convention:

```text
image[h, w] = volume[R[h, w, 0], R[h, w, 1], R[h, w, 2]]
```

Ground-truth flow is defined relative to the flat initialization grid:

```text
gt_flow = gt_coords - init_coords
```

## Outputs

For output stem `sample_nll_0`:

| File | Description |
|---|---|
| `data/sample_nll_0.npy` | generated query image `(H, W)` |
| `data/sample_nll_0_gt_coords.npy` | absolute GT sampling coordinates `(H, W, 3)` |
| `data/sample_nll_0_gt_flow.npy` | forward-sampling GT flow relative to flat initialization |
| `data/sample_nll_0_gt_base_coords.npy` | rigid base-plane coordinates |
| `data/sample_nll_0_gt_nonlinear_residual.npy` | dense nonlinear displacement field |
| `data/sample_nll_0_anchors.npz` | anchor positions, anchor drifts, plane params, and metadata |
| `figure/sample_nll_0.png` | generated image with metadata |
| `figure/sample_nll_0_anchors.png` | anchor diagnostic figure |

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--output_name` | `sample_nll_0` | output stem |
| `--num_anchors` | `12` | number of random nonlinear anchors |
| `--drift0` | `0.03` | max row drift as fraction of `H` |
| `--drift1` | `0.03` | max col drift as fraction of `W` |
| `--drift2` | `0.02` | max depth drift as fraction of `D` |
| `--tilt_tan` | `0.1` | base tilt parameter; angle is `atan(tilt_tan)` |
| `--seed` | `17` | RNG seed |
| `--init_x` | `0.0` | flat initialization offset along row axis |
| `--init_y` | `0.0` | flat initialization offset along col axis |
| `--min_anchor_dist` | `125.0` | minimum Euclidean distance between random anchors |

## Notes

- Pixel and voxel spacing are assumed isotropic and equal.
- The nonlinear drift is currently defined in native `(row, col, depth)` axes,
  not along `(e1, e2, n0)`.
- Re-running the script with the same seed overwrites the outputs deterministically.
