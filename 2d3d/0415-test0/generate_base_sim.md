# generate_base_sim.py

## Purpose

Generate three rigid-plane 2D grayscale test images by sampling planes from the
3D volume `cropped_img.npy` of shape `(H, W, D)`.

The simulation now matches the current training setup:

- all geometry is expressed in absolute voxel coordinates `(row, col, depth)`
- `sample1` and `sample2` are true rigidly tilted planes
- ground truth is stored in forward-sampling form relative to the flat
  initialization grid

## Geometry

The flat initialization grid is:

```text
init_x = 0
init_y = 0
init_z = D // 2
R_init[h, w] = (init_x + h, init_y + w, init_z)
```

The rigid planes are centered at:

```text
p = ((H - 1) / 2, (W - 1) / 2, init_z)
```

The tilt angle is:

```text
theta = atan(0.1) ≈ 5.710593 degrees
```

The plane is rotated around the in-plane axis orthogonal to the `row = col`
direction:

```text
a = (1, -1, 0) / sqrt(2)
```

This produces:

- `sample0`: zero rotation
- `sample1`: `+theta` rigid tilt toward `row = col`
- `sample2`: `-theta` rigid tilt toward `row = col`

## Sampling Convention

For each sample, the script builds absolute coordinates `coords[h, w]` and
samples the volume by tri-linear interpolation:

```text
sample[h, w] = vol[coords[h, w, 0], coords[h, w, 1], coords[h, w, 2]]
```

Out-of-bounds coordinates are handled with nearest-border behavior
(`scipy.ndimage.map_coordinates(..., mode="nearest")`), matching the
`padding_mode="border"` behavior used by the current PyTorch transformer.

## Saved Outputs

| File | Description |
|---|---|
| `figure/sample0.png` | flat initialization plane |
| `figure/sample1.png` | rigid forward tilt |
| `figure/sample2.png` | rigid backward tilt |
| `data/sample0.npy` | sampled image `(H, W)` |
| `data/sample1.npy` | sampled image `(H, W)` |
| `data/sample2.npy` | sampled image `(H, W)` |
| `data/sample0_gt_flow.npy` | forward-sampling GT residuals relative to the flat init grid |
| `data/sample1_gt_flow.npy` | forward-sampling GT residuals relative to the flat init grid |
| `data/sample2_gt_flow.npy` | forward-sampling GT residuals relative to the flat init grid |
| `data/sample0_gt_coords.npy` | absolute GT coordinates `(H, W, 3)` |
| `data/sample1_gt_coords.npy` | absolute GT coordinates `(H, W, 3)` |
| `data/sample2_gt_coords.npy` | absolute GT coordinates `(H, W, 3)` |

Ground-truth flow is defined as:

```text
gt_flow[h, w] = gt_coords[h, w] - R_init[h, w]
```

This is exactly the forward-sampling convention used by the new training code.

## Notes

- The rigid tilt introduces small row/col offsets as well as depth offsets.
- There are no local nonlinearities in these samples; they are intended as a
  pose-recovery test for the alternating rigid-fit pipeline.

## Idempotency

Output directories are created with `exist_ok=True`, and repeated runs simply
overwrite the saved figures and arrays.
