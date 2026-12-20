# utils.py

## Purpose

`utils.py` provides the absolute-coordinate spatial transformer, rigid plane
fitting helper, initialization helper, and geometry losses for FFT4 registration and evaluation.

## Contents

### `generate_grid2D_tensor(shape)`

Returns a `(2, H, W)` tensor of normalized `[-1, 1]` coordinates `(row, col)`.
This is the coordinate input to the residual MLP.

### `build_initial_coords_tensor(shape, init_xyz)`

Builds the initial absolute sampling coordinates `(1, 3, H, W)` in voxel space:

    row   = init_x + h
    col   = init_y + w
    depth = init_z

The coordinate convention is always `(row, col, depth)`.

### `fit_rigid_plane_to_coords(coords, upward_facing=True)`

With `upward_facing=False`, the fitted basis preserves the orientation of the matched pixel coordinates, including a normal pointing toward decreasing depth.

Fits a rigid baseline plane to a dense coordinate field `R(h, w)`.

The fitted model is

    G(h, w) = p + u(h) * e1 + v(w) * e2

where `u, v` are centered query-image lattice coordinates and `e1, e2` are
orthonormal 3D vectors. The returned normal is

    n0 = e1 x e2

with the sign flipped if needed so that `n0[2] >= 0`.

The Procrustes SVD core is adapted directly from
`legacy/minibatch_FGW.py:procrustes_Rt`, specialized to fixed one-to-one
correspondences so no dense coupling matrix is built.

### `SpatialTransformerCoords3D(vol_shape, mode="bilinear")`

Samples a 3D volume using absolute voxel coordinates.

**Inputs**
- `vol`: `(N, C, D_vol, H_vol, W_vol)`
- `coords`: `(N, 3, H, W)` absolute voxel coordinates `(row, col, depth)`

The transformer normalizes these coordinates into the `(x, y, z)` ordering
expected by `torch.nn.functional.grid_sample`.

**Returns**
- warped image `(N, C, H, W)`
- optionally the normalized grid `phi`

### `neg_Jdet_loss(coords, ref_normal, eps=0.5)`

Penalizes local foldovers of the absolute sampling surface relative to a
reference normal `n0`.

For the sampled surface `R(h, w)`, the local tangent vectors are computed by
forward finite differences. The orientation term is

    (dR/dh x dR/dw) · n0

and the loss is the mean squared hinge penalty on this quantity:

    mean( relu(eps - oriented_det)^2 )

### `magnitude_loss(field)`

Alternating training penalizes the mean squared displacement from the fitted rigid plane.

### Bending and signed area

bending_map(field) takes a tensor of shape (N, C, H, W) with unit grid spacing. On the common interior it sums squared row and column second differences plus twice the squared centered mixed derivative over C. Averaging the resulting (N, H-2, W-2) map gives the bending penalty. Constant and affine fields have zero energy. For (row squared, column squared, row times column) the energy is 10 per pixel.

oriented_area(coords, ref_normal) exposes the projected cross product used by neg_Jdet_loss. It returns one signed value per forward-difference cell. Values below the configured threshold incur a squared hinge. Positive area alone does not prove global injectivity.
