"""
utils.py  -  Absolute-coordinate spatial transformer and geometry utilities.

The current pipeline predicts a residual field D(h, w) on top of a rigidly
fitted baseline plane G(h, w). The final sampling coordinates are

    R(h, w) = G(h, w) + D(h, w)

with each coordinate stored in voxel units as (row, col, depth). The spatial
transformer samples a 3D volume at these absolute coordinates to produce the
warped 2D image.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def generate_grid2D_tensor(shape):
    """Return (2, H, W) normalized [-1, 1] coordinate grid (row, col)."""
    h_grid = torch.linspace(-1.0, 1.0, shape[0])
    w_grid = torch.linspace(-1.0, 1.0, shape[1])
    h_grid, w_grid = torch.meshgrid(h_grid, w_grid, indexing="ij")
    return torch.stack([h_grid, w_grid], dim=0)


def build_initial_coords_tensor(shape, init_xyz, device=None, dtype=torch.float32):
    """
    Build absolute sampling coordinates from a flat initialization patch.

    shape    : (H, W) query image shape
    init_xyz : (init_x, init_y, init_z) in voxel units, where init_x indexes the
               first volume axis (rows), init_y the second (cols), and init_z
               the depth axis.
    Returns  : (1, 3, H, W) tensor of absolute voxel coordinates.
    """
    H, W = shape
    init_x, init_y, init_z = init_xyz
    h_idx = torch.arange(H, device=device, dtype=dtype)
    w_idx = torch.arange(W, device=device, dtype=dtype)
    grid_h, grid_w = torch.meshgrid(h_idx, w_idx, indexing="ij")
    grid_d = torch.full((H, W), float(init_z), device=device, dtype=dtype)
    coords = torch.stack([float(init_x) + grid_h, float(init_y) + grid_w, grid_d], dim=0)
    return coords.unsqueeze(0)


def _centered_lattice_points(shape):
    """Return centered query lattice points as an (H*W, 3) numpy array."""
    H, W = shape
    h_idx = np.arange(H, dtype=np.float64) - 0.5 * (H - 1)
    w_idx = np.arange(W, dtype=np.float64) - 0.5 * (W - 1)
    grid_h, grid_w = np.meshgrid(h_idx, w_idx, indexing="ij")
    grid_z = np.zeros_like(grid_h)
    return np.stack([grid_h, grid_w, grid_z], axis=-1).reshape(-1, 3)


def _procrustes_rt_fixed(X, Y):
    """
    Rigid Procrustes fit specialized to one-to-one correspondences.

    This follows the same SVD core as legacy/minibatch_FGW.py:procrustes_Rt,
    but avoids constructing an explicit dense identity coupling matrix.

    X : (N, 3) source points
    Y : (N, 3) target points
    Returns rotation Q and translation t such that Y ~= (Q @ X.T).T + t.
    """
    if X.ndim != 2 or Y.ndim != 2 or X.shape != Y.shape or X.shape[1] != 3:
        raise ValueError(f"Expected matched (N, 3) arrays, got X={X.shape}, Y={Y.shape}")

    mu_X = X.mean(axis=0)
    mu_Y = Y.mean(axis=0)
    Z = (X - mu_X).T
    W = (Y - mu_Y).T
    H = W @ Z.T
    U, _, Vt = np.linalg.svd(H)
    Q = U @ Vt

    # Standard rigid-fit correction: reflections are not allowed here.
    if np.linalg.det(Q) < 0:
        Vt[-1, :] *= -1.0
        Q = U @ Vt

    t = mu_Y - Q @ mu_X
    return Q, t


def fit_rigid_plane_to_coords(coords, upward_facing=True):
    """
    Fit a rigid plane G(h, w) = p + u(h) e1 + v(w) e2 to absolute coordinates.

    coords : (1, 3, H, W) tensor or (H, W, 3) array of absolute voxel coords
    Returns:
      {
        "coords":    (1, 3, H, W) tensor baseline grid,
        "p":         (3,) tensor,
        "e1":        (3,) tensor,
        "e2":        (3,) tensor,
        "n0":        (3,) tensor,
      }
    """
    if isinstance(coords, torch.Tensor):
        coords_t = coords.detach()
        device = coords_t.device
        dtype = coords_t.dtype
        coords_np = coords_t.cpu().numpy()
    else:
        coords_np = np.asarray(coords)
        device = None
        dtype = torch.float32

    if coords_np.ndim == 4:
        if coords_np.shape[0] != 1 or coords_np.shape[1] != 3:
            raise ValueError(f"Expected coords shape (1, 3, H, W), got {coords_np.shape}")
        H, W = coords_np.shape[2:]
        target = np.moveaxis(coords_np[0], 0, -1).reshape(-1, 3)
    elif coords_np.ndim == 3 and coords_np.shape[-1] == 3:
        H, W = coords_np.shape[:2]
        target = coords_np.reshape(-1, 3)
    else:
        raise ValueError(f"Unsupported coords shape {coords_np.shape}")

    source = _centered_lattice_points((H, W))
    Q, p = _procrustes_rt_fixed(source, target)
    e1 = Q[:, 0].copy()
    e2 = Q[:, 1].copy()
    n0 = np.cross(e1, e2)

    # Keep the fitted plane consistently upward-facing.
    if upward_facing and n0[2] < 0:
        e2 *= -1.0
        n0 *= -1.0

    baseline_flat = p[None, :] + source[:, [0]] * e1[None, :] + source[:, [1]] * e2[None, :]
    baseline_hw3 = baseline_flat.reshape(H, W, 3).astype(np.float32)
    baseline_t = torch.from_numpy(baseline_hw3).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)

    p_t = torch.tensor(p, device=device, dtype=dtype)
    e1_t = torch.tensor(e1, device=device, dtype=dtype)
    e2_t = torch.tensor(e2, device=device, dtype=dtype)
    n0_t = torch.tensor(n0 / np.linalg.norm(n0), device=device, dtype=dtype)

    return {
        "coords": baseline_t,
        "p": p_t,
        "e1": e1_t,
        "e2": e2_t,
        "n0": n0_t,
    }


def plane_params_to_string(plane):
    """Format a fitted plane dictionary for figure captions and logs."""
    def _fmt(v):
        vals = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        return "[" + ", ".join(f"{x:.3f}" for x in vals.tolist()) + "]"

    return (
        f"p={_fmt(plane['p'])}  "
        f"e1={_fmt(plane['e1'])}  "
        f"e2={_fmt(plane['e2'])}  "
        f"n0={_fmt(plane['n0'])}"
    )


class SpatialTransformerCoords3D(nn.Module):
    """
    Sample a 3D volume at absolute voxel coordinates.

    Volume layout for F.grid_sample (5-D): (N, C, D_vol, H_vol, W_vol).
    Coordinate layout: (row, col, depth) = (H_vol, W_vol, D_vol) axes.
    """

    def __init__(self, vol_shape, mode="bilinear"):
        super().__init__()
        self.H_vol, self.W_vol, self.D_vol = vol_shape
        self.mode = mode

    def forward(self, vol, coords, return_phi=False):
        """
        vol    : (N, C, D_vol, H_vol, W_vol)
        coords : (N, 3, H, W) absolute voxel coordinates (row, col, depth)
        Returns (N, C, H, W), optionally also the normalized grid phi.
        """
        if vol.ndim != 5:
            raise ValueError(f"Expected 5D volume tensor, got shape {tuple(vol.shape)}")
        if coords.ndim != 4 or coords.shape[1] != 3:
            raise ValueError(f"Expected coords shape (N, 3, H, W), got {tuple(coords.shape)}")
        if vol.shape[0] != coords.shape[0]:
            raise ValueError(f"Batch mismatch: vol {tuple(vol.shape)} vs coords {tuple(coords.shape)}")

        x_norm = 2.0 * coords[:, 1] / (self.W_vol - 1) - 1.0
        y_norm = 2.0 * coords[:, 0] / (self.H_vol - 1) - 1.0
        z_norm = 2.0 * coords[:, 2] / (self.D_vol - 1) - 1.0

        phi = torch.stack([x_norm, y_norm, z_norm], dim=-1).unsqueeze(1)
        out = F.grid_sample(
            vol, phi, mode=self.mode, align_corners=True, padding_mode="border"
        ).squeeze(2)
        return (out, phi) if return_phi else out


def oriented_area(coords, ref_normal=(0.0, 0.0, 1.0)):
    """
    Signed projected area of each forward-difference cell.

    coords      : (N, 3, H, W) absolute voxel coordinates
    ref_normal  : length-3 reference normal n0
    """
    if coords.ndim != 4 or coords.shape[1] != 3:
        raise ValueError(f"Expected coords shape (N, 3, H, W), got {tuple(coords.shape)}")

    tangent_h = coords[:, :, 1:, :-1] - coords[:, :, :-1, :-1]
    tangent_w = coords[:, :, :-1, 1:] - coords[:, :, :-1, :-1]

    tangent_h = tangent_h.permute(0, 2, 3, 1)
    tangent_w = tangent_w.permute(0, 2, 3, 1)
    normals = torch.cross(tangent_h, tangent_w, dim=-1)

    ref_normal = torch.as_tensor(ref_normal, device=coords.device, dtype=coords.dtype)
    ref_normal = ref_normal / ref_normal.norm().clamp_min(1e-8)
    return torch.sum(normals * ref_normal.view(1, 1, 1, 3), dim=-1)


def neg_Jdet_loss(coords, ref_normal=(0.0, 0.0, 1.0), eps=0.5):
    """Quadratic hinge on oriented areas below eps."""
    oriented_det = oriented_area(coords, ref_normal)
    return torch.mean(F.relu(float(eps) - oriented_det) ** 2)


def magnitude_loss(field):
    """Mean squared magnitude of a residual field. field: (N, 3, H, W)."""
    return torch.mean(field ** 2)


def bending_map(field):
    """Hessian Frobenius norm squared, summed over components on unit grid interiors."""
    if field.ndim != 4 or min(field.shape[-2:]) < 3:
        raise ValueError("Expected a (batch, channels, H, W) field with H,W >= 3")
    rr = field.diff(n=2, dim=2)[:, :, :, 1:-1]
    cc = field.diff(n=2, dim=3)[:, :, 1:-1, :]
    rc = (field[:, :, 2:, 2:] - field[:, :, 2:, :-2]
          - field[:, :, :-2, 2:] + field[:, :, :-2, :-2]) / 4
    return (rr.square() + cc.square() + 2 * rc.square()).sum(1)
