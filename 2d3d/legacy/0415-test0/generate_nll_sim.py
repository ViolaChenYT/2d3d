"""
generate_nll_sim.py

Generate a nonlinear 2D test image from a 3D volume by starting from a rigidly
tilted base plane through the volume center and adding a smooth thin-plate
spline displacement field defined by sparse anchors in the query plane.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates

BASE = "/n/fs/ragr-data/users/hz7140/multimodal_alignment/2d3d/0415-test0"
FIG_DIR = os.path.join(BASE, "figure")
DATA_DIR = os.path.join(BASE, "data")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

DEFAULT_OUTPUT_NAME = "sample_nll_1"
DEFAULT_NUM_ANCHORS = 10
DEFAULT_DRIFT0 = 0.04
DEFAULT_DRIFT1 = 0.04
DEFAULT_DRIFT2 = 0.04
DEFAULT_TILT_TAN = 0.2
DEFAULT_SEED = 888
DEFAULT_INIT_X = 0.0
DEFAULT_INIT_Y = 0.0
# Z always initialized to the middle of the volume.
DEFAULT_MIN_ANCHOR_DIST = 140.0


def parse_args():
    parser = argparse.ArgumentParser(description="Generate nonlinear TPS simulation sample")
    parser.add_argument("--output_name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--num_anchors", default=DEFAULT_NUM_ANCHORS, type=int)
    parser.add_argument("--drift0", default=DEFAULT_DRIFT0, type=float,
                        help="Max absolute row-axis drift as a fraction of H")
    parser.add_argument("--drift1", default=DEFAULT_DRIFT1, type=float,
                        help="Max absolute col-axis drift as a fraction of W")
    parser.add_argument("--drift2", default=DEFAULT_DRIFT2, type=float,
                        help="Max absolute depth-axis drift as a fraction of D")
    parser.add_argument("--tilt_tan", default=DEFAULT_TILT_TAN, type=float,
                        help="Base tilt parameter; angle is atan(tilt_tan)")
    parser.add_argument("--seed", default=DEFAULT_SEED, type=int)
    parser.add_argument("--init_x", default=DEFAULT_INIT_X, type=float)
    parser.add_argument("--init_y", default=DEFAULT_INIT_Y, type=float)
    parser.add_argument("--min_anchor_dist", default=DEFAULT_MIN_ANCHOR_DIST, type=float,
                        help="Minimum Euclidean distance between random anchors in the query plane")
    return parser.parse_args()


def rodrigues_rotation(axis, angle_rad):
    """Return the 3x3 rotation matrix for rotating around a unit axis."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    ax, ay, az = axis
    K = np.array([
        [0.0, -az, ay],
        [az, 0.0, -ax],
        [-ay, ax, 0.0],
    ])
    eye = np.eye(3, dtype=np.float64)
    return eye + np.sin(angle_rad) * K + (1.0 - np.cos(angle_rad)) * (K @ K)


def build_rigid_plane_coords(shape, center, angle_rad):
    """Return absolute coordinates for a rigidly tilted plane."""
    H, W = shape
    row_center, col_center, depth_center = center
    axis = np.array([1.0, -1.0, 0.0], dtype=np.float64) / np.sqrt(2.0)
    rot = rodrigues_rotation(axis, angle_rad)
    e1 = rot @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e2 = rot @ np.array([0.0, 1.0, 0.0], dtype=np.float64)

    row_offsets = np.arange(H, dtype=np.float64) - row_center
    col_offsets = np.arange(W, dtype=np.float64) - col_center
    grid_row, grid_col = np.meshgrid(row_offsets, col_offsets, indexing="ij")

    coords = (
        np.asarray(center, dtype=np.float64)[None, None, :]
        + grid_row[..., None] * e1[None, None, :]
        + grid_col[..., None] * e2[None, None, :]
    )
    return coords.astype(np.float32), e1.astype(np.float32), e2.astype(np.float32)


def build_init_coords(shape, init_xyz):
    """Return the flat initialization grid in absolute coordinates."""
    H, W = shape
    init_x, init_y, init_z = init_xyz
    row_idx = np.arange(H, dtype=np.float32)
    col_idx = np.arange(W, dtype=np.float32)
    grid_row, grid_col = np.meshgrid(row_idx, col_idx, indexing="ij")
    grid_depth = np.full((H, W), float(init_z), dtype=np.float32)
    return np.stack([init_x + grid_row, init_y + grid_col, grid_depth], axis=-1)


def sample_volume_at_coords(vol, coords):
    """Tri-linearly interpolate the volume at absolute coordinates."""
    query = np.stack([coords[..., 0], coords[..., 1], coords[..., 2]], axis=0).reshape(3, -1)
    return map_coordinates(vol, query, order=1, mode="nearest").reshape(coords.shape[:2])


def make_anchor_field(shape, depth_size, rng, num_anchors, drift_xyz, min_anchor_dist,
                      kernel="thin_plate_spline"):
    """
    Build a smooth dense displacement field from sparse anchor displacements.

    Returns dense field (H, W, 3), anchor positions (N, 2), and anchor displacements (N, 3).
    """
    H, W = shape
    drift0, drift1, drift2 = drift_xyz
    all_hw = np.stack(np.meshgrid(np.arange(H), np.arange(W), indexing="ij"), axis=-1).reshape(-1, 2)
    corners = np.array([
        [0, 0],
        [0, W - 1],
        [H - 1, 0],
        [H - 1, W - 1],
    ], dtype=np.int64)
    mask = np.ones(len(all_hw), dtype=bool)
    for corner in corners:
        mask &= ~np.all(all_hw == corner[None, :], axis=1)
    interior_hw = all_hw[mask]
    if num_anchors > len(interior_hw):
        raise ValueError(f"Requested {num_anchors} anchors but only {len(interior_hw)} unique interior points exist")

    perm = rng.permutation(len(interior_hw))
    chosen = []
    for idx in perm:
        pt = interior_hw[idx].astype(np.float64)
        if not chosen:
            chosen.append(pt)
            continue
        dists = np.linalg.norm(np.asarray(chosen) - pt[None, :], axis=1)
        if np.all(dists >= min_anchor_dist):
            chosen.append(pt)
        if len(chosen) == num_anchors:
            break
    if len(chosen) != num_anchors:
        raise ValueError(
            f"Could not place {num_anchors} anchors with min distance {min_anchor_dist} "
            f"on a query plane of shape {(H, W)}"
        )
    random_hw = np.asarray(chosen, dtype=np.float64)
    random_disp = np.stack([
        rng.uniform(-drift0 * H, drift0 * H, size=num_anchors),
        rng.uniform(-drift1 * W, drift1 * W, size=num_anchors),
        rng.uniform(-drift2 * depth_size, drift2 * depth_size, size=num_anchors),
    ], axis=1).astype(np.float64)

    corners = np.array([
        [0.0, 0.0],
        [0.0, W - 1.0],
        [H - 1.0, 0.0],
        [H - 1.0, W - 1.0],
    ], dtype=np.float64)
    corner_disp = np.zeros((4, 3), dtype=np.float64)

    anchors_hw = np.concatenate([random_hw, corners], axis=0)
    anchors_disp = np.concatenate([random_disp, corner_disp], axis=0)

    query_hw = np.stack(np.meshgrid(np.arange(H, dtype=np.float64),
                                    np.arange(W, dtype=np.float64),
                                    indexing="ij"), axis=-1).reshape(-1, 2)

    dense_channels = []
    for axis_idx in range(3):
        rbf = RBFInterpolator(anchors_hw, anchors_disp[:, axis_idx], kernel=kernel, smoothing=0.0)
        dense_channels.append(rbf(query_hw).reshape(H, W))
    dense = np.stack(dense_channels, axis=-1).astype(np.float32)
    return dense, anchors_hw.astype(np.float32), anchors_disp.astype(np.float32)


def save_anchor_figure(path, image, anchors_hw, anchors_disp, metadata_text):
    """Save a diagnostic figure showing image, anchor positions, and anchor drifts."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    channel_titles = ["row drift", "col drift", "depth drift"]

    for axis_idx, ax in enumerate(axes):
        ax.imshow(image, cmap="gray", aspect="equal")
        sc = ax.scatter(
            anchors_hw[:, 1], anchors_hw[:, 0],
            c=anchors_disp[:, axis_idx], cmap="RdBu_r", s=36,
            vmin=-np.max(np.abs(anchors_disp[:, axis_idx])) - 1e-6,
            vmax=np.max(np.abs(anchors_disp[:, axis_idx])) + 1e-6,
        )
        ax.set_title(channel_titles[axis_idx])
        ax.axis("off")
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="voxels")

    fig.text(0.02, 0.02, metadata_text, fontsize=8, family="monospace")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


args = parse_args()
rng = np.random.default_rng(args.seed)
vol = np.load(os.path.join(BASE, "cropped_img.npy")).astype(np.float32)
vol_shape = vol.shape
H, W, D = vol_shape
init_z = float(D // 2)

init_coords = build_init_coords((H, W), (args.init_x, args.init_y, init_z))
plane_center = np.array([(H - 1) / 2.0, (W - 1) / 2.0, init_z], dtype=np.float64)
tilt_angle_rad = np.arctan(args.tilt_tan)
base_coords, e1, e2 = build_rigid_plane_coords((H, W), plane_center, tilt_angle_rad)
base_normal = np.cross(e1, e2).astype(np.float32)

nonlinear_residual, anchors_hw, anchors_disp = make_anchor_field(
    (H, W),
    depth_size=D,
    rng=rng,
    num_anchors=args.num_anchors,
    drift_xyz=(args.drift0, args.drift1, args.drift2),
    min_anchor_dist=args.min_anchor_dist,
)
gt_coords = (base_coords + nonlinear_residual).astype(np.float32)
gt_flow = (gt_coords - init_coords).astype(np.float32)
sample = sample_volume_at_coords(vol, gt_coords)

coords_path = os.path.join(DATA_DIR, f"{args.output_name}_gt_coords.npy")
flow_path = os.path.join(DATA_DIR, f"{args.output_name}_gt_flow.npy")
base_path = os.path.join(DATA_DIR, f"{args.output_name}_gt_base_coords.npy")
nonlinear_path = os.path.join(DATA_DIR, f"{args.output_name}_gt_nonlinear_residual.npy")
image_path = os.path.join(DATA_DIR, f"{args.output_name}.npy")
anchors_path = os.path.join(DATA_DIR, f"{args.output_name}_anchors.npz")
fig_image_path = os.path.join(FIG_DIR, f"{args.output_name}.png")
fig_anchor_path = os.path.join(FIG_DIR, f"{args.output_name}_anchors.png")

np.save(image_path, sample.astype(np.float32))
np.save(coords_path, gt_coords.astype(np.float32))
np.save(flow_path, gt_flow.astype(np.float32))
np.save(base_path, base_coords.astype(np.float32))
np.save(nonlinear_path, nonlinear_residual.astype(np.float32))
np.savez(
    anchors_path,
    anchors_hw=anchors_hw,
    anchors_disp=anchors_disp,
    tilt_tan=np.float32(args.tilt_tan),
    tilt_angle_deg=np.float32(np.degrees(tilt_angle_rad)),
    seed=np.int32(args.seed),
    num_anchors=np.int32(args.num_anchors),
    min_anchor_dist=np.float32(args.min_anchor_dist),
    drift0=np.float32(args.drift0),
    drift1=np.float32(args.drift1),
    drift2=np.float32(args.drift2),
    init_xyz=np.asarray([args.init_x, args.init_y, init_z], dtype=np.float32),
    plane_center=plane_center.astype(np.float32),
    e1=e1.astype(np.float32),
    e2=e2.astype(np.float32),
    n0=base_normal.astype(np.float32),
)

metadata_text = (
    f"seed={args.seed}  N_A={args.num_anchors}  "
    f"min_dist={args.min_anchor_dist:.1f}  "
    f"drift=({args.drift0:.3f}, {args.drift1:.3f}, {args.drift2:.3f})  "
    f"tilt_deg={np.degrees(tilt_angle_rad):.3f}"
)

fig, ax = plt.subplots(figsize=(9, 3))
ax.imshow(sample, cmap="gray", aspect="equal")
ax.set_title(args.output_name)
ax.axis("off")
fig.text(0.02, 0.02, metadata_text, fontsize=8, family="monospace")
fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
fig.savefig(fig_image_path, dpi=150, bbox_inches="tight")
plt.close(fig)

save_anchor_figure(fig_anchor_path, sample, anchors_hw, anchors_disp, metadata_text)

print(f"Saved image:       {image_path}")
print(f"Saved GT coords:   {coords_path}")
print(f"Saved GT flow:     {flow_path}")
print(f"Saved base coords: {base_path}")
print(f"Saved nonlinear:   {nonlinear_path}")
print(f"Saved anchors:     {anchors_path}")
print(f"Saved figure:      {fig_image_path}")
print(f"Saved anchors fig: {fig_anchor_path}")
print(
    f"Base normal={np.array2string(base_normal, precision=4)}  "
    f"GT depth range=[{gt_coords[..., 2].min():.2f}, {gt_coords[..., 2].max():.2f}]"
)
