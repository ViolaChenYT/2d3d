"""
generate_base_sim.py

Generate rigid-plane 2D test images from a 3D volume by sampling three planes:
  - sample0: flat initialization plane
  - sample1: rigid tilt by +atan(0.1) toward row=col
  - sample2: rigid tilt by -atan(0.1) toward row=col

Ground-truth outputs are stored in the forward-sampling convention used by the
current training code:

    reference[h, w] = vol[coords[h, w, 0], coords[h, w, 1], coords[h, w, 2]]

with residual flow defined relative to the flat initialization grid.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates

BASE = "/n/fs/ragr-data/users/hz7140/multimodal_alignment/2d3d/0415-test0"
FIG_DIR = os.path.join(BASE, "figure")
DATA_DIR = os.path.join(BASE, "data")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

INIT_X = 0.0
INIT_Y = 0.0
TILT_TAN = 0.1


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
    """
    Return absolute coordinates for a rigidly tilted plane.

    shape  : (H, W)
    center : (row_center, col_center, depth_center)
    angle_rad : tilt angle around the axis orthogonal to the row=col direction
    """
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


def sample_volume_at_coords(vol, coords):
    """Tri-linearly interpolate the volume at absolute coordinates."""
    query = np.stack([coords[..., 0], coords[..., 1], coords[..., 2]], axis=0).reshape(3, -1)
    return map_coordinates(vol, query, order=1, mode="nearest").reshape(coords.shape[:2])


def build_init_coords(shape, init_xyz):
    """Return the flat initialization grid in absolute coordinates."""
    H, W = shape
    init_x, init_y, init_z = init_xyz
    row_idx = np.arange(H, dtype=np.float32)
    col_idx = np.arange(W, dtype=np.float32)
    grid_row, grid_col = np.meshgrid(row_idx, col_idx, indexing="ij")
    grid_depth = np.full((H, W), float(init_z), dtype=np.float32)
    return np.stack([init_x + grid_row, init_y + grid_col, grid_depth], axis=-1)


def plane_summary(name, coords, e1, e2):
    """Return a short human-readable description of a plane sample."""
    n0 = np.cross(e1, e2)
    z_min = float(coords[..., 2].min())
    z_max = float(coords[..., 2].max())
    return (
        f"{name}: z-range=[{z_min:.2f}, {z_max:.2f}]  "
        f"e1={np.array2string(e1, precision=4)}  "
        f"e2={np.array2string(e2, precision=4)}  "
        f"n0={np.array2string(n0, precision=4)}"
    )


vol = np.load(os.path.join(BASE, "cropped_img.npy")).astype(np.float32)
H, W, D = vol.shape
INIT_Z = float(D // 2)
INIT_COORDS = build_init_coords((H, W), (INIT_X, INIT_Y, INIT_Z))
PLANE_CENTER = np.array([(H - 1) / 2.0, (W - 1) / 2.0, INIT_Z], dtype=np.float64)
TILT_ANGLE_RAD = np.arctan(TILT_TAN)

coords0, e10, e20 = build_rigid_plane_coords((H, W), PLANE_CENTER, angle_rad=0.0)
coords1, e11, e21 = build_rigid_plane_coords((H, W), PLANE_CENTER, angle_rad=TILT_ANGLE_RAD)
coords2, e12, e22 = build_rigid_plane_coords((H, W), PLANE_CENTER, angle_rad=-TILT_ANGLE_RAD)

img0 = sample_volume_at_coords(vol, coords0)
img1 = sample_volume_at_coords(vol, coords1)
img2 = sample_volume_at_coords(vol, coords2)

flow0 = (coords0 - INIT_COORDS).astype(np.float32)
flow1 = (coords1 - INIT_COORDS).astype(np.float32)
flow2 = (coords2 - INIT_COORDS).astype(np.float32)

for i, img in enumerate([img0, img1, img2]):
    np.save(os.path.join(DATA_DIR, f"sample{i}.npy"), img.astype(np.float32))

for i, flow in enumerate([flow0, flow1, flow2]):
    np.save(os.path.join(DATA_DIR, f"sample{i}_gt_flow.npy"), flow.astype(np.float32))

for i, coords in enumerate([coords0, coords1, coords2]):
    np.save(os.path.join(DATA_DIR, f"sample{i}_gt_coords.npy"), coords.astype(np.float32))

summaries = [
    plane_summary("sample0", coords0, e10, e20),
    plane_summary("sample1", coords1, e11, e21),
    plane_summary("sample2", coords2, e12, e22),
]

for i, (img, summary) in enumerate(zip([img0, img1, img2], summaries)):
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.imshow(img, cmap="gray", aspect="equal")
    ax.set_title(f"sample{i}")
    ax.axis("off")
    fig.text(0.02, 0.02, summary, fontsize=8, family="monospace")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    fig.savefig(os.path.join(FIG_DIR, f"sample{i}.png"), dpi=150)
    plt.close(fig)

print(f"Done. Volume shape: {vol.shape}")
print(f"Initialization grid: init_x={INIT_X:.1f}  init_y={INIT_Y:.1f}  init_z={INIT_Z:.1f}")
print(f"Tilt angle: atan({TILT_TAN}) = {np.degrees(TILT_ANGLE_RAD):.6f} degrees")
for summary in summaries:
    print(summary)
