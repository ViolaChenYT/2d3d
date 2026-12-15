"""Estimate and save the rigid cutting plane for a volume/reference pair."""
from __future__ import annotations
from dataclasses import dataclass
import argparse
import os
import tempfile
import torch
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation
import tifffile
import torch.nn.functional as F
from scipy import ndimage
from scipy.ndimage import map_coordinates


BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
ROUGH_ALIGN_DIR = BASE.parent / "0414-inspects"
if str(ROUGH_ALIGN_DIR) not in sys.path:
    sys.path.append(str(ROUGH_ALIGN_DIR))      # append, so local utils.py etc. win name clashes
import rough_align_xenium_to_volume as ra      # noqa: E402
DEFAULT_INIT_X = 0.0
DEFAULT_INIT_Y = 0.0
DEFAULT_INIT_Z = 250.0
DEFAULT_THRESHOLD = 80.0
DEFAULT_SEARCH_GRID_SIZE = 96
DEFAULT_TILTS = (-18., 0., 18.)
DEFAULT_AREA_TOL = 0.35
DEFAULT_TOP_K = 10

def plane_coords(shape_hw, center, rotation):
    """(H, W, 3) absolute (row, col, depth) voxel coords of an H x W slice
    whose center pixel lands at `center`; rotation columns are e1, e2, n0."""
    H, W = shape_hw
    rotation = np.asarray(rotation, dtype=np.float64)
    e1, e2 = rotation[:, 0], rotation[:, 1]
    u = np.arange(H) - (H - 1) / 2
    v = np.arange(W) - (W - 1) / 2
    coords = (np.asarray(center, dtype=np.float64)[None, None, :]
              + u[:, None, None] * e1 + v[None, :, None] * e2)
    return coords.astype(np.float32)


def sample_slice(volume, coords, order=1, cval=0.0):
    """Trilinear sample of a (rows, cols, depths) volume; also returns an inside mask."""
    q = np.moveaxis(coords, -1, 0).reshape(3, -1)
    img = map_coordinates(volume, q, order=order, output=np.float32, mode="constant", cval=cval)
    upper = np.asarray(volume.shape, dtype=np.float32) - 1
    inside = np.all((coords >= 0) & (coords <= upper), axis=-1)
    return img.reshape(coords.shape[:2]).astype(np.float32), inside

def reference_hw(shape):
    """Spatial dimensions of an (H,W) image or a channel-first (C,H,W) stack."""
    if len(shape) not in (2, 3) or min(shape) < 1:
        raise ValueError(f"Expected a nonempty (H,W) or (C,H,W) reference, got {shape}")
    return int(shape[-2]), int(shape[-1])


def optional_init_xyz(x, y, z, depth):
    if x is None and y is None and z is None:
        return None
    return (0.0 if x is None else x, 0.0 if y is None else y,
            depth // 2 if z is None else z)

def match_spacing(img: np.ndarray, mask: np.ndarray, pixel_size_mm: float,
                  voxel_size_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Map centered reference pixels onto an isotropic volume-voxel lattice.

    img is (H,W) or (C,H,W); mask is (H,W). Both spacings must use the same
    units. Preserve the physical center when rounding the output field of view.
    """
    img = np.asarray(img)
    hw = reference_hw(img.shape)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != hw:
        raise ValueError("Reference image and mask must share spatial dimensions")
    sizes = np.array([pixel_size_mm, voxel_size_mm], dtype=float)
    if not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("Pixel and voxel sizes must be positive and finite")
    if pixel_size_mm == voxel_size_mm:
        return img, mask
    ratio = pixel_size_mm / voxel_size_mm
    out_hw = np.maximum(1, np.floor(np.asarray(hw) * ratio + 0.5).astype(int))
    matrix = np.eye(2) / ratio
    offset = ((np.asarray(hw) - 1) - (out_hw - 1) / ratio) / 2

    def resample(channel, order, dtype):
        return affine_transform(channel, matrix, offset, output_shape=tuple(out_hw),
                                output=dtype, order=order, mode="nearest", prefilter=False)

    if img.ndim == 2:
        matched = resample(img, 1, np.float32)
    else:
        matched = np.stack([resample(channel, 1, np.float32) for channel in img])
    return matched, resample(mask, 0, bool)


# ------------------------------- Stage 1: prefilter -------------------------------
def orientation_matches(normal_depth, row_projection, normal_sign, row_sign):
    return ((normal_sign == 0 or normal_depth * normal_sign > 1e-8)
            and (row_sign == 0 or row_projection * row_sign > 1e-8))


def silhouette_align(slice_mask: np.ndarray, section_mask: np.ndarray, *, frame=None,
                     normal_sign=0, row_sign=0):
    """
    wrapper for 2d rough aligner ra.mask_moments + ra.warp_to_fixed, the 4 principal-axis flips of ra.estimate_affine, but no per-axis scaling.

    Convention, (row, col) pixels:
        section_rc = R(theta) @ M @ (slice_rc - slice_center) + shift
        R(theta) = [[cos, -sin], [sin, cos]], M = diag(1, -1) if mirror, slice_center = ((h-1)/2, (w-1)/2)
    Returns dict(theta, mirror, shift, score=IoU), or None if a mask is empty.
    """
    slice_mask = np.asarray(slice_mask, dtype=bool)
    section_mask = np.asarray(section_mask, dtype=bool)
    if not slice_mask.any() or not section_mask.any():
        return None
    moving, fixed = ra.mask_moments(slice_mask), ra.mask_moments(section_mask)
    frame = np.eye(3) if frame is None else frame
    best = None
    for flip_x in (-1.0, 1.0):
        for flip_y in (-1.0, 1.0):
            linear = fixed.axes @ np.diag([flip_x, flip_y]) @ moving.axes.T   # ra.affine_from_moments, scale 1
            if normal_sign or row_sign:
                rc = linear[::-1, ::-1]
                if not orientation_matches(np.linalg.det(rc) * frame[2, 2],
                                           frame[0, :2] @ rc[:, 0], normal_sign, row_sign):
                    continue
            matrix = np.eye(3)
            matrix[:2, :2] = linear
            matrix[:2, 2] = fixed.centroid_xy - linear @ moving.centroid_xy
            # Count the rotated raster even when it extends beyond the section.
            h, w = slice_mask.shape
            corners = np.array([[-.5, -.5], [w-.5, -.5], [-.5, h-.5], [w-.5, h-.5]])
            bounds = corners @ linear.T + matrix[:2, 2]
            lower = np.minimum(0, np.floor(bounds.min(axis=0)).astype(int))
            upper = np.maximum(section_mask.shape[::-1], np.ceil(bounds.max(axis=0)).astype(int) + 1)
            padded = matrix.copy()
            padded[:2, 2] -= lower
            warped = ra.warp_to_fixed(slice_mask.astype(np.float32), padded,
                                      tuple((upper - lower)[::-1]), order=0) > 0.5
            j, i = -lower
            visible = warped[i:i+section_mask.shape[0], j:j+section_mask.shape[1]]
            inter = np.count_nonzero(visible & section_mask)
            iou = inter / (warped.sum() + section_mask.sum() - inter)
            if best is None or iou > best[0]:
                best = (iou, matrix)
    if best is None:
        return None
    iou, matrix = best
    A = matrix[:2, :2][::-1, ::-1]                    # ra's (x=col, y=row) -> (row, col)
    mirror = bool(np.linalg.det(A) < 0)
    if mirror:
        A = A @ np.diag([1.0, -1.0])
    h, w = slice_mask.shape
    shift_xy = matrix[:2, :2] @ np.array([(w - 1) / 2, (h - 1) / 2]) + matrix[:2, 2]
    return dict(theta=float(np.arctan2(A[1, 0], A[0, 0])), mirror=mirror,
                shift=shift_xy[::-1], score=iou)

def section_mask(section, thr):
    """ fixed-threshold tissue mask + closing / fill-holes"""
    m = ndimage.binary_fill_holes(ndimage.binary_closing(section > thr, iterations=2))
    lab, n_lab = ndimage.label(m)
    return lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:])) if n_lab > 1 else m

def frame_from_normal(n0):
    """
    constructs a 3D rotation matrix that aligns the coordinate-system depth axis with a given plane normal"""
    n = np.asarray(n0, dtype=np.float64)
    if n.shape != (3,) or not np.isfinite(n).all() or np.linalg.norm(n) == 0:
        raise ValueError("Expected a finite nonzero 3D normal")
    n = n / np.linalg.norm(n)
    axis = np.cross([0.0, 0.0, 1.0], n)
    s = np.linalg.norm(axis)
    if s < 1e-12:
        return np.eye(3) if n[2] > 0 else np.diag([1., -1., -1.])
    return Rotation.from_rotvec(axis / s * np.arctan2(s, n[2])).as_matrix()

def resample_volume_for_normal(vol, frame, spacing):
    """
    turns 3D volume into stack of parallel slices perpendicular to frame[:, 2], 
    spacing = how far apart should the parallel slices be
    Section k, pixel (i, j) is voxel  center + spacing * ((i-c) a + (j-c) b + (k-c) n),
    c = (S-1)/2, on an S^3 cube covering the volume diagonal. Outside the volume -> 0.
    Returns an (S, S, S) tensor indexed [k, i, j]."""
    if spacing < 1 or int(spacing) != spacing:
        raise ValueError("spacing must be a positive integer number of voxels")
    spacing = int(spacing)
    vol = torch.as_tensor(vol).detach().to(dtype=torch.float32)
    shape = torch.tensor(vol.shape, dtype=torch.float32, device=vol.device)
    S = int(np.ceil(torch.linalg.norm(shape - 1).item() / spacing)) + 1
    t = spacing * (torch.arange(S, device=vol.device) - (S - 1) / 2)
    a, b, n = torch.as_tensor(frame, dtype=torch.float32, device=vol.device).T
    source = vol.permute(2, 0, 1)[None, None]
    # Complete the final pooling block along each axis so edge voxels participate.
    pad = tuple(value for size in reversed(source.shape[-3:]) for value in (0, -size % spacing))
    if any(pad):
        source = F.pad(source, pad, mode="replicate")
    v = F.avg_pool3d(source, spacing, spacing)
    pooled = shape.new_tensor([v.shape[3], v.shape[4], v.shape[2]])
    plane = (shape - 1) / 2 + t[:, None, None] * a + t[None, :, None] * b
    stack = vol.new_empty((S, S, S))
    # Bound temporary 3-vector grids while retaining the scalar section stack.
    slab = max(1, 1_000_000 // (S * S))
    for start in range(0, S, slab):
        depths = t[start:start + slab]
        pts = plane[None] + depths[:, None, None, None] * n
        grid = 2 * (pts + 0.5) / (spacing * pooled) - 1
        sampled = F.grid_sample(v, grid[..., [1, 0, 2]][None], padding_mode="border",
                                align_corners=False)[0, 0]
        inside = ((pts >= 0) & (pts <= shape - 1)).all(dim=-1)
        stack[start:start + slab] = sampled.masked_fill(~inside, 0)
    return stack


def pose_from_section(frame, spacing, S, k, fit, vol_shape):
    """
    take a match found in one rotated section and express it as 6-dof pose in the original volume
    Section k + 2D fit -> (rx, ry, rz, p_row, p_col, p_depth), as in pose6d_to_plane.""" 
    a, b, n = frame.T
    c, s = np.cos(fit["theta"]), np.sin(fit["theta"])
    r2 = np.array([[c, -s], [s, c]]) @ np.diag([1.0, -1.0 if fit["mirror"] else 1.0])
    e1, e2 = (np.column_stack([a, b]) @ r2).T
    half = (S - 1) / 2
    i, j = fit["shift"]
    p = (np.asarray(vol_shape) - 1) / 2 + spacing * ((i - half) * a + (j - half) * b + (k - half) * n)
    angles = Rotation.from_matrix(np.column_stack([e1, e2, np.cross(e1, e2)])).as_euler("xyz")
    return np.concatenate([angles, p])

def prefilter(vol_clean: torch.Tensor, thr: float, slice_mask: np.ndarray,
              spacing: float, normals: np.ndarray, area_tol=0.25, nms_dz=2, top_k=10,
              normal_sign=0, row_sign=0) -> list:
    """Rank rigid silhouette fits on rotated sections by IoU.

    Coordinates and output poses use original volume voxels. The reference
    mask has one pixel per voxel; spacing is the integer coarse-grid stride.
    area_tol is a relative area tolerance and nms_dz is in coarse sections.
    Returned shift locates the full reference center in coarse section pixels.
    """
    if spacing < 1 or int(spacing) != spacing:
        raise ValueError("spacing must be a positive integer number of voxels")
    spacing = int(spacing)
    slice_mask = np.asarray(slice_mask, dtype=bool)
    small = slice_mask[::spacing, ::spacing]
    slice_area = small.sum()
    if not slice_area or top_k <= 0:
        return []
    # Striding an even-sized image can move its central pixel coordinate.
    center_offset = ((np.asarray(slice_mask.shape) - 1) / spacing
                     - (np.asarray(small.shape) - 1)) / 2
    cands = []
    for ni, normal in enumerate(normals):
        frame = frame_from_normal(normal)
        stack = resample_volume_for_normal(vol_clean, frame, spacing).cpu().numpy()
        for k, section in enumerate(stack):
            if not (section > thr).any():
                continue
            mask = section_mask(section, thr)
            if abs(mask.sum() - slice_area) > area_tol * slice_area:
                continue
            fit = silhouette_align(small, mask, frame=frame, normal_sign=normal_sign, row_sign=row_sign)
            if fit is None:
                continue
            c, s = np.cos(fit["theta"]), np.sin(fit["theta"])
            offset = center_offset.copy()
            if fit["mirror"]:
                offset[1] *= -1
            fit["shift"] += np.array([[c, -s], [s, c]]) @ offset
            cands.append(dict(fit, normal_index=ni, k=k,
                              pose6d=pose_from_section(frame, spacing, len(stack), k, fit, vol_clean.shape)))
    kept = []
    for cand in sorted(cands, key=lambda c: c["score"], reverse=True):
        if all(cand["normal_index"] != other["normal_index"]
               or abs(cand["k"] - other["k"]) > nms_dz for other in kept):
            kept.append(cand)
            if len(kept) == top_k:
                break
    return kept

# ------------------------------- Stage 2: FFT score in-plane shift -----------------
def fft_pad_shape(vol_hw: tuple[int, int], slice_hw: tuple[int, int]) -> tuple[int, int]:
    """(H'+h-1, W'+w-1) rounded up to a fast FFT size (e.g. next multiple of 32) to
    avoid circular wrap-around."""
    raise NotImplementedError


def precompute_volume_ffts(vol_desc: torch.Tensor, inside: torch.Tensor,
                           vol_mask: torch.Tensor, pad_hw: tuple[int, int]) -> dict:
    """
    vol_desc : (Z, K, H', W') MIND of the rotated volume, already multiplied by `inside`
    inside   : (Z, H', W')   1 inside the original volume
    vol_mask : (Z, H', W')   plane_masks(vol_rot, thr, cfg, zs) (for Dice)
    returns rfft2 (zero-padded to pad_hw) of:
        "desc"  : vol_desc                          (Z, K, ...)
        "sq"    : (vol_desc**2).sum(K)              (Z, ...)
        "in"    : inside                            (Z, ...)
        "mask"  : vol_mask                          (Z, ...)
        plus "mask_area" : vol_mask.sum((H', W'))   (Z,)   for Dice denominators
    Only for the z subset you will search (z0 +- depth_window) to save memory.
    """
    raise NotImplementedError


def fft_scores(F: dict, slice_desc: torch.Tensor, slice_mask: torch.Tensor,
               pad_hw: tuple[int, int], out_hw: tuple[int, int], cfg) -> torch.Tensor:
    """
    slice_desc (K, h, w), slice_mask (h, w) -> score map (Z, H'', W''), higher = better,
    where index (z, a, b) = slice canvas top-left at grid (z, a, b).

    Cross-correlation via FFT:  corr(A, B) = irfft2( rfft2(A) * conj(rfft2(B)) ),
    output index (a, b) = sum_{r,s} A[a+r, b+s] * B[r, s]   (valid for a <= H'-h etc.)

        Fs  = conj(rfft2(slice_desc * slice_mask))           (K, ...)
        Fm  = conj(rfft2(slice_mask))
        cross = irfft2( sum_K F["desc"] * Fs )               (Z, ...)
        vsq   = irfft2( F["sq"]  * Fm )
        n_in  = irfft2( F["in"]  * Fm )                      # slice px inside volume
        ssq   = ((slice_desc**2).sum(0) * slice_mask).sum()  # scalar
        # slice px outside the volume see v = 0 -> contribute ssq_px; keep them in
        # (penalises leaving the volume, as in the paper)
        mind  = -(ssq - 2*cross + vsq) / slice_mask.sum()    # mean SSD over slice mask

        inter = irfft2( F["mask"] * Fm )
        dice  = 2*inter / (slice_mask.sum() + F["mask_area"][:, None, None])

        score = (1 - w) * normalise(mind) + w * dice
        score[n_in < cfg.min_overlap * slice_mask.sum()] = -inf
    Crop to the valid region out_hw. Watch the float32 round-off in irfft (clamp n_in).
    Normalise mind to a comparable range before mixing with dice (e.g. divide by K,
    since per-px SSD lies in [0, K]) -> mind_term = 1 - SSD_mean / K in [0, 1].
    """
    raise NotImplementedError


def peaks_from_scores(scores: torch.Tensor, top_n: int, window: tuple | None = None
                      ) -> list[tuple[int, int, int, float]]:
    """
    Local maxima of the (Z, H'', W'') map: max_pool3d(kernel=5) == scores, then top_n.
    If window = (z0, a0, b0, dz, ds) restrict to that box (from the aligner).
    returns [(z, a, b, score), ...]
    """
    raise NotImplementedError


def fft_search(vol_clean: torch.Tensor, thr: float, slice_img: torch.Tensor,
               slice_mask: torch.Tensor, cands: list, spacing: float,
               cfg) -> list:
    """
    group cands by normal
    for n, group in groups:
        grid = make_rotated_grid(...)
        vol_rot, inside = resample_volume_for_normal(vol_clean, grid)   # or from cache
        zs = sorted(union(range(c.z - dz, c.z + dz + 1) for c in group))  # clip to grid
        mask_rot = plane_masks(vol_rot, thr, cfg, zs)                     # (Z, H', W')
        vd = mind_ssc_2d(vol_rot[zs, None], ...) * inside[zs, None]        # (Z, K, H', W')
        F  = precompute_volume_ffts(vd, inside[zs], mask_rot, pad_hw)
        for c in group:
            thetas  = c.theta + deg2rad(arange(-win, win + step, step))
            mirrors = [False, True] if cfg.try_both_mirrors else [c.mirror]
            for theta, mirror in product(thetas, mirrors):
                s_img, s_mask, ctr = transform_slice_2d(slice_img, slice_mask,
                                                        theta, mirror, c.scale)
                s_desc = mind_ssc_2d(s_img[None])[0] * s_mask    # cache by (theta, mirror, scale)
                S = fft_scores(F, s_desc, s_mask, ...)
                for z_i, a, b, sc in peaks_from_scores(S, top_n=3, window=...):
                    poses.append(pose_from_params(grid, zs[z_i], a, b, theta, mirror,
                                                  c.scale, ctr) with score sc)
    return top-k of nms_poses(poses) (cfg.k_refine)

    Cost per normal: 1 resample + Z'' 2D MIND + K*Z'' FFTs once,
                     then per (theta, mirror): K slice FFTs + Z'' iFFTs.
    """
    raise NotImplementedError
def prepared_reference_mask(reference_path):
    """Rebuild the rough-aligner's native Xenium mask on the prepared voxel grid."""
    path = Path(reference_path)
    if not path.stem.endswith("_ref"):
        return None
    prep_path = path.with_name(path.stem[:-4] + "_prep.npz")
    if not prep_path.exists():
        return None
    with np.load(prep_path) as prep:
        aligned = Path(str(prep["reference_path"]))
        row0, row1, col0, col1, step = (int(prep[k]) for k in
                                         ("row0", "row1", "col0", "col1", "downscale"))
    stem, sep, depth = aligned.stem.rpartition("-rough-aligned-z")
    if not sep:
        raise ValueError(f"Cannot resolve rough alignment for {aligned} in {prep_path}")
    directory = aligned.parent if aligned.exists() else ROUGH_ALIGN_DIR / "data"
    moving = ra.prepare_moving_image(np.load(directory / f"{stem}.npy", mmap_mode="r"))
    mask = ra.make_largest_mask(moving, ra.DEFAULT_MASK_THUMB_MAX_SIDE, xenium=True)
    with np.load(directory / f"{stem}-rough-affine-z{depth}.npz") as transform:
        aligned_mask = ra.warp_to_fixed(mask.astype(np.float32), transform["moving_to_fixed_affine"],
                                        tuple(transform["fixed_shape"]), order=0) > 0.5
    crop = aligned_mask[row0:row1, col0:col1]
    return match_spacing(crop, crop, 1, step)[1]


def initial_pose_candidates(volume, target, *, reference_mask=None, threshold=DEFAULT_THRESHOLD,
                            spacing=None, tilts=DEFAULT_TILTS, area_tol=DEFAULT_AREA_TOL,
                            top_k=DEFAULT_TOP_K, normal_sign=0, row_sign=0):
    """Score the prepared reference against the volume in their shared voxel units."""
    hw = reference_hw(target.shape)
    if volume.ndim != 3:
        raise ValueError("Expected a (rows, cols, depths) volume")
    if reference_mask is None:
        image = target.mean(axis=0, dtype=np.float32) if target.ndim == 3 else target
        reference_mask = section_mask(image, threshold)
    if reference_mask.shape != hw or not reference_mask.any():
        raise ValueError("Expected a nonempty tissue mask matching the prepared reference")
    if spacing is None:
        spacing = max(1, int(np.ceil(np.linalg.norm(np.asarray(volume.shape)-1) / DEFAULT_SEARCH_GRID_SIZE)))
    normals = [Rotation.from_euler("xy", (rx, ry), degrees=True).as_matrix()[:, 2]
               for rx in tilts for ry in tilts]
    hits = prefilter(volume, threshold, reference_mask, spacing, normals, area_tol=area_tol, top_k=top_k,
                     normal_sign=normal_sign, row_sign=row_sign)
    if not hits:
        raise ValueError("Prefilter found no matching sections; check the mask, threshold, spacing and area tolerance")
    return hits


def estimate_initial_pose(volume, target, init_xyz=None, **search_options):
    """Return the highest-IoU pose. The optional nominal origin does not restrict the search."""
    return initial_pose_candidates(volume, target, **search_options)[0]["pose6d"]


def add_orientation_arguments(parser):
    parser.add_argument("--normal_sign", type=int, choices=(-1, 0, 1), default=0,
                        help="Required sign of the oriented normal along volume depth (0: either)")
    parser.add_argument("--row_sign", type=int, choices=(-1, 0, 1), default=0,
                        help="Required sign of reference row direction along volume rows (0: either)")


def add_prefilter_arguments(parser):
    add_orientation_arguments(parser)
    parser.add_argument("--prefilter_spacing", type=int, help="Grid stride in voxels (default: automatic)")
    parser.add_argument("--prefilter_threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--prefilter_tilts", nargs="+", type=float, default=DEFAULT_TILTS,
                        help="Tilt angles in degrees sampled on each of the row and column axes")
    parser.add_argument("--prefilter_area_tol", type=float, default=DEFAULT_AREA_TOL)
    parser.add_argument("--prefilter_top_k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--reference_mask_path", help="Optional prepared (H,W) binary mask .npy")


def search_options_from_args(args):
    mask = (np.load(args.reference_mask_path) if args.reference_mask_path
            else prepared_reference_mask(args.reference_path))
    return dict(reference_mask=mask, threshold=args.prefilter_threshold, spacing=args.prefilter_spacing,
                tilts=args.prefilter_tilts, area_tol=args.prefilter_area_tol, top_k=args.prefilter_top_k,
                normal_sign=args.normal_sign, row_sign=args.row_sign)


@dataclass(frozen=True)
class Pose:
    """Absolute center and active rotation from reference axes to volume axes."""
    center: np.ndarray
    rotation: Rotation

    @classmethod
    def from_6dof(cls, values):
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("Expected six finite pose parameters")
        return cls(values[3:].copy(), Rotation.from_euler("xyz", values[:3]))

    @classmethod
    def from_plane(cls, plane):
        center = np.asarray(plane["p"], dtype=np.float64)
        basis = np.column_stack([plane[key] for key in ("e1", "e2", "n0")])
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Expected a finite 3D plane center")
        if (basis.shape != (3, 3) or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(basis), 1.0, atol=1e-5)):
            raise ValueError("Expected a right-handed orthonormal plane basis")
        return cls(center.copy(), Rotation.from_matrix(basis))

    def as_6dof(self):
        return np.concatenate((self.rotation.as_euler("xyz"), self.center))

    def as_plane(self):
        basis = self.rotation.as_matrix().astype(np.float32)
        return dict(p=self.center.astype(np.float32), e1=basis[:, 0],
                    e2=basis[:, 1], n0=basis[:, 2])


def pose6d_to_plane(pose):
    """Convert the estimator's existing six-value return type to plane fields."""
    return Pose.from_6dof(pose).as_plane()


def sample_volume_at_pose(volume, pose: Pose, reference_shape):
    """Sample a float32 (H,W) slice with trilinear interpolation and border padding."""
    if volume.ndim != 3:
        raise ValueError("Expected a (rows, cols, depths) volume")
    h, w = reference_hw(reference_shape)
    basis = pose.rotation.as_matrix()
    origin = pose.center - basis @ np.array([(h - 1) / 2, (w - 1) / 2, 0])
    # The third output axis has length one. SciPy visits only this plane.
    sampled = affine_transform(volume, basis, offset=origin, output_shape=(h, w, 1),
                               output=np.float32, order=1, mode="nearest", prefilter=False)
    return sampled[:, :, 0]


def initial_pose_path(reference_path, normal_sign=0, row_sign=0):
    suffix = f"_normal{normal_sign}_row{row_sign}" if normal_sign or row_sign else ""
    return DATA_DIR / f"{Path(reference_path).stem}{suffix}_initial_pose.npz"


def write_initial_pose(path, volume, reference, init_xyz=None, **search_options):
    if volume.ndim != 3:
        raise ValueError("Expected a (rows, cols, depths) volume")
    reference_hw(reference.shape)
    hits = initial_pose_candidates(volume, reference, **search_options)
    pose = hits[0]["pose6d"]
    print(f"Selected rank 1 of {len(hits)} silhouette candidates, IoU={hits[0]['score']:.4f}")
    plane = pose6d_to_plane(pose)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            np.savez(tmp, **plane, pose6d=pose, reference_shape=reference.shape,
                     candidate_poses=np.stack([hit["pose6d"] for hit in hits]),
                     candidate_ious=np.array([hit["score"] for hit in hits]),
                     volume_shape=volume.shape, init_xyz=np.asarray(
                         () if init_xyz is None else init_xyz, dtype=np.float32))
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    print(f"Saved initial pose: {path}")


def load_initial_pose(path, volume_shape, reference_shape):
    with np.load(path) as plane:
        if (tuple(plane["volume_shape"]) != tuple(volume_shape)
                or reference_hw(plane["reference_shape"]) != reference_hw(reference_shape)):
            raise ValueError(f"Input dimensions differ from the pose stored in {path}")
        return Pose.from_plane(plane)


def load_initial_coords(path, volume_shape, reference_shape):
    """Expand the stored plane to absolute (H, W, 3) forward-sampling coordinates."""
    h, w = reference_hw(reference_shape)
    plane = load_initial_pose(path, volume_shape, reference_shape).as_plane()
    rows = np.arange(h, dtype=np.float32) - (h - 1) / 2
    cols = np.arange(w, dtype=np.float32) - (w - 1) / 2
    return plane["p"] + rows[:, None, None] * plane["e1"] + cols[None, :, None] * plane["e2"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume_path", required=True)
    parser.add_argument("--reference_path", required=True)
    parser.add_argument("--init_x", type=float)
    parser.add_argument("--init_y", type=float)
    parser.add_argument("--init_z", type=float)
    add_prefilter_arguments(parser)
    args = parser.parse_args()
    volume = np.load(args.volume_path, mmap_mode="c")
    reference = np.load(args.reference_path, mmap_mode="r")
    write_initial_pose(initial_pose_path(args.reference_path, args.normal_sign, args.row_sign), volume, reference,
                       optional_init_xyz(args.init_x, args.init_y, args.init_z, volume.shape[2]),
                       **search_options_from_args(args))


if __name__ == "__main__":
    main()
