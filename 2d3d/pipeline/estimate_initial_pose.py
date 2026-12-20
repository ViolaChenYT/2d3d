"""Estimate a rigid plane using normal-based silhouette matching followed by two local FFT rounds by default."""
from __future__ import annotations
from dataclasses import dataclass, replace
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
ROUGH_ALIGN_DIR = BASE.parent / "inspects"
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

def hemisphere_normals(max_step_deg=10.):
    """Sample polar rings from the pole to the equator with bounded azimuthal arc spacing."""
    if not 0 < max_step_deg <= 90:
        raise ValueError("Normal spacing must be in (0, 90] degrees")
    step = np.deg2rad(max_step_deg)
    rings = np.linspace(0, np.pi / 2, int(np.ceil(90 / max_step_deg)) + 1)
    normals = []
    for polar in rings:
        count = max(1, int(np.ceil(2 * np.pi * np.sin(polar) / step)))
        azimuth = np.arange(count) * (2 * np.pi / count)
        normals.extend(np.column_stack((np.sin(polar) * np.cos(azimuth),
                                        np.sin(polar) * np.sin(azimuth),
                                        np.full(count, np.cos(polar)))))
    return np.asarray(normals)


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

def _prefilter_pool(vol, spacing):
    """All orientations in one search share the same block averages."""
    source = vol.permute(2, 0, 1)[None, None]
    # Complete the final pooling block along each axis so edge voxels participate.
    pad = tuple(value for size in reversed(source.shape[-3:]) for value in (0, -size % spacing))
    if any(pad):
        source = F.pad(source, pad, mode="replicate")
    v = F.avg_pool3d(source, spacing, spacing)
    return v


def resample_volume_for_normal(vol, frame, spacing, *, pooled_volume=None):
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
    v = _prefilter_pool(vol, spacing) if pooled_volume is None else pooled_volume
    pooled = shape.new_tensor([v.shape[3], v.shape[4], v.shape[2]])
    plane = (shape - 1) / 2 + t[:, None, None] * a + t[None, :, None] * b
    stack = vol.new_empty((S, S, S))
    # Bound temporary 3-vector grids while retaining the scalar section stack.
    slab = max(1, 1_000_000 // (S * S))
    for start in range(0, S, slab):
        depths = t[start:start + slab]
        pts = plane[None] + depths[:, None, None, None] * n
        grid = 2 * (pts + 0.5) / (spacing * pooled) - 1
        sampled = F.grid_sample(v, grid[..., [1, 0, 2]][None], padding_mode="border", align_corners=False)[0, 0]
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
    center_offset = ((np.asarray(slice_mask.shape) - 1) / spacing - (np.asarray(small.shape) - 1)) / 2
    cands = []
    pooled = _prefilter_pool(torch.as_tensor(vol_clean).detach().float(), spacing)
    for ni, normal in enumerate(normals): # for each normal
        frame = frame_from_normal(normal)
        # get the stack of parallel slices perpendicular to the normal
        stack = resample_volume_for_normal(vol_clean, frame, spacing, pooled_volume=pooled).cpu().numpy()
        for k, section in enumerate(stack):
            if not (section > thr).any(): continue
            mask = section_mask(section, thr)
            if abs(mask.sum() - slice_area) > area_tol * slice_area: continue
            fit = silhouette_align(small, mask, frame=frame, normal_sign=normal_sign, row_sign=row_sign)
            if fit is None: continue
            c, s = np.cos(fit["theta"]), np.sin(fit["theta"])
            offset = center_offset.copy()
            if fit["mirror"]:
                offset[1] *= -1
            fit["shift"] += np.array([[c, -s], [s, c]]) @ offset
            cands.append(dict(fit, normal_index=ni, k=k,
                              pose6d=pose_from_section(frame, spacing, len(stack), k, fit, vol_clean.shape)))
    kept = []
    for cand in sorted(cands, key=lambda c: c["score"], reverse=True):
        if all(cand["normal_index"] != other["normal_index"] or abs(cand["k"] - other["k"]) > nms_dz for other in kept):
            kept.append(cand)
            if len(kept) == top_k: break
    return kept

# ------------------------------- Stage 2: FFT score in-plane shift -----------------
@dataclass(frozen=True)
class FFTConfig:
    dice_weight: float = 0.25
    min_overlap: float = 0.85
    shift: int = 8
    depth: int = 3
    angle: float = 8.
    levels: int = 2  # Count FFT rounds only. The default schedule is prefilter L0, FFT L1 and L2.
    beam: int = 4
    wide: bool = False
    tilts: tuple = DEFAULT_TILTS
    normal_sign: int = 0
    row_sign: int = 0
    diagonal: bool = False
    fine_shift: int = 4
    num_angles: int = 5
    peaks_per_query: int = 3
    nms_radius: int = 2

    def __post_init__(self):
        if not (0 <= self.dice_weight <= 1 and 0 < self.min_overlap <= 1):
            raise ValueError("Invalid Dice weight or minimum overlap")
        if min(self.shift, self.depth, self.fine_shift, self.nms_radius) < 0 or not 0 <= self.angle <= 90:
            raise ValueError("Invalid FFT search window")
        if min(self.num_angles, self.peaks_per_query, self.levels, self.beam) < 1:
            raise ValueError("FFT counts must be positive")


DEFAULT_FFT = FFTConfig()


def fft_pad_shape(vol_hw, slice_hw):
    """FFT-friendly dimensions for linear, non-circular correlation."""
    from scipy.fft import next_fast_len
    return tuple(next_fast_len(a+b-1,real=True) for a,b in zip(vol_hw,slice_hw))


def precompute_volume_ffts(descriptors, support, tissue, fft_shape):
    def fft(x):
        return torch.fft.rfft2(x.float(), s=fft_shape)

    desc = descriptors * support[:, None]
    return dict(
        desc_fft=fft(desc),
        energy_fft=fft(desc.square().sum(dim=1)),
        tissue_fft=fft(tissue),
        support_fft=fft(support),
        tissue_area=tissue.sum((-2, -1)),
    )


def fft_scores(cache, desc, query_mask, fft_shape, cfg):
    """Return similarity indexed by (depth, row offset, column offset)."""
    size = 2 * cfg.shift + 1

    def corr(product):
        # Each result is the top-left position of the Xenium query in the CT slab.
        return torch.fft.irfft2(product, s=fft_shape)[..., :size, :size]

    mask = query_mask.float()
    area = mask.sum()
    if not area:
        raise ValueError("Empty FFT query mask")
    mask_fft = torch.fft.rfft2(mask, s=fft_shape).conj()
    query_fft = torch.fft.rfft2(desc * mask, s=fft_shape).conj()

    # Masked MIND SSD = query energy - 2 <CT, query> + CT energy.
    query_energy = (desc.square() * mask).sum()
    cross_term = corr((cache["desc_fft"] * query_fft).sum(dim=1))
    volume_energy = corr(cache["energy_fft"] * mask_fft)
    ssd = query_energy - 2 * cross_term + volume_energy
    mind_score = (1 - ssd / (area * desc.shape[0])).clamp(0, 1)

    # Binary pixel counts are integral. Round away FFT noise at the cutoff.
    intersection = corr(cache["tissue_fft"] * mask_fft).round().clamp_min(0)
    dice_score = 2 * intersection / (area + cache["tissue_area"][:, None, None])
    score = (1 - cfg.dice_weight) * mind_score + cfg.dice_weight * dice_score

    # Support counts all in-bounds pixels, including background.
    valid_area = corr(cache["support_fft"] * mask_fft).round().clamp_min(0)
    return score.masked_fill(valid_area < cfg.min_overlap * area, -torch.inf)


def peaks_from_scores(scores, top_n, window=None, *, radius=2):
    """Return separated (depth, row, col, score) peaks in descending order."""
    start = (0, 0, 0)
    if window is not None:
        depth, row, col, depth_radius, shift_radius = window
        center = (depth, row, col)
        radii = (depth_radius, shift_radius, shift_radius)
        start = tuple(max(0, x - r) for x, r in zip(center, radii))
        stop = tuple(max(0, x + r + 1) for x, r in zip(center, radii))
        scores = scores[tuple(map(slice, start, stop))]
    if not scores.numel() or top_n <= 0:
        return []

    maxima = F.max_pool3d(scores[None, None], 2 * radius + 1, stride=1, padding=radius)[0, 0]
    indices = torch.nonzero(torch.isfinite(scores) & (scores == maxima))
    values = scores[tuple(indices.T)]
    peaks = []
    for idx in values.argsort(descending=True, stable=True).tolist():
        point = tuple(x + offset for x, offset in zip(indices[idx].tolist(), start))
        # Adjacent equal maxima can survive pooling on a plateau.
        if any(max(abs(x - y) for x, y in zip(point, peak)) <= radius for peak in peaks):
            continue
        peaks.append((*point, float(values[idx])))
        if len(peaks) == top_n:
            break
    return peaks


def _query_rotations(angles, flips):
    rotations = [Rotation.from_euler("z", angle, degrees=True).as_matrix() for angle in angles]
    if flips:
        rotations = [r @ np.diag([a, b, a * b]) for r in rotations
                     for a in (1, -1) for b in (1, -1)]
    return rotations


def _fft_queries(image, mask, stride, angles, flips=False):
    """Rotate about the reference center on a canvas shared by all angles."""
    from MIND import mind_descriptor_2d_multichannel

    center = (np.array(mask.shape) - 1) / 2
    rotations = _query_rotations(angles, flips)
    extents = [abs(r[:2, :2]) @ center for r in rotations]
    half = np.ceil(np.max(extents, axis=0) / stride).astype(int)
    shape = tuple(2 * half + 1)
    blurred = ndimage.gaussian_filter(image.astype("f"), .4 * stride)
    for rotation in rotations:
        matrix = stride * rotation[:2, :2].T
        offset = center - matrix @ half

        def warp(x, order):
            return torch.from_numpy(affine_transform(
                x, matrix, offset=offset, output_shape=shape, order=order))

        query_mask = warp(mask, 0)
        if query_mask.any():
            descriptors = mind_descriptor_2d_multichannel(warp(blurred, 1))[0]
            yield rotation, descriptors, query_mask


def _fft_slab(pooled, original_shape, stride, center, frame, slab_shape, depth_radius, threshold):
    """Sample parallel planes along the frame normal in original voxel units."""
    from MIND import mind_descriptor_2d_multichannel

    origin = plane_coords(slab_shape, center, stride * frame)
    planes, support, tissue = [], [], []
    for depth in range(-depth_radius, depth_radius + 1):
        xyz = origin + depth * stride * frame[:, 2]
        valid = ((xyz >= 0) & (xyz <= np.asarray(original_shape) - 1)).all(axis=-1)
        # Pooled voxel i is centered at (i + .5) * stride - .5.
        coords = np.moveaxis((xyz + .5) / stride - .5, -1, 0)
        image = map_coordinates(pooled, coords, order=1, mode="nearest")
        image[~valid] = 0
        planes.append(image)
        support.append(valid)
        tissue.append(section_mask(image, threshold) & valid)

    images = torch.from_numpy(np.stack(planes))[:, None]
    descriptors = mind_descriptor_2d_multichannel(images)
    return descriptors, torch.from_numpy(np.stack(support)), torch.from_numpy(np.stack(tissue))


def _distinct_poses(hits, limit, distance, degrees):
    kept = []
    for hit in sorted(hits,key=lambda h:-h['score']):
        p = Pose.from_6dof(hit['pose6d'])
        if all(np.linalg.norm(p.center-q.center)>distance or
               np.rad2deg((q.rotation.inv()*p.rotation).magnitude())>degrees for _,q in kept):
            kept.append((hit,p))
            if len(kept)==limit:
                break
    return [h for h,_ in kept]


def _peak_to_pose(peak, seed: Pose, frame, axes, stride, shift_radius, depth_radius):
    """Convert a score-map index to the original volume's (row, col, depth) coordinates."""
    depth, row, col, _ = peak
    local_shift = np.array([row - shift_radius, col - shift_radius, depth - depth_radius])
    # Translation follows the slab frame. Only orientation includes the query rotation.
    center = seed.center + stride * (frame @ local_shift)
    return Pose(center, Rotation.from_matrix(axes))


def _peak_iou(peak, tissue, tissue_area, query_mask):
    depth, row, col, _ = peak
    height, width = query_mask.shape
    patch = tissue[depth, row:row + height, col:col + width]
    intersection = (patch & query_mask).sum().item()
    union = query_mask.sum().item() + tissue_area[depth].item() - intersection
    return intersection / union


def _search_level(volume, threshold, queries, seeds, stride, tilts, cfg):
    pooled = F.avg_pool3d(torch.as_tensor(volume, dtype=torch.float32)[None, None],
                          stride, stride, ceil_mode=True)[0, 0].numpy()
    query_shape = queries[0][-1].shape
    slab_shape = tuple(size + 2 * cfg.shift for size in query_shape)
    if cfg.wide:
        # Only valid results are read, so cyclic wrap cannot affect this crop.
        from scipy.fft import next_fast_len
        fft_shape = tuple(next_fast_len(size, real=True) for size in slab_shape)
    else:
        fft_shape = fft_pad_shape(slab_shape, query_shape)

    hits = []
    for parent, seed in enumerate(seeds, 1):
        pose = Pose.from_6dof(seed["pose6d"])
        for tilt in tilts:
            frame = (pose.rotation * Rotation.from_euler("xy", tilt, degrees=True)).as_matrix()
            depth_radius = cfg.depth
            if cfg.wide:
                # Project the volume half-extents onto the normal to cover all depths.
                depth_radius = int(np.ceil(abs(frame[:, 2]) @ pose.center / stride))
            descriptors, support, tissue = _fft_slab(pooled, volume.shape, stride, pose.center, frame, slab_shape, depth_radius, threshold)
            cache = precompute_volume_ffts(descriptors, support, tissue, fft_shape)
            for rotation, desc, query_mask in queries:
                axes = frame @ rotation
                if not orientation_matches(axes[2, 2], axes[0, 0], cfg.normal_sign, cfg.row_sign): continue
                scores = fft_scores(cache, desc, query_mask, fft_shape, cfg)
                for peak in peaks_from_scores(scores, cfg.peaks_per_query, radius=cfg.nms_radius):
                    candidate = _peak_to_pose(peak, pose, frame, axes, stride, cfg.shift, depth_radius)
                    iou = _peak_iou(peak, tissue, cache["tissue_area"], query_mask)
                    hits.append(dict(score=peak[3], iou=iou, seed_rank=seed["seed_rank"], parent_rank=parent, pose6d=candidate.as_6dof()))
    return hits


@torch.no_grad()
def fft_search(vol_clean, thr, slice_img, slice_mask, cands, spacing, cfg, *,
               level_start=None, layer_weights=None, trace=None):
    """Refine prefilter with additional tilts, translation and in-plane shifts using FFT .
    by default, layer 1 does a coarser grain search, and layer 2 refines it
    """
    if level_start is None:
        level_start = 0 if cfg.wide else 1
    if level_start < 0 or (level_start and (cfg.wide or not cands)):
        raise ValueError("Starting at a finer level requires a seeded search")
    if layer_weights is None:
        layer_weights = (cfg.dice_weight,) * cfg.levels
    if len(layer_weights) != cfg.levels or not all(0 <= w <= 1 for w in layer_weights):
        raise ValueError("Provide one Dice weight in [0,1] per FFT pass")

    volume = np.asarray(vol_clean)
    mask = np.asarray(slice_mask, dtype=bool)
    image = np.asarray(slice_img)
    if image.ndim == 3:
        image = image.mean(0)

    if cfg.wide: # coarse grid FFT with no prefilter candidates
        center = (np.asarray(volume.shape) - 1) / 2
        seeds = [dict(pose6d=Pose(center, Rotation.identity()).as_6dof(), seed_rank=0)]
    else:
        seeds = [dict(candidate, seed_rank=i) for i, candidate in enumerate(cands, 1)]

    for level, weight in enumerate(layer_weights, start=level_start):
        stride = max(1, round(spacing / 2**level))
        angle = cfg.angle / 2**level
        wide = cfg.wide and level == 0
        shift = min(cfg.shift, cfg.fine_shift) if level else cfg.shift

        tilts = [(0, 0)]
        if wide: 
            knots = np.unique(cfg.tilts)
            grid = np.r_[knots, (knots[1:] + knots[:-1]) / 2]
            tilts = [(x, y) for x in grid for y in grid]
        elif level and angle:
            tilts.extend([(angle, 0), (-angle, 0), (0, angle), (0, -angle)])
            if cfg.diagonal: # combined 2D tilt direction
                tilts.extend((x, y) for x in (-angle, angle) for y in (-angle, angle))

        angles = np.linspace(-angle, angle, cfg.num_angles) if angle and cfg.num_angles > 1 else [0.]
        queries = list(_fft_queries(image, mask, stride, angles, wide))
        if not queries:
            raise ValueError("Reference mask vanished at FFT resolution")

        level_cfg = replace(cfg, dice_weight=weight, wide=wide, shift=shift)
        # search through each level
        hits = _search_level(volume, thr, queries, seeds, stride, tilts, level_cfg)
        seeds = _distinct_poses(hits, cfg.beam, 2 * stride, angle / 2 + 1e-6)
        if not seeds:
            raise ValueError("No FFT candidate passed the support and orientation checks")
        if trace is not None:
            trace.append(dict(level=level, stride=stride, dice_weight=weight, hits=seeds))
    return seeds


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
                            top_k=DEFAULT_TOP_K, normal_sign=0, row_sign=0, fft=DEFAULT_FFT, normals=None):
    """Rank silhouette fits over plane normals, then refine with two local FFT rounds.

    By default the tilt grid supplies the normals. Pass normals explicitly to
    change the sampling, fft=None for silhouettes alone, or FFTConfig(wide=True)
    to replace the normal prefilter with a global first FFT round.
    """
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
    if spacing < 1 or int(spacing) != spacing:
        raise ValueError("Expected a positive integer grid spacing")
    hits = []
    if not (fft and fft.wide):
        # Level 0 selects candidate planes by silhouette IoU across normals and depths.
        if normals is None:
            normals = [Rotation.from_euler("xy", (rx, ry), degrees=True).as_matrix()[:, 2]
                       for rx in tilts for ry in tilts]
        hits = prefilter(volume, threshold, reference_mask, spacing, normals,
                         area_tol=area_tol, top_k=top_k, normal_sign=normal_sign, row_sign=row_sign)
        if not hits:
            raise ValueError("Prefilter found no matching sections; check the mask, threshold, spacing and area tolerance")
    if fft is not None:
        # Levels 1 and 2 refine these seeds at half and quarter spacing, both with local tilts.
        return fft_search(volume,threshold,target,reference_mask,hits,spacing,
                          replace(fft,normal_sign=normal_sign,row_sign=row_sign,tilts=tuple(tilts)))
    return hits


def estimate_initial_pose(volume, target, init_xyz=None, **search_options):
    """Return the top pose under the selected search score. The optional nominal origin does not restrict the search."""
    return initial_pose_candidates(volume, target, **search_options)[0]["pose6d"]


def add_orientation_arguments(parser):
    parser.add_argument("--normal_sign", type=int, choices=(-1, 0, 1), default=0,
                        help="Required sign of the oriented normal along volume depth (0: either)")
    parser.add_argument("--row_sign", type=int, choices=(-1, 0, 1), default=0,
                        help="Required sign of reference row direction along volume rows (0: either)")


def add_prefilter_arguments(parser):
    add_orientation_arguments(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fft", action="store_true", default=True,
                      help="Default schedule: normal prefilter at level 0, local FFT at levels 1 and 2")
    mode.add_argument("--no-fft", dest="fft", action="store_false",
                      help="Stop after normal-based silhouette matching")
    mode.add_argument("--fft_wide", action="store_true",
                      help="Skip silhouette matching and search all depths in the first FFT round")
    parser.add_argument("--fft_diagonal",action="store_true",help="Also test four paired local tilts at levels 1 and above")
    for name in ("dice_weight", "min_overlap", "shift", "depth", "angle", "levels", "beam",
                 "fine_shift", "num_angles", "peaks_per_query", "nms_radius"):
        default = getattr(FFTConfig,name)
        help_text = "Number of FFT rounds, excluding the normal prefilter (default %(default)s)" if name == "levels" else None
        parser.add_argument("--fft_"+name, type=type(default), default=default, help=help_text)
    parser.add_argument("--prefilter_spacing", type=int, help="Grid stride in voxels (default: automatic)")
    parser.add_argument("--prefilter_threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--prefilter_tilts", nargs="+", type=float, default=DEFAULT_TILTS,
                        help="Tilt angles in degrees sampled on each of the row and column axes")
    parser.add_argument("--prefilter_area_tol", type=float, default=DEFAULT_AREA_TOL)
    parser.add_argument("--prefilter_top_k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--reference_mask_path", help="Optional prepared (H,W) binary mask .npy")


def fft_options(args):
    if args.fft or args.fft_wide:
        return FFTConfig(**{k[4:]:v for k,v in vars(args).items() if k.startswith("fft_")})
    return None


def search_options_from_args(args):
    mask = (np.load(args.reference_mask_path) if args.reference_mask_path
            else prepared_reference_mask(args.reference_path))
    fft = fft_options(args)
    return dict(fft=fft,reference_mask=mask, threshold=args.prefilter_threshold, spacing=args.prefilter_spacing,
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


def initial_pose_path(reference_path, normal_sign=0, row_sign=0, fft=DEFAULT_FFT):
    suffix = f"_normal{normal_sign}_row{row_sign}" if normal_sign or row_sign else ""
    if fft:
        suffix += "_fft"
        if isinstance(fft, FFTConfig) and fft.wide:
            suffix += "_mind" if fft.dice_weight == 0 else "_wide"
        if isinstance(fft, FFTConfig):
            # Avoid reusing legacy FFT poses computed with a different number of rounds.
            suffix += f"_levels{fft.levels}"
    return DATA_DIR / f"{Path(reference_path).stem}{suffix}_initial_pose.npz"


def write_initial_pose(path, volume, reference, init_xyz=None, **search_options):
    if volume.ndim != 3:
        raise ValueError("Expected a (rows, cols, depths) volume")
    reference_hw(reference.shape)
    hits = initial_pose_candidates(volume, reference, **search_options)
    pose = hits[0]["pose6d"]
    extra = {}
    cfg = search_options.get("fft", DEFAULT_FFT)
    if cfg is not None:
        extra = dict(fft_diagonal=cfg.diagonal,tilts=search_options.get("tilts", DEFAULT_TILTS),fft_wide=cfg.wide,fft_dice_weight=cfg.dice_weight,fft_min_overlap=cfg.min_overlap,
                     fft_levels=cfg.levels,fft_beam=cfg.beam,fft_angle=cfg.angle,
                     fft_shift=cfg.shift,fft_depth=cfg.depth,
                     fft_fine_shift=cfg.fine_shift, fft_num_angles=cfg.num_angles,
                     fft_peaks_per_query=cfg.peaks_per_query, fft_nms_radius=cfg.nms_radius,
                     candidate_fft_scores=np.array([h["score"] for h in hits]),
                     seed_ranks=np.array([h["seed_rank"] for h in hits]))
    method = "FFT" if extra else "silhouette"
    print(f"Selected rank 1 of {len(hits)} {method} candidates, score={hits[0]['score']:.4f}")
    plane = pose6d_to_plane(pose)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            np.savez(tmp, **plane, pose6d=pose, reference_shape=reference.shape,
                     candidate_poses=np.stack([hit["pose6d"] for hit in hits]),
                     candidate_ious=np.array([hit.get("iou",hit["score"]) for hit in hits]), **extra,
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
    write_initial_pose(initial_pose_path(args.reference_path, args.normal_sign, args.row_sign, fft_options(args)), volume, reference,
                       optional_init_xyz(args.init_x, args.init_y, args.init_z, volume.shape[2]),
                       **search_options_from_args(args))


if __name__ == "__main__":
    main()
