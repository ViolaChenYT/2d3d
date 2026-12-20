#!/usr/bin/env python3
"""Roughly align downsampled Xenium average images to a volume z-slice. modified from Dr Hongyu Zheng
    Original mask alignment was between microCT silhouette and Xenium mask (without filling internal holes)
"""

from __future__ import annotations

import argparse
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import tifffile

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VOLUME_PATH = BASE_DIR.parents[1] / "3d_bee_brains" / "Z1224-18TF_Segmentation-Interpolated.tif"
DEFAULT_XENIUM_DATA_DIR = BASE_DIR / "data"
DEFAULT_OUTPUT_DATA_DIR = BASE_DIR / "data"
DEFAULT_FIGURE_DIR = BASE_DIR / "figure"
DEFAULT_Z_INDEX = 500
DEFAULT_VOLUME_CHANNEL = 0
DEFAULT_LABEL_GLOB = "*-avg.npy"
DEFAULT_MASK_THUMB_MAX_SIDE = 900
DEFAULT_OUTPUT_PREFIX = "rough_align"

REFERENCE_RE = re.compile(r"(?P<sample_id>\d+)-(?P<label>\d+[AB])-(?P<reference>avg|ch\d+)\.npy$")


@dataclass(frozen=True)
class ImageMoments:
    centroid_xy: object
    axes: object
    scales: object
    mask_area: int
    bbox_rc: tuple[int, int, int, int]


def parse_sort_key(path: Path) -> tuple[str, int, str, str]:
    match = REFERENCE_RE.fullmatch(path.name)
    if not match:
        return ("unknown", 9999, path.name, path.name)
    label_match = re.fullmatch(r"(?P<num>\d+)(?P<side>[AB])", match.group("label"))
    if not label_match:
        return (match.group("sample_id"), 9999, match.group("label"), path.name)
    return (
        match.group("sample_id"),
        int(label_match.group("num")),
        label_match.group("side"),
        path.name,
    )


def reference_stem(path: Path) -> str:
    match = REFERENCE_RE.fullmatch(path.name)
    if match:
        return path.name[: -len(".npy")]
    return path.stem


def reference_label(path: Path) -> str:
    match = REFERENCE_RE.fullmatch(path.name)
    if match:
        return match.group("label")
    return path.name.removesuffix(".npy").split("-", 1)[-1]


def get_pyplot():
    ensure_matplotlib_config()

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    return plt


def ensure_matplotlib_config() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        mpl_config_dir = Path("/tmp") / f"matplotlib-{os.getuid()}"
        mpl_config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)


def load_volume_slice(path: Path, z_index: int, channel: int):
    volume = tifffile.memmap(path, mode="r")
    if volume.ndim != 4:
        raise ValueError(f"Expected ZCYX TIFF volume, got shape {volume.shape}")
    if not (0 <= z_index < volume.shape[0]):
        raise ValueError(f"z_index={z_index} is out of range for volume shape {volume.shape}")
    if not (0 <= channel < volume.shape[1]):
        raise ValueError(f"channel={channel} is out of range for volume shape {volume.shape}")
    return np.asarray(volume[z_index, channel], dtype=np.float32)


def robust_unit(image):
    image = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(image)
    if not finite.any():
        return np.zeros(image.shape, dtype=np.float32)
    values = image[finite]
    low, high = np.percentile(values, [1.0, 99.5])
    if high <= low:
        low = float(values.min())
        high = float(values.max())
    if high <= low:
        return np.zeros(image.shape, dtype=np.float32)
    return np.clip((image - low) / (high - low), 0.0, 1.0).astype(np.float32, copy=False)


def zscore_nonzero(image, mask=None):
    image = np.asarray(image, dtype=np.float32)
    if mask is None:
        mask = image > 0
    values = image[mask]
    if values.size == 0:
        return image * 0.0
    mean = float(values.mean())
    std = float(values.std())
    if std <= 1e-6:
        return image * 0.0
    return ((image - mean) / std).astype(np.float32, copy=False)


def thumbnail_stride(shape: tuple[int, int], max_side: int) -> int:
    if max_side <= 0:
        return 1
    return max(1, math.ceil(max(shape) / max_side))


def make_largest_mask(image, max_side: int, largest_only: bool = True, xenium: bool = False, xe_sigma: float = 8.0):
    import numpy as np
    from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter
    from skimage.filters import threshold_otsu
    from skimage.measure import label, regionprops
    from skimage.transform import resize
    from skimage.measure import block_reduce

    stride = thumbnail_stride(image.shape, max_side)
    if xenium: # allow xenium also to be a silhouette for better alignment
        raw = block_reduce(image, block_size=stride, func=np.max) # image[::stride, ::stride] # max pooling vs. downsampling
        scanned = raw > 0.0
        smooth = gaussian_filter(np.log1p(np.maximum(raw, 0.0)), sigma=xe_sigma)
        thumb_mask = (smooth > threshold_otsu(smooth[scanned])) & scanned
    else:
        thumb = robust_unit(image[::stride, ::stride])
        smooth = gaussian_filter(thumb, sigma=2.0)
        threshold = max(float(threshold_otsu(smooth)) * 0.75, float(np.percentile(smooth, 62.5)))
        thumb_mask = smooth > threshold

    thumb_mask = binary_closing(thumb_mask, iterations=2)
    thumb_mask = binary_fill_holes(thumb_mask)

    labels = label(thumb_mask)
    props = sorted(regionprops(labels), key=lambda prop: prop.area, reverse=True)
    if not props:
        raise ValueError("Could not detect a tissue mask")
    if largest_only: keep_labels = [props[0].label] 
    # keeping only the largest component on microCT to make sure base is removed
    else:
        max_area = props[0].area
        min_area = max(64, 0.025 * max_area)
        keep_labels = [prop.label for prop in props if prop.area >= min_area]
    largest = np.isin(labels, keep_labels)
    if stride == 1:
        full_mask = largest
    else:
        full_mask = resize(
            largest.astype(float),
            image.shape,
            order=0,
            preserve_range=True,
            anti_aliasing=False,
        ) > 0.5
    if not full_mask.any():
        raise ValueError("Could not recover a full-resolution tissue mask")
    return full_mask


def mask_moments(mask) -> ImageMoments:
    import numpy as np

    coords_rc = np.column_stack(np.nonzero(mask)).astype(np.float64)
    coords_xy = coords_rc[:, ::-1]
    centroid_xy = coords_xy.mean(axis=0)
    centered = coords_xy - centroid_xy[None, :]
    covariance = centered.T @ centered / max(len(centered) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(covariance)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 1] *= -1.0

    scales = np.sqrt(np.maximum(eigvals, 1e-6))
    row_min, col_min = coords_rc.min(axis=0).astype(int)
    row_max, col_max = (coords_rc.max(axis=0) + 1).astype(int)
    bbox = (int(row_min), int(col_min), int(row_max), int(col_max))
    return ImageMoments(
        centroid_xy=centroid_xy,
        axes=eigvecs,
        scales=scales,
        mask_area=int(len(coords_rc)),
        bbox_rc=bbox,
    )


def affine_from_moments(moving: ImageMoments, fixed: ImageMoments, flip_x: float, flip_y: float, scale: float):
    signs = np.diag([flip_x, flip_y])
    axis_scale = np.diag(fixed.scales / moving.scales) * float(scale)
    linear = fixed.axes @ axis_scale @ signs @ moving.axes.T
    offset = fixed.centroid_xy - linear @ moving.centroid_xy
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :2] = linear
    matrix[:2, 2] = offset
    return matrix


def warp_to_fixed(image, matrix, fixed_shape, order=1, cval=0.0):
    from skimage.transform import AffineTransform, warp

    transform = AffineTransform(matrix=matrix)
    return warp(
        image,
        inverse_map=transform.inverse,
        output_shape=fixed_shape,
        order=order,
        mode="constant",
        cval=cval,
        preserve_range=True,
    ).astype("float32")


def evaluate_candidate(fixed_norm, fixed_mask, moving_norm, moving_mask, matrix):
    warped_mask = warp_to_fixed(moving_mask.astype("float32"), matrix, fixed_norm.shape, order=0) > 0.5
    union = fixed_mask | warped_mask
    if union.sum() == 0:
        return -np.inf

    intersection = fixed_mask & warped_mask
    iou = float(intersection.sum() / union.sum())
    warped = warp_to_fixed(moving_norm, matrix, fixed_norm.shape, order=1)
    score_mask = intersection if intersection.sum() > 100 else union
    fixed_vals = fixed_norm[score_mask]
    warped_vals = warped[score_mask]
    if fixed_vals.size < 2 or warped_vals.std() <= 1e-6 or fixed_vals.std() <= 1e-6:
        corr = 0.0
    else:
        corr = float(np.corrcoef(fixed_vals, warped_vals)[0, 1])
    return iou + 0.05 * corr


def estimate_affine(fixed_image, moving_image, mask_max_side: int):
    fixed_norm = robust_unit(fixed_image)
    moving_norm = robust_unit(moving_image)
    fixed_mask = make_largest_mask(fixed_image, mask_max_side, largest_only=True)
    moving_mask = make_largest_mask(moving_image, mask_max_side, xenium=True)
    fixed_moments = mask_moments(fixed_mask)
    moving_moments = mask_moments(moving_mask)

    candidates = []
    for flip_x in (-1.0, 1.0):
        for flip_y in (-1.0, 1.0):
            for scale in (0.85, 0.925, 1.0, 1.075, 1.15):
                matrix = affine_from_moments(moving_moments, fixed_moments, flip_x, flip_y, scale)
                score = evaluate_candidate(fixed_norm, fixed_mask, moving_norm, moving_mask, matrix)
                candidates.append((score, matrix, flip_x, flip_y, scale))
    candidates.sort(key=lambda item: item[0], reverse=True)
    score, matrix, flip_x, flip_y, scale = candidates[0]
    return {
        "matrix": matrix,
        "score": float(score),
        "flip_x": float(flip_x),
        "flip_y": float(flip_y),
        "scale_multiplier": float(scale),
        "fixed_mask": fixed_mask,
        "moving_mask": moving_mask,
        "fixed_moments": fixed_moments,
        "moving_moments": moving_moments,
    }


def save_diagnostic_figure(path: Path, fixed, moving, aligned, fixed_mask, moving_mask, aligned_mask, title: str):
    plt = get_pyplot()

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    panels = [
        (fixed, "volume z=500"),
        (moving, "xenium reference"),
        (aligned, "aligned xenium"),
        (fixed_mask, "volume mask"),
        (moving_mask, "xenium mask"),
        (aligned_mask, "aligned mask"),
    ]
    for ax, (image, panel_title) in zip(axes.ravel(), panels):
        ax.imshow(robust_unit(image), cmap="gray", interpolation="nearest")
        ax.set_title(panel_title, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)

def gaussian_smooth(img, sigma: float = 1.5):
    from scipy.ndimage import gaussian_filter
    if sigma <= 0.0: return img
    else: # apply a gaussian filter
        return gaussian_filter(img, sigma=sigma).astype(np.float32, copy=False)

def prepare_moving_image(moving, epsilon=0.006):
    """Smooth the native Xenium intensity image and suppress low background."""
    smoothed = gaussian_smooth(np.asarray(moving, dtype=np.float32))
    smoothed[smoothed < epsilon] = 0.0
    return smoothed


def process_one(path: Path, fixed, fixed_zscore,args, epsilon=0.006):
    smoothed = prepare_moving_image(np.load(path, mmap_mode="r"), epsilon)
    result = estimate_affine(fixed, smoothed, args.mask_thumb_max_side)
    aligned = warp_to_fixed(zscore_nonzero(smoothed), result["matrix"], fixed.shape, order=1)
    aligned_mask = warp_to_fixed(
        result["moving_mask"].astype("float32"),
        result["matrix"],
        fixed.shape,
        order=0,
    ) > 0.5

    stem = reference_stem(path)
    aligned_path = args.output_data_dir / f"{stem}-rough-aligned-z{args.z_index}.npy"
    matrix_path = args.output_data_dir / f"{stem}-rough-affine-z{args.z_index}.npz"
    fig_path = args.figure_dir / f"{DEFAULT_OUTPUT_PREFIX}_{stem}_z{args.z_index}.png"

    np.save(aligned_path, aligned.astype(np.float32))
    np.savez(
        matrix_path,
        moving_to_fixed_affine=result["matrix"].astype(np.float32),
        score=np.float32(result["score"]),
        flip_x=np.float32(result["flip_x"]),
        flip_y=np.float32(result["flip_y"]),
        scale_multiplier=np.float32(result["scale_multiplier"]),
        z_index=np.int32(args.z_index),
        volume_channel=np.int32(args.volume_channel),
        fixed_shape=np.asarray(fixed.shape, dtype=np.int32),
        moving_shape=np.asarray(smoothed.shape, dtype=np.int32),
        fixed_centroid_xy=np.asarray(result["fixed_moments"].centroid_xy, dtype=np.float32),
        moving_centroid_xy=np.asarray(result["moving_moments"].centroid_xy, dtype=np.float32),
        fixed_scales=np.asarray(result["fixed_moments"].scales, dtype=np.float32),
        moving_scales=np.asarray(result["moving_moments"].scales, dtype=np.float32),
    )
    save_diagnostic_figure(
        path=fig_path,
        fixed=fixed_zscore,
        moving=zscore_nonzero(smoothed),
        aligned=aligned,
        fixed_mask=result["fixed_mask"],
        moving_mask=result["moving_mask"],
        aligned_mask=aligned_mask,
        title=f"{stem} rough affine score={result['score']:.4f}",
    )
    print(
        f"{stem}\tscore={result['score']:.4f}\taligned={aligned_path}\taffine={matrix_path}\tfigure={fig_path}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate a rough 2D affine transform from downsampled Xenium average "
            "images to one volume z-slice, assuming all slices roughly correspond "
            "to z=500 before later precise 3D alignment."
        )
    )
    parser.add_argument("--volume-path", type=Path, default=DEFAULT_VOLUME_PATH)
    parser.add_argument("--xenium-data-dir", type=Path, default=DEFAULT_XENIUM_DATA_DIR)
    parser.add_argument("--output-data-dir", type=Path, default=DEFAULT_OUTPUT_DATA_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--z-index", type=int, default=DEFAULT_Z_INDEX)
    parser.add_argument("--volume-channel", type=int, default=DEFAULT_VOLUME_CHANNEL)
    parser.add_argument("--label-glob", default=DEFAULT_LABEL_GLOB)
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--mask-thumb-max-side", type=int, default=DEFAULT_MASK_THUMB_MAX_SIDE)
    return parser.parse_args()


def main() -> None:
    ensure_matplotlib_config()
    args = parse_args()
    args.output_data_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(args.xenium_data_dir.glob(args.label_glob), key=parse_sort_key)
    if args.labels is not None:
        allowed = set(args.labels)
        paths = [path for path in paths if reference_label(path) in allowed]
    if not paths:
        raise SystemExit(f"No Xenium average files matched {args.label_glob!r} in {args.xenium_data_dir}")

    fixed = load_volume_slice(args.volume_path, args.z_index, args.volume_channel)
    fixed_zscore = zscore_nonzero(fixed)
    print(
        f"fixed_shape={fixed.shape}\tz_index={args.z_index}\tvolume_channel={args.volume_channel}\t"
        f"n_xenium={len(paths)}",
        flush=True,
    )
    for path in paths:
        process_one(path, fixed=fixed, fixed_zscore=fixed_zscore, args=args)


if __name__ == "__main__":
    main()
