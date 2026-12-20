#!/usr/bin/env python3
"""Prepare cropped/downsampled 0415 train inputs for one rough-aligned Xenium slice. by Dr Hongyu Zheng"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import re, sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rough_align_xenium_to_volume as ra  

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR.parent / "pipeline"
DEFAULT_VOLUME_PATH = BASE_DIR.parents[1] / "3d_bee_brains" / "Z1224-18TF_Segmentation-Interpolated.tif"
DEFAULT_REFERENCE_PATH = BASE_DIR / "data" / "0040243-3B-avg-rough-aligned-z500.npy"
DEFAULT_OUTPUT_NAME = "xenium_0040243_3B"
DEFAULT_Z_INDEX = 500
DEFAULT_VOLUME_CHANNEL = 0
DEFAULT_Z_START = 400
DEFAULT_Z_STOP = 700
DEFAULT_Y_START = 100
DEFAULT_Y_STOP = 1000
DEFAULT_X_START = 250
DEFAULT_X_STOP = 750
DEFAULT_DOWNSCALE = 1

if "MPLCONFIGDIR" not in os.environ:
    mpl_config_dir = Path("/tmp") / f"matplotlib-{os.getuid()}"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)


def crop_to_factor(start: int, stop: int, factor: int) -> tuple[int, int]:
    length = stop - start
    trimmed = (length // factor) * factor
    return start, start + trimmed


def block_mean_2d(image: np.ndarray, factor: int) -> np.ndarray:
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected an (H,W) or (C,H,W) reference, got {image.shape}")
    h, w = (size // factor * factor for size in image.shape[-2:])
    cropped = image[..., :h, :w]
    blocks = cropped.reshape(*image.shape[:-2], h // factor, factor, w // factor, factor)
    return blocks.mean(axis=(-3, -1)).astype(np.float32)


def block_mean_3d(volume: np.ndarray, factor: int) -> np.ndarray:
    h = (volume.shape[0] // factor) * factor
    w = (volume.shape[1] // factor) * factor
    d = (volume.shape[2] // factor) * factor
    cropped = volume[:h, :w, :d]
    return cropped.reshape(
        h // factor,
        factor,
        w // factor,
        factor,
        d // factor,
        factor,
    ).mean(axis=(1, 3, 5)).astype(np.float32)


def load_volume_crop(path: Path, channel: int, row_slice: slice, col_slice: slice, z_slice: slice) -> np.ndarray:
    import tifffile

    volume = tifffile.memmap(path, mode="r")
    if volume.ndim != 4:
        raise ValueError(f"Expected ZCYX TIFF volume, got shape {volume.shape}")
    crop_zcyx = np.asarray(volume[z_slice, channel, row_slice, col_slice], dtype=np.float32)
    return np.moveaxis(crop_zcyx, 0, -1)

AVG_ALIGNED_RE = re.compile(r"(?P<sample>.+)-avg-rough-aligned-z(?P<z>\d+)")


def select_reference_channels(aligned_path: Path, channels: str) -> tuple[np.ndarray, list[int]]:
    """Return the rough-aligned reference for one channel mode.

    avg : the existing channel-mean image, unchanged (H, W).
    N   : native channel N warped with the avg affine (H, W).
    all : nonzero native channels in index order, followed by the aligned avg image.
    """
    if channels == "avg":
        return np.load(aligned_path).astype(np.float32), []
    match = AVG_ALIGNED_RE.fullmatch(aligned_path.stem)
    if not match:
        raise ValueError(f"--channels {channels} needs a '<sample>-avg-rough-aligned-z<Z>.npy' "
                         f"reference to borrow its affine, got {aligned_path.name}")
    data_dir, sample = aligned_path.parent, match["sample"]
    stack = np.load(data_dir / f"{sample}.npy", mmap_mode="r")
    with np.load(data_dir / f"{sample}-avg-rough-affine-z{match['z']}.npz") as transform:
        matrix = transform["moving_to_fixed_affine"]
        fixed_shape = tuple(int(s) for s in transform["fixed_shape"])

    if channels == "all":
        indices = [c for c in range(stack.shape[0]) if np.any(stack[c])]
    else:
        indices = [int(channels)]
        if not 0 <= indices[0] < stack.shape[0]:
            raise ValueError(f"Channel {indices[0]} out of range for {stack.shape[0]} channels")
        if not np.any(stack[indices[0]]):
            raise ValueError(f"Channel {indices[0]} of {sample} is all zeros")
    if not indices:
        raise ValueError(f"No non-zero channels in {sample}")

    # Same preprocessing as rough_align's process_one, so channel N matches what avg went through.
    warped = [ra.warp_to_fixed(ra.zscore_nonzero(ra.prepare_moving_image(stack[c])),
                               matrix, fixed_shape, order=1) for c in indices]
    if channels == "all":
        warped.append(np.load(aligned_path))
        reference = np.stack(warped)
    else:
        reference = warped[0]
    return reference.astype(np.float32), indices

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare real Xenium train inputs for pipeline/train.py")
    parser.add_argument("--volume-path", type=Path, default=DEFAULT_VOLUME_PATH)
    parser.add_argument("--reference-path", type=Path, default=DEFAULT_REFERENCE_PATH)
    parser.add_argument("--channels", type=str, default="avg", help="Reference channels to use: 'avg', 'all' (nonzero native channels plus avg), or a single channel index (0-based)")
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--z-index", type=int, default=DEFAULT_Z_INDEX)
    parser.add_argument("--volume-channel", type=int, default=DEFAULT_VOLUME_CHANNEL)
    parser.add_argument("--z-start", type=int, default=DEFAULT_Z_START)
    parser.add_argument("--z-stop", type=int, default=DEFAULT_Z_STOP)
    parser.add_argument("--y-start", type=int, default=DEFAULT_Y_START)
    parser.add_argument("--y-stop", type=int, default=DEFAULT_Y_STOP)
    parser.add_argument("--x-start", type=int, default=DEFAULT_X_START)
    parser.add_argument("--x-stop", type=int, default=DEFAULT_X_STOP)
    parser.add_argument("--downscale", type=int, default=DEFAULT_DOWNSCALE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.downscale <= 0:
        raise ValueError("--downscale must be positive")

    data_dir = TRAIN_DIR / "data"
    figure_dir = TRAIN_DIR / "figure"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    if args.channels not in ("avg", "all") and not args.channels.isdigit():
        raise ValueError("--channels must be avg, all, or a channel index")
    reference_full, channel_indices = select_reference_channels(args.reference_path, args.channels)
    channel_labels = [str(index) for index in channel_indices]
    if args.channels in ("avg", "all"):
        channel_labels.append("avg")
    print(f"channels={args.channels} labels={channel_labels} shape={reference_full.shape}")
    row0, row1 = args.y_start, args.y_stop
    col0, col1 = args.x_start, args.x_stop
    z0, z1 = args.z_start, args.z_stop

    row0, row1 = crop_to_factor(row0, row1, args.downscale)
    col0, col1 = crop_to_factor(col0, col1, args.downscale)
    z0, z1 = crop_to_factor(z0, z1, args.downscale)

    ref_crop = reference_full[..., row0:row1, col0:col1]
    vol_crop = load_volume_crop(
        path=args.volume_path,
        channel=args.volume_channel,
        row_slice=slice(row0, row1),
        col_slice=slice(col0, col1),
        z_slice=slice(z0, z1),
    )

    ref_small = block_mean_2d(ref_crop, args.downscale)
    vol_small = block_mean_3d(vol_crop, args.downscale)
    init_z = (args.z_index - z0) / float(args.downscale)

    ref_path = data_dir / f"{args.output_name}_ref.npy"
    vol_path = data_dir / f"{args.output_name}_volume.npy"
    meta_path = data_dir / f"{args.output_name}_prep.npz"
    cropped_ref_path = BASE_DIR / "data" / f"{args.output_name}_rough_aligned_matching_cropped_img.npy"
    np.save(cropped_ref_path, ref_crop.astype(np.float32))
    np.save(ref_path, ref_small.astype(np.float32))
    np.save(vol_path, vol_small.astype(np.float32))
    np.savez(
        meta_path,
        reference_path=str(args.reference_path),
        channel_mode=args.channels,
        channel_labels=np.asarray(channel_labels),
        channel_indices=np.asarray(channel_indices, dtype=np.int32),
        cropped_reference_path=str(cropped_ref_path),
        volume_path=str(args.volume_path),
        row0=np.int32(row0),
        row1=np.int32(row1),
        col0=np.int32(col0),
        col1=np.int32(col1),
        z0=np.int32(z0),
        z1=np.int32(z1),
        downscale=np.int32(args.downscale),
        init_x=np.float32(0.0),
        init_y=np.float32(0.0),
        init_z=np.float32(init_z),
        ref_shape=np.asarray(ref_small.shape, dtype=np.int32),
        volume_shape=np.asarray(vol_small.shape, dtype=np.int32),
    )
    print(f"cropped_reference={cropped_ref_path} shape={ref_crop.shape}")
    print(f"reference={ref_path} shape={ref_small.shape}")
    print(f"volume={vol_path} shape={vol_small.shape}")
    print(f"metadata={meta_path} init_z={init_z:.3f}")


if __name__ == "__main__":
    main()
