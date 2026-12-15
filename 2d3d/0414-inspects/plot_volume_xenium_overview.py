#!/usr/bin/env python3
"""Plot volume z-slices above downsampled Xenium average images."""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VOLUME_PATH = Path("/n/fs/ragr-data/datasets/3d_bee_brains/Z1224-18TF_Segmentation-Interpolated.tif")
DEFAULT_XENIUM_DATA_DIR = BASE_DIR / "data"
DEFAULT_FIGURE_DIR = BASE_DIR / "figure"
DEFAULT_OUTPUT_PATH = DEFAULT_FIGURE_DIR / "volume_z_xenium_overview.png"
DEFAULT_Z_STEP = 50
DEFAULT_VOLUME_CHANNEL = 0
DEFAULT_THUMB_MAX_SIDE = 512

AVG_RE = re.compile(r"(?P<sample_id>\d+)-(?P<label>\d+[AB])-avg\.npy$")


def parse_xenium_sort_key(path: Path) -> tuple[str, int, str, str]:
    match = AVG_RE.fullmatch(path.name)
    if not match:
        return ("unknown", 9999, path.name, path.name)
    label_match = re.fullmatch(r"(?P<num>\d+)(?P<side>[AB])", match.group("label"))
    if label_match:
        return (
            match.group("sample_id"),
            int(label_match.group("num")),
            label_match.group("side"),
            path.name,
        )
    return (match.group("sample_id"), 9999, match.group("label"), path.name)


def display_name(path: Path) -> str:
    match = AVG_RE.fullmatch(path.name)
    if not match:
        return path.stem
    return f"{match.group('sample_id')} {match.group('label')}"


def get_pyplot():
    if "MPLCONFIGDIR" not in os.environ:
        mpl_config_dir = Path("/tmp") / f"matplotlib-{os.getuid()}"
        mpl_config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    return plt


def normalize_image(image):
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(image)
    if not finite.any():
        return np.zeros(image.shape, dtype=np.float32)
    values = image[finite]
    low, high = np.percentile(values, [0.5, 99.5])
    if high <= low:
        low = float(values.min())
        high = float(values.max())
    if high <= low:
        return np.zeros(image.shape, dtype=np.float32)
    return np.clip((image - low) / (high - low), 0.0, 1.0)


def thumbnail(image, max_side: int):
    if max_side <= 0:
        return image
    height, width = image.shape[-2:]
    stride = max(1, math.ceil(max(height, width) / max_side))
    return image[::stride, ::stride]


def load_volume_handle(path: Path):
    import tifffile

    try:
        return tifffile.memmap(path, mode="r")
    except ValueError:
        return tifffile.imread(path)


def load_volume_slices(path: Path, channel: int, z_step: int, thumb_max_side: int):
    volume = load_volume_handle(path)
    if volume.ndim != 4:
        raise ValueError(f"Expected ZCYX volume, got shape {volume.shape}")
    if channel < 0 or channel >= volume.shape[1]:
        raise ValueError(f"Channel {channel} is out of range for volume shape {volume.shape}")

    z_values = list(range(0, volume.shape[0], z_step))
    slices = []
    for z in z_values:
        slices.append(normalize_image(thumbnail(volume[z, channel], thumb_max_side)))
    return z_values, slices


def load_xenium_images(data_dir: Path, thumb_max_side: int):
    import numpy as np

    paths = sorted(data_dir.glob("*-avg.npy"), key=parse_xenium_sort_key)
    if not paths:
        raise SystemExit(f"No *-avg.npy files found in {data_dir}")

    images = []
    names = []
    for path in paths:
        image = np.load(path, mmap_mode="r")
        images.append(normalize_image(thumbnail(image, thumb_max_side)))
        names.append(display_name(path))
    return names, images


def save_overview(
    z_values: list[int],
    volume_slices: list,
    xenium_names: list[str],
    xenium_images: list,
    out_path: Path,
) -> None:
    plt = get_pyplot()

    n_cols = max(len(volume_slices), len(xenium_images))
    fig_width = max(12.0, n_cols * 1.6)
    fig, axes = plt.subplots(2, n_cols, figsize=(fig_width, 4.4), squeeze=False)

    for idx in range(n_cols):
        for row in range(2):
            axes[row, idx].axis("off")

    for idx, (z, image) in enumerate(zip(z_values, volume_slices)):
        axes[0, idx].imshow(image, cmap="gray", interpolation="nearest")
        axes[0, idx].set_title(f"z={z}", fontsize=7)

    for idx, (name, image) in enumerate(zip(xenium_names, xenium_images)):
        axes[1, idx].imshow(image, cmap="gray", interpolation="nearest")
        axes[1, idx].set_title(name, fontsize=7)

    axes[0, 0].set_ylabel("volume", fontsize=9)
    axes[1, 0].set_ylabel("xenium avg", fontsize=9)
    fig.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a two-row overview: volume z-slices every N planes on top, "
            "and downsampled Xenium average intensity images below."
        )
    )
    parser.add_argument("--volume-path", type=Path, default=DEFAULT_VOLUME_PATH)
    parser.add_argument("--xenium-data-dir", type=Path, default=DEFAULT_XENIUM_DATA_DIR)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--z-step", type=int, default=DEFAULT_Z_STEP)
    parser.add_argument("--volume-channel", type=int, default=DEFAULT_VOLUME_CHANNEL)
    parser.add_argument("--thumb-max-side", type=int, default=DEFAULT_THUMB_MAX_SIDE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    z_values, volume_slices = load_volume_slices(
        path=args.volume_path,
        channel=args.volume_channel,
        z_step=args.z_step,
        thumb_max_side=args.thumb_max_side,
    )
    xenium_names, xenium_images = load_xenium_images(
        data_dir=args.xenium_data_dir,
        thumb_max_side=args.thumb_max_side,
    )
    save_overview(
        z_values=z_values,
        volume_slices=volume_slices,
        xenium_names=xenium_names,
        xenium_images=xenium_images,
        out_path=args.out_path,
    )
    print(f"wrote={args.out_path}", flush=True)


if __name__ == "__main__":
    main()
