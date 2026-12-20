#!/usr/bin/env python3
"""Inspect Xenium AnnData image payloads and save PNG quicklook figures. by Dr Hongyu Zheng"""

from __future__ import annotations

import argparse
import gc
import math
import os
import numpy as np
import re
from dataclasses import dataclass
from pathlib import Path
import anndata as ad

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR.parents[1] / "3d_bee_brains" / "xenium_data"
DEFAULT_FIGURE_DIR = BASE_DIR / "figure"
DEFAULT_OUTPUT_DATA_DIR = BASE_DIR / "data"
DEFAULT_IMAGE_KEY = "image"
DEFAULT_MAX_SIDE = 2400
DEFAULT_DOWNSCALE_FACTOR = 5

CHANNEL_COLORS = (
    (0x0F, 0x73, 0xE6),
    (0xF3, 0x00, 0xA5),
    (0xA4, 0xA4, 0x00),
)

LABEL_RE = re.compile(r"_(?P<label>\d+[AB])\.h5ad$")
SAMPLE_RE = re.compile(r"__(?P<sample_id>\d+)__Region_(?P<region>\d+)__")


@dataclass(frozen=True)
class H5adTarget:
    path: Path
    label: str
    sample_id: str
    region: int

    @property
    def output_stem(self) -> str:
        return f"{self.sample_id}_{self.label}"

    @property
    def data_stem(self) -> str:
        return f"{self.sample_id}-{self.label}"


def parse_target(path: Path) -> H5adTarget:
    label_match = LABEL_RE.search(path.name)
    label = label_match.group("label") if label_match else path.stem

    sample_match = SAMPLE_RE.search(path.name)
    sample_id = sample_match.group("sample_id") if sample_match else "unknown_sample"
    region = int(sample_match.group("region")) if sample_match else 9999

    return H5adTarget(path=path, label=label, sample_id=sample_id, region=region)


def label_sort_key(target: H5adTarget) -> tuple[str, int, str, str]:
    label_match = re.fullmatch(r"(?P<num>\d+)(?P<side>[AB])", target.label)
    if label_match:
        label_key = (int(label_match.group("num")), label_match.group("side"))
    else:
        label_key = (9999, target.label)
    return (target.sample_id, label_key[0], label_key[1], target.path.name)


def discover_targets(
    data_dir: Path,
    labels: set[str] | None,
    sample_ids: set[str] | None,
) -> list[H5adTarget]:
    targets = [parse_target(path) for path in data_dir.glob("*.h5ad")]
    if labels is not None:
        targets = [target for target in targets if target.label in labels]
    if sample_ids is not None:
        targets = [target for target in targets if target.sample_id in sample_ids]
    return sorted(targets, key=label_sort_key)


def downsample_for_display(image: np.ndarray, max_side: int) -> tuple[np.ndarray, int]:
    if image.ndim != 3:
        raise ValueError(f"Expected image shape (channels, height, width), got {image.shape}")

    _, height, width = image.shape
    stride = max(1, math.ceil(max(height, width) / max_side))
    return image[:, ::stride, ::stride], stride


def save_downscaled_arrays(
    image: np.ndarray,
    target: H5adTarget,
    out_dir: Path,
    factor: int,
    reference_channel: int | None,
    reference_suffix: str | None,
) -> tuple[Path, Path, str]:
    import numpy as np

    if image.ndim != 3:
        raise ValueError(f"Expected image shape (channels, height, width), got {image.shape}")
    if factor <= 0:
        raise ValueError(f"Downscale factor must be positive, got {factor}")

    n_channels, height, width = image.shape
    if reference_channel is not None and not (0 <= reference_channel < n_channels):
        raise ValueError(
            f"Reference channel {reference_channel} is out of range for image with {n_channels} channels"
        )

    out_height = height // factor
    out_width = width // factor
    crop_height = out_height * factor
    crop_width = out_width * factor
    if out_height == 0 or out_width == 0:
        raise ValueError(f"Image {image.shape} is too small for factor {factor}")

    data_path = out_dir / f"{target.data_stem}.npy"
    if reference_channel is None:
        suffix = reference_suffix or "avg"
    else:
        suffix = reference_suffix or f"ch{reference_channel}"
    reference_path = out_dir / f"{target.data_stem}-{suffix}.npy"

    downscaled = np.lib.format.open_memmap(
        data_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_channels, out_height, out_width),
    )
    avg = np.zeros((out_height, out_width), dtype=np.float32)

    for channel_idx in range(n_channels):
        channel = image[channel_idx, :crop_height, :crop_width]
        reduced = channel.reshape(out_height, factor, out_width, factor).mean(axis=(1, 3))
        downscaled[channel_idx] = reduced.astype(np.float32, copy=False)
        avg += downscaled[channel_idx] / n_channels

    downscaled.flush()
    if reference_channel is None:
        np.save(reference_path, avg)
    else:
        np.save(reference_path, np.asarray(downscaled[reference_channel], dtype=np.float32))
    return data_path, reference_path, suffix


def normalize_channel(channel: np.ndarray) -> np.ndarray:
    import numpy as np

    channel = np.asarray(channel, dtype=np.float32)
    finite = np.isfinite(channel)
    if not finite.any():
        return np.zeros(channel.shape, dtype=np.float32)

    values = channel[finite]
    low, high = np.percentile(values, [0.5, 99.5])
    if high <= low:
        high = float(values.max())
        low = float(values.min())
    if high <= low:
        return np.zeros(channel.shape, dtype=np.float32)

    channel = (channel - low) / (high - low)
    return np.clip(channel, 0.0, 1.0)


def make_composite(preview: np.ndarray) -> np.ndarray:
    import numpy as np

    normalized = np.stack([normalize_channel(ch) for ch in preview[:3]], axis=-1)
    if normalized.shape[-1] < 3:
        return np.repeat(normalized[..., :1], 3, axis=-1)
    colors = np.array(CHANNEL_COLORS, dtype=np.float32) / 255.0
    return np.clip(normalized @ colors[: normalized.shape[-1]], 0.0, 1.0)


def get_pyplot():
    if "MPLCONFIGDIR" not in os.environ:
        mpl_config_dir = Path("/tmp") / f"matplotlib-{os.getuid()}"
        mpl_config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    return plt


def save_image_figure(
    image: np.ndarray,
    target: H5adTarget,
    out_dir: Path,
    max_side: int,
    image_key: str,
) -> Path:
    plt = get_pyplot()

    preview, stride = downsample_for_display(image, max_side=max_side)
    n_channels = preview.shape[0]
    n_axes = n_channels + 1
    fig_width = max(10.0, 2.8 * n_axes)

    fig, axes = plt.subplots(1, n_axes, figsize=(fig_width, 3.2), squeeze=False)
    axes = axes.ravel()

    for idx in range(n_channels):
        axes[idx].imshow(normalize_channel(preview[idx]), cmap="gray", interpolation="nearest")
        axes[idx].set_title(f"ch{idx}", fontsize=9)
        axes[idx].axis("off")

    axes[-1].imshow(make_composite(preview), interpolation="nearest")
    axes[-1].set_title("rgb ch0-2", fontsize=9)
    axes[-1].axis("off")

    height, width = image.shape[-2:]
    fig.suptitle(
        f"{target.sample_id} {target.label} | {image_key} shape={tuple(image.shape)} | "
        f"preview stride={stride} | {width}x{height}px",
        fontsize=10,
    )
    fig.tight_layout()

    out_path = out_dir / f"{target.output_stem}_{image_key}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def inspect_target(
    target: H5adTarget,
    out_dir: Path,
    output_data_dir: Path,
    image_key: str,
    max_side: int,
    downscale_factor: int,
    reference_channel: int | None,
    reference_suffix: str | None,
    skip_figures: bool,
    skip_arrays: bool,
) -> None:

    adata = ad.read_h5ad(target.path)
    if image_key not in adata.uns:
        raise KeyError(f"{target.path} does not contain adata.uns[{image_key!r}]")

    image = np.asarray(adata.uns[image_key])
    print(
        f"{target.output_stem}\tlabel={target.label}\tfile={target.path.name}\t"
        f"shape={tuple(image.shape)}\tdtype={image.dtype}",
        flush=True,
    )
    if not skip_figures:
        out_path = save_image_figure(
            image=image,
            target=target,
            out_dir=out_dir,
            max_side=max_side,
            image_key=image_key,
        )
        print(f"{target.output_stem}\twrote={out_path}", flush=True)

    if not skip_arrays:
        data_path, reference_path, reference_suffix_used = save_downscaled_arrays(
            image=image,
            target=target,
            out_dir=output_data_dir,
            factor=downscale_factor,
            reference_channel=reference_channel,
            reference_suffix=reference_suffix,
        )
        print(
            f"{target.data_stem}\twrote={data_path}\t"
            f"wrote_reference={reference_path}\treference={reference_suffix_used}\t"
            f"downscale={downscale_factor}x",
            flush=True,
        )

    del adata, image
    gc.collect()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read Xenium AnnData files, print the size of adata.uns['image'], "
            "and save PNG channel/composite figures."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--output-data-dir", type=Path, default=DEFAULT_OUTPUT_DATA_DIR)
    parser.add_argument("--image-key", default=DEFAULT_IMAGE_KEY)
    parser.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="Optional crop labels to include, such as 1A 1B ... 8B. Defaults to every .h5ad.",
    )
    parser.add_argument(
        "--sample-ids",
        nargs="*",
        default=None,
        help="Optional sample IDs to include, such as 0040240 or 0040243.",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=DEFAULT_MAX_SIDE,
        help="Maximum preview side length in pixels before plotting.",
    )
    parser.add_argument(
        "--downscale-factor",
        type=int,
        default=DEFAULT_DOWNSCALE_FACTOR,
        help="Block-average downscale factor for saved .npy image arrays.",
    )
    parser.add_argument(
        "--reference-channel",
        type=int,
        default=None,
        help=(
            "Optional 0-based channel to save as the 2D reference image. "
            "Defaults to the average over all channels."
        ),
    )
    parser.add_argument(
        "--reference-suffix",
        default=None,
        help="Filename suffix for the 2D reference image, for example ch1. Defaults to avg or ch{channel}.",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip PNG quicklook figure generation.",
    )
    parser.add_argument(
        "--skip-arrays",
        action="store_true",
        help="Skip downscaled .npy array generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = set(args.labels) if args.labels is not None else None
    sample_ids = set(args.sample_ids) if args.sample_ids is not None else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.output_data_dir.mkdir(parents=True, exist_ok=True)
    targets = discover_targets(args.data_dir, labels, sample_ids)
    if not targets:
        raise SystemExit(f"No .h5ad files found in {args.data_dir}")

    print(f"Found {len(targets)} AnnData files in {args.data_dir}", flush=True)
    for target in targets:
        inspect_target(
            target=target,
            out_dir=args.out_dir,
            output_data_dir=args.output_data_dir,
            image_key=args.image_key,
            max_side=args.max_side,
            downscale_factor=args.downscale_factor,
            reference_channel=args.reference_channel,
            reference_suffix=args.reference_suffix,
            skip_figures=args.skip_figures,
            skip_arrays=args.skip_arrays,
        )


if __name__ == "__main__":
    main()
