"""Show the reference image alongside the volume sampled at the saved initial pose."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from estimate_initial_pose import BASE, add_orientation_arguments, initial_pose_path, load_initial_pose, sample_volume_at_pose

FIG_DIR = BASE / "figure"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume_path", required=True)
    parser.add_argument("--reference_path", required=True)
    add_orientation_arguments(parser)
    args = parser.parse_args()
    volume = np.load(args.volume_path, mmap_mode="r")
    reference = np.load(args.reference_path)
    path = initial_pose_path(args.reference_path, args.normal_sign, args.row_sign)
    pose = load_initial_pose(path, volume.shape, reference.shape)
    sampled = sample_volume_at_pose(volume, pose, reference.shape)

    channels = reference[None] if reference.ndim == 2 else reference
    panels = [(channel, f"Reference channel {i}") for i, channel in enumerate(channels)]
    if len(channels) == 1:
        panels = [(channels[0], "Reference")]
    panels.append((sampled, "Initial rigid plane"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 5),
                             constrained_layout=True)
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    output = FIG_DIR / f"{path.stem}.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved initial pose comparison: {output}")


if __name__ == "__main__":
    main()
