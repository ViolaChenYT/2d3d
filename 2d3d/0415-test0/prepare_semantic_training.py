"""Prepare the 3B semantic affine starts and a shared soft-label CT volume."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
import semantic_align as sa
import xenium_semantics as xs
import estimate_initial_pose as ep

DATA = Path(__file__).resolve().parent / "data"
SAMPLE = "xenium_0040243_3B"
PREFIX = SAMPLE + "_semantic_nn"


def prepare():
    p = sa.Params()
    path = DATA / f"{SAMPLE}_ref.npy"
    ref = np.load(path)
    vol = np.load(DATA / f"{SAMPLE}_volume.npy", mmap_mode="r")
    with np.load(ep.initial_pose_path(path)) as saved:
        poses = saved["candidate_poses"]
    variants, _ = xs.build_variants(SAMPLE, ref, p, which=("membrane_dapi",))
    target = variants["membrane_dapi"]
    maps = sa.soft_maps(target, p)
    affines, scores = [], []
    for rank, values in enumerate(poses, 1):
        pose = ep.Pose.from_6dof(values)
        ct = ep.sample_volume_at_pose(vol, pose, ref.shape)
        result = sa.align_candidate(ct, target, maps, p)
        affines.append(result["A"])
        scores.append(result["score_affine"])
        print(f"Pose {rank}: 2D affine overlap {scores[-1]:.5f}", flush=True)

    # Shared axial segmentation. Retain the endpoints for align_corners=True.
    depths = np.linspace(0, vol.shape[2]-1, 101)
    stack = np.empty((4, len(depths), *ref.shape), dtype=np.float32)
    for i, z in enumerate(depths):
        lo, hi = int(z), int(np.ceil(z))
        ct = vol[:, :, lo] + np.float32(z-lo)*(vol[:, :, hi]-vol[:, :, lo])
        stack[:, i] = sa.soft_maps(sa.ct_semantics(ct, p), p)
        if i % 10 == 0:
            print(f"CT maps {i+1}/{len(depths)}", flush=True)
    gaussian_filter1d(stack, p.soft_sigma / depths[1], axis=1, output=stack)
    if not np.isfinite(stack).all():
        raise ValueError("Nonfinite CT semantic maps")
    temp = DATA / f"{PREFIX}_volume.tmp.npy"
    np.save(temp, stack)
    temp.replace(DATA / f"{PREFIX}_volume.npy")
    starts = DATA / f"{PREFIX}_starts.tmp.npz"
    np.savez(starts, poses=poses, affines=affines,
             scores=scores, target=maps, shape=vol.shape)
    starts.replace(DATA / f"{PREFIX}_starts.npz")


if __name__ == "__main__":
    prepare()
