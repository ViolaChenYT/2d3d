"""Score the common starting surface and each saved final surface on channel 1 and average targets."""
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

out = Path(__file__).resolve().parent
previous = out.parent
sys.path.insert(0, str(previous.parent))
from train import SpatialTransformerCoords3D, target_tensor, zscore, mind_loss_2d_multichannel
from utils import neg_Jdet_loss, magnitude_loss
from estimate_initial_pose import Pose, plane_coords, prepared_reference_mask

data = previous.parent / "data"
ref_path = data / "xenium_0040243_3B_all_plus_avg_ref.npy"
stack = np.load(ref_path)
volume = torch.from_numpy(np.load(data / "xenium_0040243_3B_all_plus_avg_volume.npy"))
sampler = SpatialTransformerCoords3D(volume.shape)
vol = volume.permute(2, 0, 1)[None, None]
targets = {key: target_tensor(im, 0, "cpu") for key, im in
           [("ch1", stack[1]), ("avg", stack[-1])]}
mask = prepared_reference_mask(ref_path)
pose = Pose.from_6dof(np.load(previous / "rank4.npz")["pose6d"])
initial = plane_coords(stack.shape[-2:], pose.center, pose.rotation.as_matrix())
rows, fields = [], []
for key in ("initial", *targets):
    source = previous if key == "ch1" else out
    coords = initial if key == "initial" else np.load(source / f"{key}_coords.npy")
    ct = torch.from_numpy(coords).permute(2, 0, 1)[None]
    image = sampler(vol, ct)
    z = zscore(image)
    row = {"surface": key}
    for label, target in targets.items():
        row[f"mind_{label}"] = mind_loss_2d_multichannel(z, target).item()
    sampled = image.squeeze().numpy()
    inside = sampled > 80
    row["silhouette_iou"] = (inside & mask).sum() / (inside | mask).sum()
    row["avg_image_correlation"] = np.corrcoef(sampled.ravel(), stack[-1].ravel())[0, 1]
    if key == "initial":
        residual = np.zeros_like(coords)
        jac = 0.
    else:
        residual = np.load(source / f"{key}_residual.npy")
        saved = np.load(source / f"{key}_plane_fit.npz")
        assert int(saved["steps_run"]) == 300
        jac = 2.5 * neg_Jdet_loss(ct, saved["n0"]).item()
    length = np.linalg.norm(residual, axis=-1)
    row["residual_median_vox"], row["residual_p95_vox"] = np.percentile(length, [50, 95])
    row["weighted_jac"] = jac
    row["weighted_residual"] = .0005 * magnitude_loss(torch.from_numpy(residual)).item()
    if key != "initial":
        assert np.isclose(row[f"mind_{key}"] + jac + row["weighted_residual"], saved["selected_loss"])
    rows.append(row)
    fields.append((sampled, length))
with (out / "scores.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

fig, axes = plt.subplots(2, 3, figsize=(8, 8), layout="constrained")
lo, hi = np.percentile(fields[0][0], [2, 98])
limit = max(row["residual_p95_vox"] for row in rows)
for col, ((im, length), label) in enumerate(zip(fields, ["Rank-4 start", "Channel 1", "Average only"])):
    axes[0, col].imshow(im, cmap="gray", vmin=lo, vmax=hi)
    axes[0, col].set_title(label)
    plot = axes[1, col].imshow(length, cmap="viridis", vmin=0, vmax=limit)
    for ax in axes[:, col]:
        ax.set_xticks([])
        ax.set_yticks([])
axes[0, 0].set_ylabel("Sampled volume")
axes[1, 0].set_ylabel("Displacement from fitted plane")
fig.colorbar(plot, ax=axes[1, :], label="Voxels", extend="max", shrink=.75)
fig.savefig(out / "comparison.png", dpi=160)
