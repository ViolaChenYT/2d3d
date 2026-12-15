"""Compare 3B coordinate maps using a single CT label volume and fixed Xenium target."""
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import semantic_align as sa
from prepare_semantic_training import DATA, SAMPLE, PREFIX
from estimate_initial_pose import Pose
from train import semantic_dice
from utils import SpatialTransformerCoords3D, fit_rigid_plane_to_coords, neg_Jdet_loss, magnitude_loss

RUN = PREFIX + "_seed42"


def rms(x):
    return np.sqrt(np.mean(x**2))


def evaluate():
    fit = np.load(DATA / f"{RUN}_plane_fit.npz")
    rank = int(fit["selected_rank"])
    prep = np.load(DATA / f"{PREFIX}_starts.npz")
    pose = Pose.from_6dof(prep["poses"][rank-1])
    affine = prep["affines"][rank-1]
    target = torch.from_numpy(prep["target"])[None]
    shape = tuple(target.shape[-2:])
    volume = np.load(DATA / f"{SAMPLE}_volume.npy", mmap_mode="r")
    sampler = SpatialTransformerCoords3D(volume.shape)
    maps = torch.from_numpy(np.load(DATA / f"{PREFIX}_volume.npy", mmap_mode="c"))[None]
    start = sa.lift_to_3d(pose, lambda q: q, shape)
    initial = sa.lift_to_3d(pose, lambda q: sa.apply_affine(affine, q), shape)
    final = np.load(DATA / f"{RUN}_coords.npy")
    delta = final - initial
    normal = pose.rotation.as_matrix()[:, 2]
    normal_shift = delta @ normal
    projected = final - normal_shift[..., None]*normal
    # Remove all affine motion, including global tilt, before measuring curvature.
    lattice = np.column_stack([np.indices(shape).reshape(2, -1).T, np.ones(final.size//3)])
    coeff = np.linalg.lstsq(lattice, final.reshape(-1, 3), rcond=None)[0]
    linear = (lattice @ coeff).reshape(final.shape)
    unit = np.cross(coeff[0], coeff[1])
    unit /= np.linalg.norm(unit)
    bending = (final-linear) @ unit
    print('RMS voxels: total neural shift, normal shift, non-affine, bending',
          rms(np.linalg.norm(delta, axis=-1)), rms(normal_shift),
          rms(np.linalg.norm(final-linear, axis=-1)), rms(bending))
    rows = []
    pictures = {}
    for name, grid in [('Rigid', start), ('Affine', initial), ('Neural, projected', projected),
                       ('Neural, affine fit', linear), ('Neural', final)]:
        coords = torch.as_tensor(grid, dtype=torch.float32).permute(2, 0, 1)[None]
        plane = fit_rigid_plane_to_coords(coords, upward_facing=False)
        pred = sampler(maps, coords)
        score, dice = semantic_dice(target, pred)
        reference, _ = sa.soft_dice(target.numpy().reshape(4,-1), pred.numpy().reshape(4,-1), sa.Params())
        np.testing.assert_allclose(float(score), reference, atol=2e-6)
        residual = magnitude_loss(coords - plane["coords"]) * float(fit["effective_lambda_v"])
        jac = 2.5 * neg_Jdet_loss(coords, plane["n0"], .5)
        loss = 1 - score + residual + jac
        area = np.cross(np.diff(grid, axis=0)[:, :-1], np.diff(grid, axis=1)[:-1]) @ plane["n0"].numpy()
        row = dict(stage=name, rank=rank, overlap=float(score), tissue=float(dice[0]),
                   neuropil=float(dice[1]), cell_body=float(dice[2]), layered=float(dice[3]),
                   weighted_residual=float(residual), weighted_jac=float(jac), loss=float(loss),
                   min_area=area.min(), folds=int((area<=0).sum()))
        rows.append(row)
        print(row)
        pictures[name] = (sa.sample_volume(volume, grid), pred[0].numpy(), float(score))
    np.testing.assert_allclose(float(loss), fit['selected_loss'], atol=2e-6)
    with open(DATA / f"{RUN}_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 5, figsize=(15, 10.8))
    fig.subplots_adjust(top=.89, bottom=.095, left=.02, right=.955, hspace=.16, wspace=.07)
    fig.suptitle(f"Xenium 3B   /   Semantic neural registration   /   Pose {rank}", fontsize=21, y=.977)
    fig.text(.5,.915,"CT intensity and soft tissue maps on the same section grid", ha="center", fontsize=13)
    def colors(m):
        return np.clip(np.einsum('chw,ck->hwk',m[1:],np.array([[.22,.61,1],[1,.62,.22],[.29,.92,.74]])),0,1)
    ref = np.load(DATA / f"{SAMPLE}_ref.npy")
    axes[0,0].imshow(ref, cmap="gray", vmax=np.percentile(ref,99.5))
    axes[0,0].set_title("Xenium reference")
    axes[1,0].imshow(colors(target[0].numpy()))
    axes[1,0].set_title("Target classes")
    for j,name in enumerate(['Rigid','Affine','Neural'],1):
        ct, pred, score = pictures[name]
        axes[0,j].imshow(ct,cmap='gray',vmin=25,vmax=165)
        axes[0,j].set_title(name)
        axes[1,j].imshow(colors(pred))
        axes[1,j].set_title(f"Overlap {score:.4f}")
    for ax, field, label in zip(axes[:,4],[normal_shift,bending],['Normal shift from affine','Bending after plane fit']):
        limit = np.max(abs(field))
        im=ax.imshow(field,cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set_title(label)
        fig.colorbar(im, cax=ax.inset_axes([1.04,.1,.05,.8]),label="Voxels")
    for ax in axes.flat:
        ax.axis('off')
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(['#389cff','#ff9e38','#4aebbd'],['Neuropil','Cell body','Layered'])],
               loc='lower center',bbox_to_anchor=(.5,.034),ncol=3,frameon=False,fontsize=12)
    fig.text(.5,.018,'Brightness reflects class confidence. Overlap uses the same 3D soft maps at every stage.',ha='center',fontsize=11)
    fig.savefig(DATA.parent / "figure" / f"{RUN}_comparison.png",dpi=190)


if __name__ == "__main__":
    evaluate()
