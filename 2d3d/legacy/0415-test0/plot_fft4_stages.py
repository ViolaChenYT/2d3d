"""Compare the 3B Xenium reference, actual FFT4 initialization and final MJB fit."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import binary_dilation, map_coordinates
import torch

import edge_mind as em
from annotate_landmarks import read_curves, sample_curve
from contour_match import curve_error
from estimate_initial_pose import BASE, Pose, plane_coords
from prepare_xenium_train_input import load_volume_crop
from utils import SpatialTransformerCoords3D

PREFIX = BASE / 'data/xenium_0040243_3B'
ARCHIVE = BASE / 'data/fft4_7030_fields.npz'
OUTPUT = BASE / 'figure/fft4_7030_stages.png'
CYAN = '#14f8ff'
PINK = '#ff56ab'


def load_inputs():
    """Return the original annotation frame, expanded inputs and candidate 4."""
    ref = np.load(f'{PREFIX}_ref.npy')
    with np.load(f'{PREFIX}_ref_fft_mind_initial_pose.npz') as saved:
        pose = Pose.from_6dof(saved['candidate_poses'][3])
    with np.load(f'{PREFIX}_prep.npz') as prep:
        keys = ('row0', 'row1', 'col0', 'col1', 'z0', 'z1', 'downscale')
        if tuple(int(prep[k]) for k in keys) != (100, 1000, 250, 750, 400, 700, 1):
            raise ValueError('Unexpected 3B preparation grid')
        source = Path(str(prep['reference_path']))
        full = np.load(source)
        ct = load_volume_crop(Path(str(prep['volume_path'])), 0, slice(0, 1013),
                              slice(150, 850), slice(400, 700))
    xenium = full[100:1000, 200:800].astype('f')
    np.testing.assert_array_equal(xenium[:, 50:-50], ref)
    return ref, pose, source, full, xenium, ct


def field_tensor(field):
    return torch.as_tensor(field, dtype=torch.float32).permute(2, 0, 1)[None]


def crop_manual_errors(field, individual=False):
    """Project samples into the annotated CT plane, in the original 900 x 500 frame."""
    with np.load(f'{PREFIX}_manual_pose_1.npz') as f:
        if not np.all(f['shapes'] == field.shape[:2]):
            raise ValueError('Input must match the annotation frame')
        xp, yp = f['points1'], f['points2']
        pairs = read_curves(f)
        xc, yc = [np.array([sample_curve(pair[i], 64) for pair in pairs]) for i in range(2)]
        p = Pose.from_6dof(f['pose'])
    plane = plane_coords(field.shape[:2], p.center, p.rotation.as_matrix())
    proj = em.project(field_tensor(plane), field_tensor(field))[0].numpy()

    def transfer(points):
        return np.stack([map_coordinates(axis, np.moveaxis(points, -1, 0), order=1,
                                         mode='nearest') for axis in proj], axis=-1)

    errors = (np.linalg.norm(transfer(xp) - yp, axis=1), curve_error(transfer(xc), yc))
    return errors if individual else tuple(map(np.median, errors))


def make_figure(output=OUTPUT, dpi=180):
    _, pose, _, _, xenium, ct = load_inputs()
    with np.load(ARCHIVE) as saved:
        offset = saved['ct_offset'].astype('f')
        final = saved['MJB']
    np.testing.assert_array_equal(offset, [100, 100, 0])
    if final.shape != (*xenium.shape, 3):
        raise ValueError('Field does not match expanded Xenium frame')
    rigid = plane_coords(xenium.shape, pose.center + offset, pose.rotation.as_matrix())
    queries = (rigid, final + offset)
    sampler = SpatialTransformerCoords3D(ct.shape)
    volume = torch.from_numpy(ct).permute(2, 0, 1)[None, None]
    images = [sampler(volume, field_tensor(q))[0, 0].numpy() for q in queries]
    lo, hi = np.percentile(images[1], [1, 99.5])
    edges = em.reference_mask(xenium, em.edge_params())
    # Thicken and back the cyan strokes with a dark halo for display only.
    strokes = binary_dilation(edges)
    halo = binary_dilation(strokes)
    overlay = np.zeros((*edges.shape, 4), dtype=np.float32)
    overlay[halo] = (0, .065, .08, .72)
    overlay[strokes] = (*plt.matplotlib.colors.to_rgb(CYAN), .96)

    fig, axes = plt.subplots(1, 3, figsize=(15, 8.75))
    fig.subplots_adjust(left=.015, right=.985, top=.885, bottom=.085, wspace=.035)
    titles = ['Xenium reference', 'Initial microCT plane', 'Final microCT alignment']
    captions = ['Original intensities', 'FFT candidate 4', 'Bending + Jacobian  •  200 steps']
    for ax, title, caption in zip(axes, titles, captions):
        ax.set_title(title, pad=30, size=17, weight='bold', color='#152b39')
        ax.text(.5, 1.016, caption, transform=ax.transAxes, ha='center', size=12, color='#466175')
        ax.axis('off')
    axes[0].imshow(xenium, cmap='gray', vmin=np.percentile(xenium, 1),
                   vmax=np.percentile(xenium, 99.7))
    for ax, q, img, field, title in zip(axes[1:], queries, images, (rigid-offset, final), titles[1:]):
        valid = ((q >= 0) & (q <= np.array(ct.shape)-1)).all(-1)
        ax.imshow(img, cmap='gray', vmin=lo, vmax=hi)
        tint = np.zeros_like(overlay)
        tint[~valid] = (*plt.matplotlib.colors.to_rgb(PINK), .22)
        ax.imshow(tint)
        ax.imshow(overlay, interpolation='nearest')
        points, curves = crop_manual_errors(field[:, 50:-50], individual=True)
        print(f'{title} | points median/mean {np.median(points):.1f}/{points.mean():.1f} px'
              f' | curves median/mean {np.median(curves):.1f}/{curves.mean():.1f} px')
    fig.legend(handles=[Line2D([], [], color=CYAN, lw=4, label='Xenium edges'),
                        Patch(color='#82878c', label='microCT intensity'),
                        Patch(color='#a74c79', label='Outside CT volume')],
               loc='lower center', bbox_to_anchor=(.5, .01), ncol=3, fontsize=12,
               facecolor='#162731', labelcolor='white', framealpha=1, edgecolor='none')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor='white')
    plt.close(fig)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--dpi', type=int, default=180)
    args = parser.parse_args()
    print(make_figure(args.output, args.dpi))
