"""
visualize_grid.py

Visualize predicted absolute sampling coordinates and residual coordinates
alongside their simulation ground truth for a chosen sample.
"""

import argparse
import os
import sys

if "MPLCONFIGDIR" not in os.environ:
    _mpl_config_dir = os.path.join("/tmp", f"matplotlib-{os.getuid()}")
    os.makedirs(_mpl_config_dir, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = _mpl_config_dir

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import torch
from plotly.subplots import make_subplots

BASE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE, "figure")
DATA_DIR = os.path.join(BASE, "data")
DEFAULT_VOLUME_PATH = os.path.join(BASE, "cropped_img.npy")

sys.path.insert(0, BASE)
from utils import (
    SpatialTransformerCoords3D,
    build_initial_coords_tensor,
    fit_rigid_plane_to_coords,
    plane_params_to_string,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize predicted absolute/residual grids")
    parser.add_argument("--sample_name", default="sample1",
                        help="Sample stem used for saved coordinate outputs and GT flow")
    parser.add_argument("--gt_sample_name", default=None,
                        help="Optional ground-truth sample stem (defaults to --sample_name)")
    parser.add_argument("--volume_path", default=DEFAULT_VOLUME_PATH,
                        help="Path to the source 3D volume used for intensity sampling in the HTML view")
    return parser.parse_args()


def _load_predicted(sample_name):
    coords = np.load(os.path.join(DATA_DIR, f"{sample_name}_coords.npy"))
    residual = np.load(os.path.join(DATA_DIR, f"{sample_name}_residual.npy"))
    plane_npz = np.load(os.path.join(DATA_DIR, f"{sample_name}_plane_fit.npz"))
    plane = {
        "p": torch.from_numpy(plane_npz["p"]),
        "e1": torch.from_numpy(plane_npz["e1"]),
        "e2": torch.from_numpy(plane_npz["e2"]),
        "n0": torch.from_numpy(plane_npz["n0"]),
    }
    init_xyz = tuple(float(x) for x in plane_npz["init_xyz"])
    return coords, residual, plane, init_xyz


def _fit_numpy_coords(coords):
    coords_t = torch.from_numpy(coords).permute(2, 0, 1).unsqueeze(0)
    plane = fit_rigid_plane_to_coords(coords_t)
    baseline = plane["coords"].squeeze(0).permute(1, 2, 0).cpu().numpy()
    residual = coords - baseline
    return plane, baseline, residual


def _make_gt_coords(sample_name, shape, init_xyz):
    gt_coords_path = os.path.join(DATA_DIR, f"{sample_name}_gt_coords.npy")
    if os.path.exists(gt_coords_path):
        gt_coords = np.load(gt_coords_path).astype(np.float32)
        gt_flow = gt_coords - build_initial_coords_tensor(shape, init_xyz).squeeze(0).permute(1, 2, 0).cpu().numpy()
        return gt_coords, gt_flow

    gt_flow_path = os.path.join(DATA_DIR, f"{sample_name}_gt_flow.npy")
    if not os.path.exists(gt_flow_path):
        init_coords = build_initial_coords_tensor(shape, init_xyz).squeeze(0).permute(1, 2, 0).cpu().numpy()
        print(
            f"No ground-truth coordinates found for {sample_name}; "
            "using the flat initialization plane as the visualization comparison."
        )
        return init_coords.astype(np.float32), np.zeros((*shape, 3), dtype=np.float32)

    gt_flow = np.load(gt_flow_path).astype(np.float32)
    init_coords = build_initial_coords_tensor(shape, init_xyz).squeeze(0).permute(1, 2, 0).cpu().numpy()
    gt_coords = init_coords + gt_flow
    return gt_coords, gt_flow


def _plot_triplet(fig, axes, start_col, title_prefix, maps_left, maps_right, labels):
    for row, (left_map, right_map, label) in enumerate(zip(maps_left, maps_right, labels)):
        vabs = max(np.abs(left_map).max(), np.abs(right_map).max(), 1e-3)
        last_im = None
        for offset, (data, title) in enumerate(((left_map, "Predicted"), (right_map, "Ground truth"))):
            ax = axes[row, start_col + offset]
            last_im = ax.imshow(data, cmap="RdBu_r", vmin=-vabs, vmax=vabs, aspect="equal")
            ax.set_title(f"{title_prefix} {title} — {label}", fontsize=9)
            ax.axis("off")
        cbar = fig.colorbar(last_im, ax=axes[row, start_col:start_col + 2], fraction=0.03, pad=0.015)
        cbar.set_label("voxels")


def _grid_indices(length, stride):
    indices = list(range(0, length, stride))
    if indices[-1] != length - 1:
        indices.append(length - 1)
    return indices


def _make_plotly_grid_traces(coords, stride=50, show_legend=False):
    row_lines = _grid_indices(coords.shape[0], stride)
    col_lines = _grid_indices(coords.shape[1], stride)
    traces = []

    for line_idx, row_idx in enumerate(row_lines):
        pts = coords[row_idx, :, :]
        traces.append(go.Scatter3d(
            x=pts[:, 1],
            y=pts[:, 0],
            z=pts[:, 2],
            mode="lines",
            line={"color": "red", "width": 4},
            hoverinfo="skip",
            name="horizontal query-grid lines",
            legendgroup="grid_h",
            showlegend=show_legend and line_idx == 0,
        ))
    for line_idx, col_idx in enumerate(col_lines):
        pts = coords[:, col_idx, :]
        traces.append(go.Scatter3d(
            x=pts[:, 1],
            y=pts[:, 0],
            z=pts[:, 2],
            mode="lines",
            line={"color": "green", "width": 4},
            hoverinfo="skip",
            name="vertical query-grid lines",
            legendgroup="grid_v",
            showlegend=show_legend and line_idx == 0,
        ))
    return traces


def _axis_ranges(coords):
    return {
        "x": [float(coords[:, :, 1].min()), float(coords[:, :, 1].max())],
        "y": [float(coords[:, :, 0].min()), float(coords[:, :, 0].max())],
        "z": [float(coords[:, :, 2].min()), float(coords[:, :, 2].max())],
    }


def _sample_volume_intensity(volume_path, coords):
    vol_np = np.load(volume_path).astype(np.float32)
    st = SpatialTransformerCoords3D(vol_np.shape)
    vol_t = torch.from_numpy(vol_np).permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
    coords_t = torch.from_numpy(coords).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
    with torch.no_grad():
        sampled = st(vol_t, coords_t)
    return sampled.squeeze().cpu().numpy()


def _make_plotly_surface_trace(coords, intensities, cmin, cmax, show_scale=False):
    return go.Surface(
        x=coords[:, :, 1],
        y=coords[:, :, 0],
        z=coords[:, :, 2],
        surfacecolor=intensities,
        colorscale="Gray",
        cmin=float(cmin),
        cmax=float(cmax),
        showscale=show_scale,
        colorbar={"title": "intensity"} if show_scale else None,
        hovertemplate="col=%{x:.2f}<br>row=%{y:.2f}<br>depth=%{z:.2f}<extra></extra>",
        name="sampled volume intensity",
        showlegend=False,
    )


def _write_interactive_grid_html(
    out_path,
    pred_coords,
    gt_coords,
    pred_intensities,
    gt_intensities,
    pred_plane_text,
    gt_plane_text,
    stride=50,
):
    cmin = min(float(pred_intensities.min()), float(gt_intensities.min()))
    cmax = max(float(pred_intensities.max()), float(gt_intensities.max()))
    pred_ranges = _axis_ranges(pred_coords)
    gt_ranges = _axis_ranges(gt_coords)
    shared_camera = {
        "eye": {"x": -1.6, "y": -1.1, "z": 0.8},
        "up": {"x": 0.0, "y": 0.0, "z": 1.0},
        "center": {"x": 0.0, "y": 0.0, "z": 0.0},
    }
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("Predicted 3D Grid", "Ground Truth 3D Grid"),
        horizontal_spacing=0.04,
    )

    fig.add_trace(
        _make_plotly_surface_trace(pred_coords, pred_intensities, cmin, cmax, show_scale=True),
        row=1,
        col=1,
    )
    for trace in _make_plotly_grid_traces(pred_coords, stride=stride, show_legend=True):
        fig.add_trace(trace, row=1, col=1)

    fig.add_trace(
        _make_plotly_surface_trace(gt_coords, gt_intensities, cmin, cmax, show_scale=False),
        row=1,
        col=2,
    )
    for trace in _make_plotly_grid_traces(gt_coords, stride=stride, show_legend=False):
        fig.add_trace(trace, row=1, col=2)

    fig.update_layout(
        width=1500,
        height=820,
        margin={"l": 0, "r": 0, "t": 60, "b": 120},
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend={"orientation": "h", "x": 0.02, "y": 1.02},
        scene={
            "xaxis": {"title": "col", "range": pred_ranges["x"]},
            "yaxis": {"title": "row", "range": pred_ranges["y"]},
            "zaxis": {"title": "depth", "range": pred_ranges["z"]},
            "aspectmode": "data",
            "camera": shared_camera,
            "uirevision": "linked-camera",
        },
        scene2={
            "xaxis": {"title": "col", "range": gt_ranges["x"]},
            "yaxis": {"title": "row", "range": gt_ranges["y"]},
            "zaxis": {"title": "depth", "range": gt_ranges["z"]},
            "aspectmode": "data",
            "camera": shared_camera,
            "uirevision": "linked-camera",
        },
        annotations=list(fig.layout.annotations) + [
            {
                "xref": "paper",
                "yref": "paper",
                "x": 0.23,
                "y": -0.08,
                "text": pred_plane_text.replace("  ", "<br>"),
                "showarrow": False,
                "align": "left",
                "font": {"family": "monospace", "size": 11},
            },
            {
                "xref": "paper",
                "yref": "paper",
                "x": 0.77,
                "y": -0.08,
                "text": gt_plane_text.replace("  ", "<br>"),
                "showarrow": False,
                "align": "left",
                "font": {"family": "monospace", "size": 11},
            },
        ],
    )

    post_script = """
var gd = document.getElementById('{plot_id}');
var syncing = false;
gd.on('plotly_relayout', function(eventData) {
  if (syncing) return;
  if (eventData['scene.camera']) {
    syncing = true;
    Plotly.relayout(gd, {'scene2.camera': eventData['scene.camera']}).then(function() {
      syncing = false;
    }).catch(function() {
      syncing = false;
    });
  } else if (eventData['scene2.camera']) {
    syncing = true;
    Plotly.relayout(gd, {'scene.camera': eventData['scene2.camera']}).then(function() {
      syncing = false;
    }).catch(function() {
      syncing = false;
    });
  }
});
"""
    pio.write_html(
        fig,
        file=out_path,
        include_plotlyjs=True,
        full_html=True,
        auto_open=False,
        post_script=post_script,
    )


def main():
    args = parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    gt_sample_name = args.gt_sample_name or args.sample_name

    pred_coords, pred_residual, pred_plane, init_xyz = _load_predicted(args.sample_name)
    gt_coords, gt_flow = _make_gt_coords(gt_sample_name, pred_coords.shape[:2], init_xyz)
    gt_plane, _, gt_residual = _fit_numpy_coords(gt_coords)

    labels = ["row axis", "col axis", "depth axis"]
    pred_abs_maps = [pred_coords[:, :, 0], pred_coords[:, :, 1], pred_coords[:, :, 2]]
    gt_abs_maps = [gt_coords[:, :, 0], gt_coords[:, :, 1], gt_coords[:, :, 2]]
    pred_res_maps = [pred_residual[:, :, 0], pred_residual[:, :, 1], pred_residual[:, :, 2]]
    gt_res_maps = [gt_residual[:, :, 0], gt_residual[:, :, 1], gt_residual[:, :, 2]]

    fig, axes = plt.subplots(3, 4, figsize=(18, 6.2), constrained_layout=True)
    fig.suptitle(f"Absolute and residual sampling coordinates ({args.sample_name})", fontsize=14)
    _plot_triplet(fig, axes, 0, "Absolute", pred_abs_maps, gt_abs_maps, labels)
    _plot_triplet(fig, axes, 2, "Residual", pred_res_maps, gt_res_maps, labels)

    fig.text(0.02, 0.02, f"Pred plane: {plane_params_to_string(pred_plane)}",
             fontsize=8, family="monospace")
    fig.text(0.02, 0.005, f"GT plane:   {plane_params_to_string(gt_plane)}",
             fontsize=8, family="monospace")

    out_path = os.path.join(FIG_DIR, f"{args.sample_name}_grid.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")
    print(f"Pred plane: {plane_params_to_string(pred_plane)}")
    print(f"GT plane:   {plane_params_to_string(gt_plane)}")

    for pred_map, gt_map, label in zip(pred_abs_maps, gt_abs_maps, labels):
        err = pred_map - gt_map
        print(f"absolute {label:10s}  pred=[{pred_map.min():.1f}, {pred_map.max():.1f}]  "
              f"gt=[{gt_map.min():.1f}, {gt_map.max():.1f}]  mae={np.abs(err).mean():.3f}")
    for pred_map, gt_map, label in zip(pred_res_maps, gt_res_maps, labels):
        err = pred_map - gt_map
        print(f"residual {label:10s}  pred=[{pred_map.min():.1f}, {pred_map.max():.1f}]  "
              f"gt=[{gt_map.min():.1f}, {gt_map.max():.1f}]  mae={np.abs(err).mean():.3f}")

    pred_intensities = _sample_volume_intensity(args.volume_path, pred_coords)
    gt_intensities = _sample_volume_intensity(args.volume_path, gt_coords)
    out_path_3d = os.path.join(FIG_DIR, f"{args.sample_name}_grid3d.html")
    _write_interactive_grid_html(
        out_path_3d,
        pred_coords,
        gt_coords,
        pred_intensities,
        gt_intensities,
        plane_params_to_string(pred_plane),
        plane_params_to_string(gt_plane),
    )
    print(f"Saved {out_path_3d}")


if __name__ == "__main__":
    main()
