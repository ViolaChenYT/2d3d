"""Pair manually selected Xenium and microCT landmarks."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button
import numpy as np
from scipy.spatial import cKDTree

DATA = Path(__file__).resolve().parent / "data"
SAMPLE = "xenium_0040243_3B"
RANK = 1
CURVE_SAMPLES = 32


def sample_curve(path, count=CURVE_SAMPLES):
    """Interpolate by distance along the stroke, preserving drawing direction."""
    points = np.asarray(path)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    targets = np.linspace(0, distance[-1], count)
    return np.column_stack([np.interp(targets, distance, axis) for axis in points.T])


def curve_error(pred,truth):
    """Symmetric mean closest-sample distance for each pair."""
    return np.array([.5*(cKDTree(p).query(q)[0].mean()+cKDTree(q).query(p)[0].mean())
                     for p,q in zip(pred,truth)])


def read_curves(saved):
    if "curve_offsets" not in saved:
        return []
    vertices = saved["curve_vertices"]
    offsets = saved["curve_offsets"]
    if (vertices.shape[1:] != (2,) or not np.isfinite(vertices).all()
            or offsets.ndim != 1 or len(offsets) % 2 != 1 or offsets[0] != 0
            or offsets[-1] != len(vertices) or np.any(np.diff(offsets) < 2)):
        raise ValueError("Invalid curve data")
    paths = [vertices[i:j].tolist() for i, j in zip(offsets, offsets[1:])]
    return [paths[i:i+2] for i in range(0, len(paths), 2)]


class Annotator:
    def __init__(self, images, path, sample, rank, pose):
        self.path = Path(path)
        self.meta = dict(sample=sample, rank=rank, pose=pose, shapes=[im.shape for im in images])
        self.pairs = []
        self.curves = []
        self.curve_mode = False
        if self.path.exists():
            with np.load(self.path) as saved:
                if any(not np.array_equal(saved[k], v) for k, v in self.meta.items()):
                    raise ValueError("Different sample, plane or image size. Choose another output.")
                boxes = saved["boxes"]
                if boxes.shape[1:] != (2, 4) or not np.isfinite(boxes).all():
                    raise ValueError("Invalid landmark boxes")
                self.pairs = boxes.tolist()
                self.curves = read_curves(saved)
        self.saved = self.snapshot()
        self.pending = self.drag = None
        self.history = []
        self.fig, self.axes = plt.subplots(1, 2, figsize=(10, 8))
        self.fig.canvas.manager.set_window_title(f"{sample} · Manual landmarks")
        self.fig.subplots_adjust(left=.02, right=.98, bottom=.16, top=.91, wspace=.02)
        for ax, im, title in zip(self.axes, images, ("Xenium", f"microCT · pose {rank}")):
            ax.imshow(im, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
            ax.set_autoscale_on(False)
            ax.set_axis_off()
            ax.set_title(title, weight="bold")
        self.status = self.fig.text(.5, .955, "", ha="center", weight="bold")
        self.message = self.fig.text(.5, .107, "", ha="center", fontsize=10)
        self.buttons = []
        for i, (label, action) in enumerate([
            ("Cancel pick", self.cancel), ("Undo", self.undo), ("Save pairs", self.save),
            ("Draw curves", self.toggle)
        ]):
            button = Button(self.fig.add_axes([.11 + .2*i, .025, .18, .055]), label,
                            color="#a4e4d6" if i == 2 else "#e6edf4", hovercolor="#c4dafa")
            button.on_clicked(action)
            self.buttons.append(button)
        self.marks = []
        for name, callback in [("button_press_event", self.press),
                               ("motion_notify_event", self.move),
                               ("button_release_event", self.release),
                               ("key_press_event", self.key)]:
            self.fig.canvas.mpl_connect(name, callback)
        self.draw()

    def snapshot(self):
        return self.pairs.copy(), self.curves.copy()

    @property
    def active(self):
        return self.curves if self.curve_mode else self.pairs

    def toggle(self, event=None):
        if self.pending is not None or self.drag:
            return self.draw("Finish or cancel the current pair before switching modes.")
        self.curve_mode = not self.curve_mode
        self.buttons[-1].label.set_text("Points / boxes" if self.curve_mode else "Draw curves")
        self.draw()

    def draw(self, message=""):
        for artist in self.marks:
            artist.remove()
        self.marks.clear()
        pending = [[self.pending]] if self.pending is not None else []
        paths = self.curves + (pending if self.curve_mode else [])
        for i, pair in enumerate(paths, 1):
            color = "#ffcf4a" if len(pair) == 1 else "#ff8ce3"
            for ax, path in zip(self.axes, pair):
                y, x = np.asarray(path).T
                self.marks.extend(ax.plot(x, y, color=color, lw=2, marker="o", markevery=[0]))
                self.marks.append(ax.annotate(f"C{i}", (x[0], y[0]), xytext=(6, 6),
                    textcoords="offset points", color=color, weight="bold",
                    bbox=dict(boxstyle="round,pad=.15", fc="#132138", ec="none", alpha=.9)))
        rows = self.pairs + ([] if self.curve_mode else pending)
        for i, pair in enumerate(rows, 1):
            color = "#ffcf4a" if len(pair) == 1 else "#47ffe2"
            for ax, (r, c, bottom, right) in zip(self.axes, pair):
                x, y = (c+right)/2, (r+bottom)/2
                if bottom > r or right > c:
                    self.marks.append(ax.add_patch(Rectangle(
                        (c, r), right-c, bottom-r, fill=False, edgecolor=color, lw=1.4)))
                self.marks.extend(ax.plot(x, y, "+", color=color, ms=13, mew=2))
                self.marks.append(ax.annotate(str(i), (x, y), xytext=(6, 6),
                    textcoords="offset points", color=color, weight="bold",
                    bbox=dict(boxstyle="round,pad=.15", fc="#132138", ec="none", alpha=.9)))
        side = "Xenium" if self.pending is None else "microCT"
        state = "unsaved changes" if self.snapshot() != self.saved else "saved" if self.path.exists() else "new"
        action = "Trace" if self.curve_mode else "Select"
        self.status.set_text(f"{action} {side}   |   {len(self.pairs)} landmark pairs · "
                             f"{len(self.curves)} curve pairs   |   {state}")
        hint = ("Drag along each curve in the same direction   ·   Right-click a start dot to delete"
                if self.curve_mode else "Click a point or drag a box   ·   Right-click a center to delete")
        self.message.set_text(message or hint + "   ·   Save before closing")
        self.fig.canvas.draw_idle()

    def press(self, event):
        if event.inaxes not in self.axes or event.inaxes.get_navigate_mode():
            return
        side = int(event.inaxes is self.axes[1])
        if event.button == 3:
            if self.pending is not None:
                return self.cancel()
            if self.active:
                if self.curve_mode:
                    centers = np.array([pair[side][0] for pair in self.curves])
                else:
                    centers = np.array(self.pairs)[:, side].reshape(-1, 2, 2).mean(axis=1)
                pixels = event.inaxes.transData.transform(centers[:, ::-1])
                distances = np.linalg.norm(pixels - [event.x, event.y], axis=1)
                if distances.min() <= 12:
                    self.history.append(self.snapshot())
                    self.active.pop(distances.argmin())
                    self.draw()
            return
        if event.button != 1:
            return
        if side != int(self.pending is not None):
            return self.draw("Select the highlighted step above, or cancel the pending pick.")
        if self.curve_mode:
            self.stroke = []
            preview, = event.inaxes.plot([], [], color="#ffcf4a", lw=2)
            self.drag = event, preview
            self.move(event)
            return
        preview = event.inaxes.add_patch(Rectangle(
            (event.xdata, event.ydata), 0, 0, fill=False, edgecolor="#ffcf4a"))
        self.drag = event, preview

    def move(self, event):
        if self.drag and event.inaxes is self.drag[0].inaxes:
            start, preview = self.drag
            if self.curve_mode:
                h, w = start.inaxes.images[0].get_array().shape
                point = [np.clip(event.ydata, 0, h-1), np.clip(event.xdata, 0, w-1)]
                if not self.stroke or self.stroke[-1] != point:
                    self.stroke.append(point)
                    preview.set_data(*np.asarray(self.stroke).T[::-1])
                    self.fig.canvas.draw_idle()
                return
            preview.set_width(event.xdata - start.xdata)
            preview.set_height(event.ydata - start.ydata)
            self.fig.canvas.draw_idle()

    def release(self, event):
        if not self.drag:
            return
        start, preview = self.drag
        if self.curve_mode:
            self.move(event)
        self.drag = None
        preview.remove()
        if event.inaxes is not start.inaxes:
            return self.draw("Release inside the image to finish a selection.")
        if self.curve_mode:
            if len(self.stroke) < 2:
                return self.draw("Drag to trace a curve, then release.")
            return self.accept(self.stroke)
        height, width = start.inaxes.images[0].get_array().shape
        end = start if np.hypot(event.x-start.x, event.y-start.y) < 4 else event
        r, b = sorted(np.clip([start.ydata, end.ydata], 0, height-1))
        c, d = sorted(np.clip([start.xdata, end.xdata], 0, width-1))
        self.accept([r, c, b, d])

    def accept(self, selection):
        if self.pending is None:
            self.pending = selection
        else:
            self.history.append(self.snapshot())
            self.active.append([self.pending, selection])
            self.pending = None
        self.draw()

    def cancel(self, event=None):
        if self.drag:
            self.drag[1].remove()
            self.drag = None
        else:
            self.pending = None
        self.draw()

    def undo(self, event=None):
        if self.drag or self.pending is not None:
            return self.cancel()
        if self.history:
            self.pairs, self.curves = self.history.pop()
        self.draw()

    def key(self, event):
        if event.key == "escape":
            self.cancel()
        elif event.key in ("backspace", "ctrl+z", "cmd+z"):
            self.undo()

    def save(self, event=None):
        if self.pending is not None or self.drag:
            return self.draw("Finish or cancel the current selection before saving.")
        boxes = np.asarray(self.pairs, dtype=float).reshape(-1, 2, 4)
        centers = (boxes[:, :, :2] + boxes[:, :, 2:]) / 2
        paths = [path for pair in self.curves for path in pair]
        vertices = np.concatenate(paths) if paths else np.empty((0, 2))
        offsets = np.cumsum([0] + [len(path) for path in paths])
        samples = np.array([sample_curve(path) for path in paths]).reshape(-1, CURVE_SAMPLES, 2)
        temp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
                temp = Path(f.name)
                np.savez(f, **self.meta, boxes=boxes, points1=centers[:, 0], points2=centers[:, 1],
                         curve_vertices=vertices, curve_offsets=offsets,
                         curves1=samples[::2], curves2=samples[1::2])
            temp.replace(self.path)
        except OSError as exc:
            return self.draw(f"Save failed · {exc}")
        finally:
            if temp:
                temp.unlink(missing_ok=True)
        self.saved = self.snapshot()
        self.draw(f"Saved all pairs to {self.path.name}")
        print(self.path, flush=True)


def annotate(sample=SAMPLE, rank=RANK, output=None):
    from estimate_initial_pose import Pose, sample_volume_at_pose
    from semantic_align import Params, norm01, xenium_density

    ref = np.load(DATA / f"{sample}_ref.npy").astype("f")
    volume = np.load(DATA / f"{sample}_volume.npy", mmap_mode="r")
    with np.load(DATA / f"{sample}_ref_initial_pose.npz") as shortlist:
        poses = shortlist["candidate_poses"]
    if not 1 <= rank <= len(poses):
        raise ValueError(f"Choose a pose rank from 1 to {len(poses)}")
    pose = poses[rank-1]
    plane = sample_volume_at_pose(volume, Pose.from_6dof(pose), ref.shape)
    images = xenium_density(ref, Params())[0], norm01(plane)
    path = output or DATA / f"{sample}_manual_pose_{rank}.npz"
    return Annotator(images, path, sample, rank, pose)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default=SAMPLE)
    parser.add_argument("--pose", type=int, default=RANK)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    editor = annotate(args.sample, args.pose, args.output)
    plt.show()
