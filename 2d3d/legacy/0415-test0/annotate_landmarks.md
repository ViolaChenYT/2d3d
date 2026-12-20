# Manually pair Xenium and microCT landmarks

From this directory run `./annotate_landmarks.sh` or open [the notebook](annotate_landmarks.ipynb) in a local cos429 kernel. Both open a Matplotlib window. The launcher uses the local cos429 Python by default. Set PYTHON_BIN to use another Python with the project dependencies and Tk.

```sh
./annotate_landmarks.sh --sample xenium_0040243_3B --pose 1
```

The editor reads the prepared reference, volume and candidate poses from data/ using the same one-based pose ranks and image normalization as compare_patches.ipynb. It displays the Xenium log density and sampled microCT plane.

1. Click a feature on the left or drag a rectangle around it. The pending selection appears in gold.
2. Mark its counterpart on the right. Both centers get the same number. Repeat as often as needed. Use the toolbar to zoom or pan, then toggle that tool off to resume marking.
3. Escape cancels a pick. Right-click near a completed center to delete its pair. Undo reverses the last change in this session. The remaining pairs are renumbered.
4. Click **Save pairs** before closing. The toolbar disk icon saves a picture only. Closing discards unsaved edits. Rerunning loads the saved pairs. Saving again replaces that file, including when you delete all pairs. Use `--output data/trial.npz` for a separate session.

The default file is `data/<sample>_manual_pose_<rank>.npz`. Each row in points1 (Xenium) corresponds to the same row in points2 (microCT). Coordinates are floating-point, zero-based (row, column) from the upper left of the original displayed arrays. CT coordinates lie on the sampled plane. The saved pose contains the original six parameters. boxes has shape (N, 2, 4) in image order with (top, left, bottom, right) in pixel coordinates. Clicks have identical corners. The file also stores sample, rank and shapes.

```python
import numpy as np
with np.load("data/xenium_0040243_3B_manual_pose_1.npz") as f:
    points1, points2 = f["points1"], f["points2"]
    boxes = f["boxes"]
```

## Corresponding curves

There is no fixed limit on either kind of pair. Select **Draw curves** and drag a continuous stroke on Xenium, then one on microCT. Start at corresponding endpoints and trace in the same direction. A dot marks the start of each curve. Right-click the dot in curve mode to remove the pair. Switch back with **Points / boxes**. Both modes share Undo and Save pairs.

The original strokes are stored as (row, column) vertices. Use `read_curves(saved)` from annotate_landmarks inside the np.load block to unpack curve_vertices and curve_offsets into pairs of variable-length paths. Earlier point-only files still open.

The arrays curves1 and curves2 each have shape (number of curves, 32, 2). Each stroke is sampled at equal fractions of its own arc length, including both endpoints. Correspondences between endpoints are approximate. Split a long curve at distinctive landmarks if those locations must line up precisely. Curve samples are kept separate from points1 and points2.
