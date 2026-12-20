# Matching Xenium and microCT contours

[Run the notebook](contour_match.ipynb) in the project environment. It reconstructs the two edge masks at the saved pose, calls the library directly, compares automatic and point-guided matching, and measures errors against the original annotations. The seven curves never enter the fit. The guided run uses all seven manual point pairs. No rectangular image patches are extracted.

This is a historical contour matching experiment. The [current registration methods](registration_methods.tex) describe the final FFT4 and neural field procedure. Figures from this earlier experiment are in figure/xenium_0040243_3B_manual_pose_1_contours. Inputs, assigned arcs, fitted maps and the per-curve error table are in data/ with prefix xenium_0040243_3B_manual_pose_1_. CSV rows follow C1 through C7.

To repeat the matching stage after running the notebook, use the following commands from this directory.

```sh
python contour_match.py data/xenium_0040243_3B_manual_pose_1_inputs.npz --output data/xenium_0040243_3B_manual_pose_1_automatic.npz
python contour_match.py data/xenium_0040243_3B_manual_pose_1_inputs.npz --guided --radius 65 --tolerance 40 --output data/xenium_0040243_3B_manual_pose_1_guided.npz
```

Each result contains left and right arrays of shape (matches, 21, 2) in native traversal order. The middle samples correspond. The traversal directions may differ. The 2 by 3 transform is the base map in row-column coordinates. Use predict with the same Settings to include local corrections. Bandwidth affects prediction only. Counts give source and target arc totals, candidate count, first-choice inliers and assigned pairs. These assignments are hypotheses. Do not interpret them as verified anatomical labels.
