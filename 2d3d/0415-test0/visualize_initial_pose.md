# Visualize the initial pose

Run after saving the initial pose, including before any deformation training. A 2D or singleton-channel reference has one reference panel. A channel-first stack has one panel per channel in file order. The right panel shows the source volume sampled at the saved rigid plane with the same trilinear interpolation and border padding used by training. All panels use reference pixel coordinates and independently scaled grayscale intensities.

From `0415-test0`, run either the default simulation example or the prepared Xenium pair.

```bash
./visualize_initial_pose.sh

./visualize_initial_pose.sh \
  --volume_path data/xenium_0040243_3B_volume.npy \
  --reference_path data/xenium_0040243_3B_ref.npy
```

The standalone Python script takes the same two input paths. The wrapper accepts a `PYTHON_BIN` environment override. It reads `data/<reference_stem>_initial_pose.npz` and writes `figure/<reference_stem>_initial_pose.png`, replacing the figure on reruns.

Pass the same `--normal_sign` and `--row_sign` used in pose estimation to
render its sign-specific initial pose file.
