# Plot the FFT4 registration stages

Show the original Xenium intensities in the full expanded training frame, the rigid microCT plane used to initialize optimization, and the final deformation. The two CT panels share one display window and one legend. A one-pixel dilation and dark halo improve visibility of the fixed Xenium edges for display only.

From the repository root run

```sh
./2d3d/0415-test0/plot_fft4_stages.sh
```

From this directory with the project environment activated run

```sh
python plot_fft4_stages.py --dpi 180 --output figure/fft4_7030_stages.png
```

The launcher accepts the same options. Set `PYTHON_BIN` to override the default local cos429 interpreter.

The script uses the 3B sample under `data/xenium_0040243_3B`. It reads the prepared reference, the aligned Xenium average and original TIFF recorded in the preparation metadata, candidate 4 in `_ref_fft_mind_initial_pose.npz`, and the MJB field and crop offset from `data/fft4_7030_fields.npz`. Candidate 4 is the actual optimization start. The final field used 70% Edge MIND, 30% standard MSE, bending weight 1 and Jacobian weight 2.5 for 200 steps. The script does not retrain.

The output is `figure/fft4_7030_stages.png`. The command also reports whole-slide medians and means for 7 points and 7 curves from `_manual_pose_1.npz`, projected onto the annotated CT plane. Only the evaluation removes the 50 additional Xenium columns on either side. Pink marks border sampling outside the CT volume.
