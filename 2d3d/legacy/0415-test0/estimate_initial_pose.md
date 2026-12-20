# Estimate the initial cutting plane

Run this step once the source volume and reference image share the prepared voxel frame. For simulation, use the generated sample as the reference. For Xenium, use the volume and reference written by `prepare_xenium_train_input.py`.

From `0415-test0`, run the default nonlinear simulation sample or override its inputs for Xenium.

```bash
./estimate_initial_pose.sh

./estimate_initial_pose.sh \
  --volume_path data/xenium_0040243_3B_volume.npy \
  --reference_path data/xenium_0040243_3B_ref.npy --init_z 100
```

The wrapper defaults to the mm312 Python executable. Set `PYTHON_BIN` to use another environment. The standalone Python entry point requires `--volume_path` and `--reference_path`.

## Initial pose from silhouettes

The estimator ranks the existing prefilter's candidates by silhouette IoU and stores rank 1 as the standalone initial plane. Training screens the saved shortlist with deformation updates to select its starting candidate for continued optimization. It searches all candidate depths. The optional nominal origin is stored as metadata. An empty shortlist raises an error before writing an artifact.

For a simulation reference the mask comes from thresholding and cleaning the image (channel mean for a stack). For a prepared Xenium `*_ref.npy` with its companion `*_prep.npz`, the CLI reconstructs the native tissue mask and applies the saved rough affine and crop. Pass `--reference_mask_path` to supply a prepared binary mask for another modality. In Python, use `estimate_initial_pose(volume, reference, reference_mask=mask)` for the same search.

Both the estimation CLI and on-demand training accept `--prefilter_threshold` (80), `--prefilter_spacing` (automatically chosen to span the volume diagonal in about 96 steps), `--prefilter_tilts` (−18, 0, 18 degrees on each tilt axis), `--prefilter_area_tol` (0.35), and `--prefilter_top_k` (10). Input arrays must already have matching spatial pitch. Use `match_spacing` before saving a native reference with a different pitch.

The six pose values are `(rx, ry, rz, p_row, p_col, p_depth)`. The first three are right-handed active rotations in radians about fixed row, column, depth axes, applied in that order. The last three give the absolute location of the reference center in volume voxels. The conversion helper applies the rotation to the centered unit pixel lattice. For a reference of shape (H, W), its sampling coordinates are

```text
coords[h,w] = p + (h - (H-1)/2) * e1 + (w - (W-1)/2) * e2
```

Here e1 and e2 are the rotated row and column axes, and n0 is their cross product. For zero angles and a nominal origin (x, y, z), return p = (x + (H-1)/2, y + (W-1)/2, z).

## Saved pose

Once the estimator returns a pose, the command replaces `data/<reference_stem>_initial_pose.npz` atomically. It stores all retained `candidate_poses` and `candidate_ious` in rank order, the selected `pose6d`, the plane vectors `p, e1, e2, n0`, the nominal `init_xyz` (an empty numeric array when omitted), and the reference and volume shapes. Use distinct reference stems for different pairs. Rerun the standalone estimator to refresh the saved result after changing the method, input data, or nominal origin. Deformation code can call `load_initial_coords(path, volume_shape, reference_shape)` to obtain the absolute float32 (H, W, 3) grid.

## Interactive inspection and slicing

Open `estimate_initial_pose.ipynb` for the prepared Xenium example or select the simulation preset. It shows each reference channel, the nominal and editable trial sections, silhouette masks, MIND descriptors, and the available output plane. The final panel displays the top ten saved candidates (or runs a ten-candidate search), with reference-mask outlines, silhouette scores, depths, and a six-DOF table. It also saves a preview under `figure/<reference_stem>_10_initial_candidates.png`.

`Pose.from_6dof(values)` and `Pose.from_plane(fields)` construct a center and rotation. Use `as_6dof()` and `as_plane()` to convert back. Euler angles can have equivalent parameterizations, so compare rotation matrices when checking a round trip.

`sample_volume_at_pose(volume, pose, reference_shape)` returns a float32 plane with shape (H,W). The affine sampler visits one output plane using trilinear interpolation and nearest-border extension, including for oblique planes. Pass a NumPy volume opened with `mmap_mode="r"` to avoid an eager volume copy. Training continues to use its differentiable tensor sampler.

## Prefilter benchmark

The notebook’s prefilter section samples five known slices from a sixfold-decimated prepared volume and calls `prefilter` on each with the same nine normals. Each row of five matches includes silhouette outlines in reference coordinates. The table records coarse and rendered mask IoU, center and depth errors in benchmark voxels, unsigned plane-normal error and full rotation error. Subfunction checks exercise an asymmetric mirrored mask, integer-volume interpolation and rotated-grid conventions.

The prefilter compares cleaned tissue areas at its search resolution and ranks by raster IoU, including query pixels mapped outside the section. The output shift refers to the full query center. Rotated intensity sections use integer voxel spacing and zero outside the volume. Working coordinate grids are sampled in slabs; the scalar rotated stack still occupies O(S³) memory for a cube of side S. NMS suppresses nearby depths separately per normal.

## Reference spacing and Stage 1 masks

Call `match_spacing(image, mask, pixel_size_mm, voxel_size_mm)` before searching with a native reference. Both pitches must use the same physical units and each must be isotropic. It preserves the image center, uses bilinear interpolation for intensities and nearest-neighbor interpolation for the binary mask, and supports channel-first images. The resulting reference grid has one pixel per volume voxel. The prefilter’s `spacing` argument independently controls its coarse search stride. Prepared Xenium inputs have already been warped onto the volume grid and need only the identity spacing conversion.

The notebook reconstructs the native moving and fixed masks using the rough aligner’s preprocessing, saved affine, and preparation metadata before cropping them into training coordinates. It compares their centroids against the saved affine metadata and checks the nominal trial CT mask against the full-section mask. For an oblique trial it segments the corresponding full CT plane before cropping.

### Known orientation signs

Use `--normal_sign 1 --row_sign 1` when the oriented section normal points
toward increasing volume depth and increasing image rows point toward
increasing volume rows. Each sign can be -1, 0 (either), or 1. The search
checks the composed volume-space orientation of each principal-axis flip
before scoring silhouette overlap. The signs alone specify neither the tilt
angle nor the section center. Constrained pose filenames include both signs.

## FFT rigid search

Run the wide MIND-only variant used in the benchmark with the project Python.

```sh
python estimate_initial_pose.py \
  --volume_path data/xenium_0040243_3B_volume.npy \
  --reference_path data/xenium_0040243_3B_ref.npy \
  --fft_wide --fft_dice_weight 0
```

The original silhouette method remains the default. The FFT paths write separate files, so the original pose and manual annotation frame stay intact. Pass the saved geometry to train.py with `--initial_pose_path data/xenium_0040243_3B_ref_fft_mind_initial_pose.npz`. Training screens the four returned candidates. The evaluation here uses rank one before training. Training can also estimate missing poses with the FFT flags. Run the estimator again after changing settings because cached training paths do not encode every parameter.

### Search geometry

- --fft starts at the silhouette shortlist. Its first stage checks nearby depths, in-plane angles and translations. The prefilter has already assigned the possible flips.
- --fft_wide bypasses the silhouette shortlist. It searches the supplied prefilter tilt values and adjacent midpoints on both axes. By default this gives 25 oriented frames. Each uses the full projected depth range, five angles from -8 to 8 degrees and four row/column sign combinations with a right-handed normal. The translation window defaults to eight coarse cells either side of the centered location. It is a bounded angular search, not exhaustive over all rotations.
- At each subsequent level the grid spacing approximately halves. Test the current normal and four tilts about its local axes, with five in-plane angles per tilt. The default levels use 12, 6 and 3 voxel spacing on the example volumes. Suppress neighboring maxima in 3D and near-duplicate poses using center and rotation separation. Keep four candidates by default. Each pose maps the true reference center to a point in the original volume. Scale is fixed.

For each orientation use an average-pooled intensity slab and the shared 2D MIND descriptor. Each CT depth is a batch element. For each query rotation cache the volume transforms across translations. The reference rotates about its center. The masked squared error expands into a constant, an FFT cross term and the CT energy correlated with the mask. The tissue mask is binary. At least 85% of its pixels must fall within volume bounds. Outside samples have zero descriptor and still contribute to error. Only valid translations are read, so padding to at least the slab size suffices in the wide first pass. The other passes use full linear padding.

The score is (1-w) times one minus mean squared descriptor error per channel, plus w times Dice. The Dice denominator counts CT tissue in the sampled slab canvas. --fft_dice_weight defaults to 0.25. A value of zero keeps foreground masking and volume coverage checks. The local four-channel MIND descriptor replaces the learned encoders of Brandstätter et al., *From a Billion Poses to One*, sections 3.1 and 3.2 and Appendix D. The search has no deformation, learned encoders, block voting or manual inputs.

| Option | Default | Meaning |
|---|---:|---|
| --fft_shift | 8 | In-plane search radius in grid cells, capped at four after level one |
| --fft_depth | 3 | Depth radius in cells for local passes |
| --fft_angle | 8 | Initial angular radius in degrees, halved per level |
| --fft_min_overlap | 0.85 | Minimum fraction of query tissue inside the volume |
| --fft_levels | 3 | Number of resolution levels |
| --fft_beam | 4 | Maximum candidates retained per level |

The CLI uses suffixes _fft_initial_pose, _fft_wide_initial_pose or _fft_mind_initial_pose (wide with zero Dice). candidate_fft_scores gives the ranking score. candidate_ious is the actual grid IoU and seed_ranks identifies the original silhouette rank or zero for wide search. Run [the benchmark notebook](fft_initial_pose.ipynb) with recompute enabled to regenerate all comparisons. With the switch off it reads the saved poses. [Simulation metrics](data/fft_simulation.csv) and [Xenium metrics](data/fft_xenium.csv) are measured independently of the ranking objective.
