# Estimate the initial cutting plane

Run from this directory after [preparing the Xenium inputs](../0414-inspects/prepare_xenium_train_input.md).
Use the wide MIND-only FFT search for the 3B reference fit.

```sh
python estimate_initial_pose.py \
  --volume_path data/xenium_0040243_3B_volume.npy \
  --reference_path data/xenium_0040243_3B_ref.npy \
  --fft_wide --fft_dice_weight 0
```

This regenerates `data/xenium_0040243_3B_ref_fft_mind_initial_pose.npz`.
[Benchmark preparation](prepare_benchmark.md) reads candidate 4 (index 3)
from that archive and computes the starts for the remaining cases.
The original silhouette shortlist in `data/xenium_0040243_3B_ref_initial_pose.npz`
defines the [manual annotation frame](annotate_landmarks.md). Keep it separate.

The six pose values are `(rx, ry, rz, p_row, p_col, p_depth)`. The first three are right-handed active rotations in radians about fixed row, column, depth axes, applied in that order. The last three give the absolute location of the reference center in volume voxels. The conversion helper applies the rotation to the centered unit pixel lattice. For a reference of shape (H, W), its sampling coordinates are

```text
coords[h,w] = p + (h - (H-1)/2) * e1 + (w - (W-1)/2) * e2
```

Here e1 and e2 are the rotated row and column axes, and n0 is their cross product. For zero angles and a nominal origin (x, y, z), return p = (x + (H-1)/2, y + (W-1)/2, z).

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

### Expanded search control

The default grids and earlier archives are unchanged. `--fft_diagonal` adds the four joint tilt offsets (±a, ±a) to the original center and four single-axis offsets at each local level, with a = 4° and then 2° under the defaults. For wider coverage pass `--prefilter_tilts -27 -18 -9 0 9 18 27`. This makes 49 prefilter normals or 169 independent first-pass frames under `--fft_wide`. The prefilter now computes its pooled CT once and reuses it across normals. Use [the stage benchmark](search_planes.md) to compare results without replacing the training initialization archive.

For [the two-pass experiment](fft_layers.md), `fft_search` accepts `level_start=1` with `FFTConfig(levels=2)`. It runs levels 1 and 2 only. The optional `layer_weights` sequence supplies a Dice weight per pass and `trace` records each beam, including the immediate parent and original seed ranks. Existing runs default to starting at level 0 with constant weights.

The [top-five pose benchmark](top5_pose.md) supplies an explicit normal bank to `initial_pose_candidates(..., normals=bank)`. The shared `hemisphere_normals(max_step_deg)` generator samples polar rings from the pole through the equator, scaling the number of azimuths with each ring’s circumference.
