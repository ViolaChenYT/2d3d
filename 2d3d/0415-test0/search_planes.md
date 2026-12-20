# Global cutting-plane search

The goal is to distinguish errors in the silhouette shortlist, its FFT refinement, and the independent wide FFT used in the original pipeline. Run the [stage benchmark](global_pose.ipynb) before any deformation. The input conventions and underlying algorithms are in [estimate_initial_pose.md](estimate_initial_pose.md).

From `0415-test0` in the cos429 environment, run `python search_planes.py` to create or resume the full experiment. Then run `MPLBACKEND=Agg python evaluate_planes.py` and `MPLBACKEND=Agg python global_pose.py`. The latter generates all figures and the notebook. [Scoring](evaluate_planes.md) and [results](global_pose.md) are separate so labels cannot enter the search. Existing training initializations and the manual annotation frame stay untouched.

## Cases and controls

* **Q1–Q5** reproduce the five generated slices in the earlier `estimate_initial_pose.ipynb`. Take every sixth voxel along each axis of the prepared CT. Use its central row and column, image shape 180 × 176, zero outside, center depth fraction of the last voxel index, xy tilt followed in matrix notation by multiplication on the right by the z roll. The tuples (fraction, x°, y°, roll°) are (0.24, 0, 0, 0), (0.36, −18, 0, 14), (0.49, 12, −10, −21), (0.63, 0, 18, 32), (0.77, −9, 14, −36). Use stride 2 in reduced voxels. These test prefilter and seeded FFT only. The independent wide search's initial roll range excludes several generating rotations. The zero-padded archives have the prefix `zero_`.
* **rigid, nll0, nll1** use the full-scale controls from `fft_initial_pose.ipynb`. The first samples a 300 × 900 grid at (146, 462, 235) with xyz angles (7°, −11°, 5°) from `cropped_img.npy` using the original border padding. The others use saved warped images. Stride 12 matches the earlier full-scale FFT notebook. Evaluate global pose against the undeformed base planes.
* **Seven real sections** use the 0040243 channel average on the original 900 × 500 search crop, with the saved rough affine and native foreground mask. Use stride 12 for 3B and 20 for the other six, matching the archives for each section. All contrasts within a section use identical strides. Every base wide pose is checked against the prior archive, including the fourth-ranked pose used to train the MLP.

## Candidate generation

| Method | What changes |
|---|---|
| Prefilter 9 | Cross −18°, 0°, 18° on both axes. Keep ten silhouette IoU matches after depth suppression. |
| Prefilter 49 | Cross −27° to +27° in 9° steps. Includes the original nine normals. |
| Seeded FFT · base | Start from all ten original prefilter hits. Use MIND only. |
| Seeded FFT · 49 axial | Change only the seed list to the 49-normal prefilter. |
| Seeded FFT · expanded | Also add four diagonal joint tilts at each local refinement level. |
| Seeded FFT · + Dice | Same search with 75% MIND similarity and 25% foreground Dice at every FFT level. |
| Wide FFT · base | Bypass prefilter. Insert adjacent tilt midpoints for 25 initial frames. MIND only. |
| Wide FFT · expanded | Bypass prefilter. Use 169 initial frames (4.5° steps) and include diagonal local tilts. |

At each resolution, correlate the masked descriptor over translations and depth. Initial roll is sampled at −8°, −4°, 0°, 4°, 8° relative to each frame. Wide search enumerates four sign combinations at the first level and the full projected depth range. Seeded search inherits signs from each silhouette candidate and searches ±3 depth cells and ±8 translation cells initially. These are local windows around every seed, so the top prefilter hit need not be the winning parent. Both paths retain four distinct poses, halve the angular radius and approximate stride at successive levels, cap local translation radius at four cells and require 85% support. No pose is chosen by annotation or evaluation metric. The expanded grids test a combination of range and density. Only the full-scale seeded path separates the effect of changing local tilts from changing the seed list.

## Running subsets

`python search_planes.py --cases 0040243-7B --banks more` runs the expanded searches on 7B. `--controls-only` runs the prefilter and extra axial and mixed controls. `--recompute` refreshes matched archives. Each file in `data/global_pose/<case>/` saves ranked poses (Euler radians then center row, column, depth in search voxels), scores, coarse IoUs, original seed ranks (0 for no parent), stage time and settings. Existing results are reused when settings agree. Recompute if source data or code change. Default settings can be overridden with `--threads 3 --spacing 20 --small_spacing 2 --threshold 80 --top_k 10 --levels 3 --angle 8 --shift 8 --depth 3 --beam 4 --dice_weight 0 --mixed_weight 0.25 --area_tol 0.35 --min_overlap 0.85 --tilts -27 -18 -9 0 9 18 27`. `--axial-only` disables the expanded diagonal offsets. The published notebook expects the default configuration. Rerun defaults after custom experiments.
