# Aligning Xenium sections to microCT

**Registration benchmarks, loss ablations and multi-section evaluation** · [Executed notebook](evaluation_report.ipynb) · [Offline HTML report](evaluation_report.html) · [Result tables](data/evaluation_report/)

| Question | Main finding | Evidence |
|---|---|---|
| 1. How does it compare with existing methods? | The full method beat the tested external configurations on 3B projected error. ITK with custom NMI was stronger on the simulations. | One annotated development section and two simulated surfaces |
| 2. What helped? | The starting plane made the largest difference on 3B. With both penalties active, the blend lowered mean error by 6.46 px versus unit-weight MSE over ten seeds. Edge MIND's isolated contribution varied by seed. | Matched changes to the pose, model and loss |
| 3. What repeated across sections? | Refinement raised mean Dice from 0.790 to 0.879. Tissue NMI peaked on the rigid plane. Gene coherence was highest after refinement. | 30 full-resolution registrations across two series |

### The common input and output

**Input.** For real data, use a 900 × 600 crop of the rough-aligned Xenium channel average and a 1013 × 700 × 300 microCT crop from a different bee. The shared rough alignment uses TIFF depth 500. For simulations, use a CT-derived 300 × 900 image with a known mapping into the CT.

**Historical reference for the benchmark and loss study.** Take the fourth candidate from the wide FFT search using MIND similarity. We call this plane **FFT4**. A coordinate network learns a 3D displacement at every pixel, including motion normal to the plane. The reference run uses 200 updates at seed 42. Its loss combines **0.70 warped Edge MIND + 0.30 standardized MSE + 2.5 Jacobian penalty + 1.0 bending penalty**. The original archive calls this fit MJB. Section 3 uses the updated automatic top-five search and the same refinement loss.

**Output.** Every method returns an H × W × 3 coordinate map. Sampling the CT there produces a matched image. Interpolating the same map at 2D landmarks and cell centroids gives their 3D locations. On 3B, 20,195 of 20,197 centroids landed inside the crop. [Explore the mapped cells in 3D](figure/benchmark/cells_3B.html).

![3B input, FFT4 plane and refined CT image with Xenium edges](figure/fft4_best_stages.png)

**Figure 1. Registration of Xenium section 0040243-3B.** Cyan Xenium boundaries are overlaid on the initial rigid microCT plane and the surface after 200 training steps. Plum marks samples outside the CT volume.

### How to read the two error measures

Both measures ask where the registration sends a pixel. The difference is which coordinates we can verify. Lower is better in both cases.

| | Real Xenium 3B | Simulated W0 and W1 |
|---|---|---|
| Reference | Manual marks on one selected microCT plane | Known 3D position of every simulated pixel |
| Samples | 7 point pairs and 7 curve pairs | 300 × 900 = 270,000 pixels per image |
| Distance | Within the annotated plane, in pixels | Along all three CT axes, in voxels |
| Our result | 29.03 px | 7.80 voxels on W0 and 8.78 on W1 |

**Why the distinction matters.** Imagine a prediction displaced by 3 units along the plane’s rows, 4 along its columns and 12 perpendicular to it. On a unit-spaced grid the projected distance is √(3² + 4²) = **5 pixels**, while the full 3D distance is √(3² + 4² + 12²) = **13 voxels**. A prediction directly above a mark can score zero projected error at the wrong depth. The scores in the two columns therefore cannot be compared numerically.

## 1. Comparison with existing registration methods

### 1.1 End-to-end registration on Xenium 0040243-3B

We evaluate each method using its own registration procedure. No competing method receives a pose from our FFT search or from manual annotations. STalign uses automatic prefit, the ITK and TIRL configurations start at the image center, and histo2mri estimates its own pose. Our full pipeline includes FFT search and learned deformation.

All runs use the same source Xenium average and microCT crop. The Xenium image already underwent rough affine preprocessing at TIFF depth 500. This benchmark therefore starts from prepared images. Fitting resolutions, masks and optimization budgets vary. We score the resulting maps on the original Xenium grid.

**How projected error is computed.** The target marks were drawn on one reference microCT plane. We use the same plane for every method, regardless of the starting pose. The evaluator restores the original 900 × 500 annotation frame, projects the predicted 3D map orthogonally onto that plane and bilinearly interpolates the resulting row and column coordinates at each Xenium mark.

1. **Points.** Measure the straight-line distance in the plane from each projected point to its paired CT mark. Average the seven distances.
2. **Curves.** Sample each drawn curve at 64 equally spaced positions along its length. Map the Xenium samples into the reference plane. For each projected sample, find the nearest CT sample on the paired curve and average the distances. Repeat in reverse and average the two directions. Each of the seven curve pairs contributes equally, regardless of length.
3. **Combined mean.** Give the point mean and curve mean equal weight. For our method, (31.82 + 26.23) / 2 ≈ **29.03 px**. This measures agreement with the annotated structures in the plane. Independent 3D target coordinates would be needed to report anatomical 3D target registration error (TRE).

[Projection and interpolation](plot_fft4_stages.py) · [Curve distance](annotate_landmarks.py) · [Individual errors](data/benchmark/core.csv)

![End-to-end projected error on 3B](figure/benchmark/3B_end_to_end.png)

**Figure 2. End-to-end registration on 3B.** Each bar gives the equally weighted mean of projected point and curve errors. The proposed method achieved 29.03 px, compared with 216.29 px for STalign, the closest external method on this section.

**Our method reached 29.03 px.** STalign had the lowest external error at 216.29 px. These scores compare complete configurations. They cannot identify which stage explains the difference.

![Mean projected point and curve errors on 3B](figure/benchmark/3B_methods.png)

**Figure 3. Point and curve errors by method on 3B.** The table lists each initialization and the mean projected distances for seven point pairs and seven curve pairs. The final column weights the two annotation types equally. Lower values indicate closer agreement.

[Chart PDF](figure/benchmark/3B_end_to_end.pdf) · [Table PDF](figure/benchmark/3B_methods.pdf) · [LaTeX table](data/benchmark/3B_methods.tex) · [Means and medians CSV](data/evaluation_report/external.csv)

These results describe one development section and measure error projected onto a reference plane. They cannot establish 3D accuracy or generalize to other specimens. Fitting resolutions and budgets differ across methods. The historical choice of the fourth FFT candidate also leaves automatic pose selection untested here.

### Which methods did we compare, and where do they come from?

STalign, both ITK configurations and TIRL were tested on real and simulated images. The two new trials cover 3B only. The papers below describe the underlying methods or libraries. The implementation links show the exact settings used here.

**STalign 2.0 — spatial transcriptomics registration.** STalign estimates a global affine transform and a smooth deformation by integrating a velocity field. This is large deformation diffeomorphic metric mapping (LDDMM). We used the 3D volume-to-slice routine with a 3D velocity field, 5× block averaging and 5,000 iterations. We enabled automatic prefit. The planar network in Section 2 is the controlled test of in-plane motion.

[Clifton et al., STalign: Alignment of spatial transcriptomics data using diffeomorphic metric mapping, Nature Communications (2023)](https://www.nature.com/articles/s41467-023-43915-7) · [Our STalign run](run_external.py)

**SimpleITK MI — classical multimodal registration.** SimpleITK provides access to the ITK registration toolkit. Our configuration first rotates and translates the section, then allows scaling and shearing, then fits local displacements with cubic B-splines. Mattes mutual information (MI) rewards statistical dependence between image intensities even when corresponding tissue has different brightness in the two modalities. We used 5× block averaging and up to 60 updates per stage. The three-stage slice protocol was assembled for this benchmark.

[Lowekamp et al., The Design of SimpleITK, Frontiers in Neuroinformatics (2013)](https://doi.org/10.3389/fninf.2013.00045) · [Mattes et al., PET-CT image registration in the chest using free-form deformations, IEEE Transactions on Medical Imaging (2003)](https://pubmed.ncbi.nlm.nih.gov/12703765/) · [Our MI run](run_sitk.py)

**ITK + custom NMI — a second optimizer for the same transform families.** We used rigid, affine and cubic B-spline transformations with a custom PyTorch optimizer, 60 Adam updates per stage and export to SimpleITK. Normalized mutual information is the sum of the two individual intensity entropies divided by their joint entropy. The normalization was proposed to reduce sensitivity to changing image overlap. The cited paper introduces the criterion. Our implementation also changes the optimizer, so the difference between the two ITK rows cannot be attributed to normalization alone.

[Studholme, Hill and Hawkes, An overlap invariant entropy measure of 3D medical image alignment, Pattern Recognition (1999)](https://www.sciencedirect.com/science/article/pii/S0031320398000910) · [Our NMI run](run_nmi.py)

**TIRL adaptation — deformable slice-to-volume registration.** The Tensor Image Registration Library supports mapping individual histology sections into 3D MRI. We adapted its embedding, affine and MIND components to Xenium and microCT. After a rigid correction, nine control points can move in 3D. Thin-plate splines interpolate their displacements across the section. We used 10× block averaging and budgets of 84 and 336 objective evaluations. This configuration differs from the paper’s complete histology-to-MRI workflow.

[Huszar et al., Tensor image registration library: Deformable registration of stand-alone histology images to whole-brain post-mortem MRI data, NeuroImage (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10933796/) · [Our TIRL run](run_tirl.py)

**[histo2mri](https://github.com/spittayapong/histo2mri) — automatic slice-to-volume registration.** The default pipeline matches patches, estimates a plane and refines a curved surface. We used 4× downsampling along each axis, automatic masks and the axial orientation of the prepared crop. The CPU run retained 21 matches and reached the upper scale limit of 1.30. Its mean projected error was **248.61 px**. This is a first trial on microCT using a tool designed for MRI.

**[SliVo](https://github.com/Fouga/SliVo) — plane localization only.** The [MICCAI 2014 method](https://pubmed.ncbi.nlm.nih.gov/25333124/) matches SURF features and fits a plane with density-weighted RANSAC. The 4× trial retained 34 inliers among 66 matches. The plane tilted 23.25° from the axial plane and crossed the crop center at local depth 51.67 voxels. SliVo does not estimate the full in-plane Xenium correspondence. We exclude it from the projected error ranking. [Trial details](slice_trial.md)

**Ours — global search and a learned 3D displacement.** The FFT search supplies a rigid plane. A coordinate network predicts a three-component correction at every section pixel, allowing the surface to bend out of plane. MIND describes how similar local image patches are to neighboring patches. Our Edge MIND term adapts this idea to edge structure and combines it with standardized intensity error and geometric penalties. The paper below introduces MIND. The FFT search, Edge MIND combination and network are the project’s implementation. The FFT4 plane and the loss, initialization and geometry variants are internal controls.

[Heinrich et al., MIND: Modality independent neighbourhood descriptor for multi-modal deformable registration, Medical Image Analysis (2012)](https://pubmed.ncbi.nlm.nih.gov/22722056/) · [Our model and controls](run_benchmark.py) · [Edge MIND](edge_mind.py)

**Excluded method.** No verified xVI-LDDMM implementation for this task was identified, so it has no benchmark score.

[External protocol and versions](benchmark.md)

#### Inspect 3B image scores and external overlays

NMI uses each method’s in-bounds samples. Coverage is the percentage of Xenium tissue inside the CT. Fold counts negative projected areas and compression counts areas below 0.5. Bending is scaled by 10,000. The histo2mri map was interpolated from a coarse surface, which affects derivatives.

<!-- table:diagnostics -->

| Method | Start | NMI | Edge F1 | Cover % | Fold % | Compressed % | Bend × 10⁴ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STalign | Auto | 1.0704 | 0.367 | 100.00 | 0.00 | 0.00 | 0.00 |
| SimpleITK MI | Center | 1.0943 | 0.422 | 100.00 | 0.00 | 0.00 | 0.04 |
| ITK + custom NMI | Center | 1.0969 | 0.412 | 100.00 | 0.00 | 0.00 | 0.15 |
| TIRL adaptation | Center | 1.0557 | 0.259 | 100.00 | 0.00 | 0.00 | 0.01 |
| histo2mri | Auto | 1.0837 | 0.376 | 94.37 | 0.014670 | 2.74 | 216.22 |
| Ours | Internal FFT | 1.0939 | 0.435 | 100.00 | 0.00 | 0.82 | 7.66 |

<!-- end -->

The captions give mean projected errors in pixels. Cyan shows Xenium edges and burgundy marks locations outside the CT volume.

![Whole-section overlays for each end-to-end method](figure/benchmark/3B_end_overlays.png)

**Figure 4. Whole-section comparison on 3B.** Each method samples microCT at its predicted coordinates. The same cyan Xenium boundaries appear in every panel, and plum shows where the map extends beyond the CT crop.

### 1.2 Does the method recover a known 3D surface?

**Input and change.** Use two known nonlinear warps, W0 and W1, sampled from the CT. Repeat W1 with intensity transformed to one minus the square root of normalized intensity. This stresses contrast sensitivity while keeping geometry fixed. There are two distinct surfaces.

**Mean 3D registration error (voxels).** We know exactly where each simulated pixel was sampled in the volume. For every pixel, subtract its true 3D coordinate from its predicted coordinate. Compute the length of this difference vector first, then average the lengths so that opposite errors cannot cancel.

- **Per pixel** — distance = √(Δx² + Δy² + Δz²), where each Δ is the prediction minus the true coordinate along one CT axis.
- **Mean** — sum of the 270,000 distances divided by 270,000. Every pixel counts, including background and predictions outside the crop. On W0, 7.80 means the predicted location was 7.80 voxels away from its true location on average.
- **p95** — the 95th percentile of those distances. On W0, roughly 95% of our errors were at or below 28.67 voxels. The worst 5% can be much larger.

The reference here is the full **warped surface** saved in the `*_gt_coords.npy` files. The separate initial-pose experiment uses the underlying rigid plane as its reference. [Scoring code](eval_coords.py)

<!-- table:geometry -->

| Method | Start | W0 mean | W0 p95 | W1 mean | W1 p95 | Reversed mean | Reversed p95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STalign | Auto | 10.83 | 28.24 | 11.06 | 24.54 | 11.44 | 25.25 |
| SimpleITK MI | Center | 7.62 | 25.48 | 6.11 | 22.74 | 172.59 | 330.67 |
| ITK + custom NMI | Center | 5.20 | 20.42 | 4.91 | 18.88 | 4.85 | 18.14 |
| TIRL adaptation | Center | 13.69 | 32.84 | 8.25 | 18.85 | 8.40 | 19.48 |
| Ours | Internal FFT | 7.80 | 28.67 | 8.78 | 29.86 | 375.76 | 467.79 |

<!-- end -->

**Finding.** Centered ITK with custom NMI had the lowest mean error on W0, W1 and reversed W1. Under reversed contrast our mean error rose to **375.76 voxels** versus **4.85** for custom NMI. Only 40.22% of our grid remained inside the CT.

[Detailed simulation scores](data/evaluation_report/geometry.csv)

#### Inspect full simulation errors, plane orientation and coverage

Each table includes the external configurations and the component controls in Section 2. Position errors and offsets are in voxels. Angle is the unsigned angle between fitted plane normals. Offset measures center displacement along the true fitted normal. Inside measures the percentage of the whole lattice in the volume. Every predicted pixel contributes to the error even if outside.

**W0 · original contrast**

<!-- table:nll0 -->

| Variant | Mean | Median | p95 | Max | Angle ° | Offset vox | Inside % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STalign · Auto | 10.83 | 7.83 | 28.24 | 36.71 | 1.73 | 3.82 | 99.24 |
| SimpleITK MI · Center | 7.62 | 3.60 | 25.48 | 38.29 | 1.54 | 3.46 | 99.27 |
| ITK + custom NMI · Center | 5.20 | 2.12 | 20.42 | 37.68 | 1.45 | 0.30 | 97.13 |
| TIRL adaptation · Center | 13.69 | 10.58 | 32.84 | 43.34 | 1.58 | 5.35 | 97.25 |
| Global NCC | 2.29 | 0.99 | 10.13 | 42.82 | 0.64 | 0.91 | 98.47 |
| Full blend | 7.80 | 4.80 | 28.67 | 47.77 | 2.68 | 3.15 | 99.48 |
| 1.00 MSE | 2.26 | 0.94 | 9.49 | 44.01 | 0.55 | 0.59 | 98.50 |
| 0.30 MSE | 2.28 | 0.98 | 10.14 | 45.49 | 0.65 | 0.41 | 98.40 |
| 1.00 Edge MIND | 17.45 | 12.54 | 45.57 | 57.63 | 4.98 | 5.00 | 99.92 |
| 0.70 Edge MIND | 17.65 | 11.68 | 47.60 | 60.82 | 4.78 | 5.94 | 99.77 |
| No bending | 7.37 | 4.32 | 28.25 | 45.37 | 2.75 | 2.97 | 99.31 |
| No Jacobian | 7.80 | 4.80 | 28.67 | 47.77 | 2.68 | 3.15 | 99.48 |
| Neither penalty | 7.37 | 4.32 | 28.25 | 45.37 | 2.75 | 2.97 | 99.31 |
| Planar MLP | 13.05 | 8.05 | 43.97 | 62.26 | 5.07 | 6.93 | 99.69 |
| Flat + full loss | 13.15 | 4.64 | 66.50 | 98.22 | 5.41 | 11.10 | 96.80 |
| Rigid FFT4 | 19.60 | 17.24 | 42.57 | 51.04 | 5.07 | 7.28 | 98.33 |
| Flat plane | 38.93 | 34.31 | 74.51 | 91.92 | 10.83 | 2.61 | 100.00 |

<!-- end -->

**W1 · original contrast**

<!-- table:nll1 -->

| Variant | Mean | Median | p95 | Max | Angle ° | Offset vox | Inside % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STalign · Auto | 11.06 | 9.04 | 24.54 | 42.99 | 2.98 | 1.41 | 94.94 |
| SimpleITK MI · Center | 6.11 | 3.29 | 22.74 | 37.34 | 0.98 | 0.55 | 94.54 |
| ITK + custom NMI · Center | 4.91 | 2.13 | 18.88 | 43.77 | 0.82 | 0.18 | 96.01 |
| TIRL adaptation · Center | 8.25 | 6.96 | 18.85 | 48.89 | 1.09 | 1.23 | 96.72 |
| Global NCC | 3.19 | 1.37 | 13.19 | 43.72 | 0.16 | 0.70 | 97.53 |
| Full blend | 8.78 | 4.73 | 29.86 | 43.42 | 1.03 | 2.02 | 93.93 |
| 1.00 MSE | 3.34 | 1.28 | 14.91 | 45.14 | 0.45 | 0.94 | 97.48 |
| 0.30 MSE | 3.08 | 1.26 | 12.49 | 44.39 | 0.17 | 0.65 | 97.39 |
| 1.00 Edge MIND | 11.36 | 9.73 | 27.55 | 39.33 | 1.02 | 1.38 | 98.53 |
| 0.70 Edge MIND | 11.08 | 9.91 | 25.16 | 38.91 | 1.36 | 1.36 | 98.49 |
| No bending | 8.75 | 4.60 | 29.74 | 43.51 | 0.98 | 1.68 | 93.89 |
| No Jacobian | 8.78 | 4.73 | 29.86 | 43.42 | 1.03 | 2.02 | 93.93 |
| Neither penalty | 8.75 | 4.60 | 29.74 | 43.51 | 0.98 | 1.68 | 93.89 |
| Planar MLP | 20.04 | 12.98 | 74.38 | 115.98 | 1.62 | 8.43 | 88.22 |
| Flat + full loss | 27.39 | 20.79 | 70.99 | 93.12 | 6.45 | 8.32 | 91.17 |
| Rigid FFT4 | 19.60 | 19.19 | 36.32 | 41.73 | 1.62 | 8.37 | 95.64 |
| Flat plane | 38.93 | 40.25 | 65.20 | 83.47 | 10.02 | 1.17 | 100.00 |

<!-- end -->

**W1 · reversed contrast**

<!-- table:contrast -->

| Variant | Mean | Median | p95 | Max | Angle ° | Offset vox | Inside % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STalign · Auto | 11.44 | 9.29 | 25.25 | 43.49 | 3.07 | 1.20 | 94.80 |
| SimpleITK MI · Center | 172.59 | 165.08 | 330.67 | 425.05 | 5.08 | 13.23 | 57.66 |
| ITK + custom NMI · Center | 4.85 | 2.15 | 18.14 | 44.01 | 0.64 | 0.19 | 95.86 |
| TIRL adaptation · Center | 8.40 | 7.01 | 19.48 | 48.82 | 1.38 | 1.24 | 96.67 |
| Global NCC | 266.22 | 261.54 | 315.76 | 324.59 | 3.78 | 171.41 | 80.74 |
| Full blend | 375.76 | 396.01 | 467.79 | 511.30 | 4.76 | 75.42 | 40.22 |
| 1.00 MSE | 256.02 | 251.09 | 312.78 | 325.83 | 3.66 | 175.91 | 83.17 |
| 0.30 MSE | 235.66 | 245.05 | 298.92 | 335.05 | 21.77 | 162.76 | 76.92 |
| 1.00 Edge MIND | 24.32 | 21.24 | 61.83 | 82.04 | 3.26 | 9.75 | 97.26 |
| 0.70 Edge MIND | 26.87 | 23.03 | 69.03 | 96.44 | 2.61 | 8.61 | 97.69 |
| No bending | 365.05 | 398.75 | 466.46 | 536.62 | 14.75 | 52.51 | 41.33 |
| No Jacobian | 365.76 | 394.02 | 459.07 | 519.00 | 5.78 | 74.32 | 43.58 |
| Neither penalty | 371.02 | 400.12 | 466.00 | 517.77 | 14.07 | 56.06 | 42.66 |
| Planar MLP | 355.60 | 372.76 | 479.05 | 497.18 | 1.62 | 1.00 | 35.91 |
| Flat + full loss | 320.21 | 310.87 | 471.67 | 543.10 | 8.12 | 81.58 | 50.20 |
| Rigid FFT4 | 19.60 | 19.19 | 36.32 | 41.73 | 1.62 | 8.37 | 95.64 |
| Flat plane | 38.93 | 40.25 | 65.20 | 83.47 | 10.02 | 1.17 | 100.00 |

<!-- end -->

## 2. Ablations and component contributions

### 2.1 How much comes from initialization and curvature?

**Input and change.** On 3B at seed 42, start either from a flat plane at local depth 100 (TIFF 500) or from FFT4. Score each plane before and after the same 200-step refinement. In a separate FFT4 fit, project every displacement into the starting plane, leaving the loss unchanged.

**Output.** Compare projected point and curve errors in pixels. Points and Curves are means. The errors below are evaluated after training. Annotations never determine a checkpoint or the initialization of an individual fit.

<!-- table:stages -->

| Condition | Points | Curves | Combined ↓ | Point median | Curve median |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Flat plane | 255.07 | 250.76 | 252.91 | 166.79 | 286.15 |
| Flat + refinement | 252.04 | 241.35 | 246.70 | 188.19 | 261.87 |
| FFT4 plane | 37.72 | 33.67 | 35.69 | 36.86 | 23.35 |
| FFT4 + planar MLP | 35.89 | 33.08 | 34.48 | 22.59 | 27.22 |
| FFT4 + 3D MLP | 31.82 | 26.23 | 29.03 | 26.98 | 26.57 |

<!-- end -->

**Finding.** Replacing the unrefined flat plane with FFT4 reduced error by **217.22 px**. Our refinement reduced the mean from **35.69 to 29.03 px**. The unrefined plane retained a lower curve median than our full method. With equal training budgets the FFT4 start still led by 217.67 px. Allowing motion out of the plane gained **5.46 px** over planar refinement. The planar model had the better point median. The 3D model also lowered mean simulated error from 13.05 to 7.80 voxels on W0 and from 20.04 to 8.78 on W1.

### 2.2 Which combinations of image losses and penalties work best?

**Design.** Starting from the same rigid plane on 0040243-3B, fit three image objectives with and without both geometric penalties. Each fit uses the same 3D coordinate network, 200 Adam updates and seed 42. The rigid control has zero displacement. The two unregularized single-loss fits are new. The other five maps come from the archived runs. The projected errors use the same seven point pairs and seven curve pairs as Section 1.

**Full objective** = 0.30 × z-scored mean squared error + 0.70 × warped Edge MIND loss + 2.50 × Jacobian barrier + 1.00 × bending energy.

The single-loss rows use a data weight of 1.00. The mixed loss uses both data terms at the full objective’s weights. The Jacobian barrier penalizes projected grid-cell areas below 0.5 with a squared hinge. Bending energy penalizes second spatial derivatives of the displacement. These coefficients are fixed across all regularized rows.

![Xenium average, rigid plane and three objectives with and without regularization](figure/paper_ablation/alignments.png)

**Figure 5. Image losses and geometric penalties on 3B.** The first column shows the Xenium average and the starting rigid plane. The other columns compare MSE, Edge MIND and their weighted combination, with the Jacobian and bending penalties added in the bottom row. Cyan marks channel 1 boundaries.

![Projected error and percentage of grid cells compressed below half area](figure/paper_ablation/errors.png)

**Figure 6. Alignment error and local compression on 3B.** The left panel shows mean projected error. The right shows the percentage of grid cells with less than half their original projected area. The full objective reached 29.03 px error with 0.82% of cells below this threshold.

The first four numeric columns below are loss coefficients. Points, curves and mean are projected errors in pixels. Compressed cells have signed projected area below 0.5. Folds have negative area. Both percentages refer to the deformation grid.

<!-- table:loss_grid -->

| Condition | Edge MIND | MSE | Jacobian | Bending | Points | Curves | Mean ↓ | Compressed % | Fold % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rigid plane | 0.00 | 0.00 | 0.00 | 0.00 | 37.72 | 33.67 | 35.69 | 0.00 | 0.00 |
| MSE only | 0.00 | 1.00 | 0.00 | 0.00 | 40.98 | 32.51 | 36.74 | 1.53 | 0.012442 |
| Edge MIND only | 1.00 | 0.00 | 0.00 | 0.00 | 40.16 | 41.82 | 40.99 | 0.08 | 0.00 |
| Mixed loss only | 0.70 | 0.30 | 0.00 | 0.00 | 39.10 | 34.06 | 36.58 | 8.34 | 0.00 |
| MSE + penalties | 0.00 | 1.00 | 2.50 | 1.00 | 38.99 | 30.67 | 34.83 | 0.54 | 0.00 |
| Edge MIND + penalties | 1.00 | 0.00 | 2.50 | 1.00 | 37.38 | 41.39 | 39.38 | 0.00 | 0.00 |
| Full objective | 0.70 | 0.30 | 2.50 | 1.00 | 31.82 | 26.23 | 29.03 | 0.82 | 0.00 |

<!-- end -->

**Finding.** On this seed the full objective had the lowest projected error among these seven conditions, **29.03 px**. Adding both penalties to the mixed loss reduced the error by **7.56 px** and lowered strong compression from **8.34% to 0.82%**. With penalties, the blend improved on MSE by **5.80 px** and Edge MIND by **10.36 px**. Without penalties, none of the three learned deformations improved on the rigid plane. These are within-section comparisons. The next analysis checks sensitivity to training seed.

[Alignment PDF](figure/paper_ablation/alignments.pdf) · [Bar chart PDF](figure/paper_ablation/errors.pdf) · [Scores and weights](data/paper_ablation/comparison.csv) · [Reproduction guide](paper_ablation.md)

### Which individual loss components helped across seeds?

**Input and change.** Start from the same 3B FFT4 plane. Delete one term at a time, leaving the other weights fixed. We used ten matched training seeds (42, 7, 123, 0, 1, 2, 3, 4, 5 and 6). Each seed uses the same initial network weights across the full model and its controls. The results measure training variability on one section.

![Mean contribution of each loss term to projected error on 3B](figure/paper_ablation/term_gains.png)

**Figure 7. Contribution of each loss term on 3B.** Bars show the mean change in projected error when one term is removed across ten matched seeds. Positive values favor keeping the term. MSE and Edge MIND reduced mean error by 9.39 and 5.71 px, respectively.

[Vector PDF](figure/paper_ablation/term_gains.pdf) · [Per-seed gains, means, medians and sample standard deviations](data/evaluation_report/effects.csv)

**Finding.** MSE had the largest mean contribution (**9.39 px**), followed by Edge MIND (**5.71 px**) and bending energy (**1.83 px**). Edge MIND had a median gain of **3.64 px** and a sample standard deviation of **13.89 px**. Seed 5 contributed a gain of 43.29 px, pulling the mean upward. We retained that run. The effects depend on the other terms and cannot be summed.

The Jacobian barrier increased mean projected error by **0.13 px**. Its main benefit was geometric. Across the ten seeds it reduced the mean share of strongly compressed grid cells from **8.83% to 3.42%** and the mean folding rate from **0.0495% to 0.00%**.

[All matched fits](data/paper_ablation/matched_3b.csv) · [Ten-seed protocol](repeat_3b.md)

### 2.3 Does Edge MIND help when the MSE weight stays fixed?

**Input and change.** Keep the starting pose, network, optimizer, seeds and both penalties fixed. Compare the 70/30 blend against **1.00 MSE** to test switching objectives. Compare against **0.30 MSE** to isolate adding Edge MIND while leaving intensity weight unchanged.

**Output.** Combined projected error in pixels and paired reductions relative to each control. The rows refer to the same ten seeds as the deletion study.

<!-- table:intensity -->

| Seed | 1.00 MSE | 0.30 MSE | Full blend | Gain vs 1.00 | Gain vs 0.30 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 42 | 34.83 | 35.95 | 29.03 | 5.80 | 6.93 |
| 7 | 31.32 | 32.10 | 28.49 | 2.83 | 3.61 |
| 123 | 40.04 | 31.64 | 39.24 | 0.80 | -7.60 |
| 0 | 31.37 | 31.18 | 27.01 | 4.36 | 4.17 |
| 1 | 34.54 | 31.45 | 34.93 | -0.39 | -3.48 |
| 2 | 40.75 | 39.55 | 35.87 | 4.87 | 3.68 |
| 3 | 33.74 | 32.80 | 33.58 | 0.16 | -0.78 |
| 4 | 36.05 | 36.67 | 33.60 | 2.45 | 3.07 |
| 5 | 73.35 | 79.65 | 36.36 | 37.00 | 43.29 |
| 6 | 42.03 | 39.56 | 35.30 | 6.73 | 4.26 |
| Mean | 39.80 | 39.06 | 33.34 | 6.46 | 5.71 |

<!-- end -->

**Finding.** With both penalties active, switching from unit-weight MSE to the blend reduced mean error from **39.80 to 33.34 px**, a **16.2% reduction**. Keeping the MSE coefficient at 0.30 isolates the addition of Edge MIND. That change reduced mean error from **39.06 to 33.34 px**. Gains are calculated before rounding.

### 2.4 What happens to the other controls?

**Input and change.** Repeat the figure run with global normalized cross-correlation (NCC), individual data terms, altered penalties, planar motion or a different start. Use seed 42 throughout. Each row changes the named component relative to the full method unless it is an unrefined plane.

**Output.** The first three numeric columns describe 3B. The last three are mean 3D simulation errors in voxels. Bend is mean squared curvature multiplied by 10,000 for display.

<!-- table:controls -->

| Condition | 3B px | Compressed % | Bend × 10⁴ | W0 vox | W1 vox | Reversed vox |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full blend | 29.03 | 0.82 | 7.66 | 7.80 | 8.78 | 375.76 |
| 1.00 MSE | 34.83 | 0.54 | 17.01 | 2.26 | 3.34 | 256.02 |
| Global NCC | 31.01 | 0.00 | 16.33 | 2.29 | 3.19 | 266.22 |
| 0.30 MSE | 35.95 | 0.13 | 14.96 | 2.28 | 3.08 | 235.66 |
| 1.00 Edge MIND | 39.38 | 0.00 | 8.28 | 17.45 | 11.36 | 24.32 |
| 0.70 Edge MIND | 40.94 | 0.69 | 7.55 | 17.65 | 11.08 | 26.87 |
| No bending | 37.18 | 2.65 | 13.00 | 7.37 | 8.75 | 365.05 |
| No Jacobian | 27.30 | 6.15 | 7.95 | 7.80 | 8.78 | 365.76 |
| Neither penalty | 36.58 | 8.34 | 12.85 | 7.37 | 8.75 | 371.02 |
| Planar MLP | 34.48 | 3.26 | 12.11 | 13.05 | 20.04 | 355.60 |
| Flat + full loss | 246.70 | 3.04 | 13.11 | 13.15 | 27.39 | 320.21 |
| Rigid FFT4 | 35.69 | 0.00 | 0.00 | 19.60 | 19.60 | 19.60 |
| Flat plane | 252.91 | 0.00 | 0.00 | 38.93 | 38.93 | 38.93 |

<!-- end -->

**Finding.** Standard MSE and NCC worked well on same-contrast simulations. Under reversal, Edge MIND alone at weight 1.00 reduced drift to 24.32 voxels, still worse than leaving FFT4 unchanged at 19.60. Removing bending increased measured 3B curvature but slightly improved simulation p95 on W0 and W1. These tests give no consistent evidence that bending lowers worst-case geometric error.

[Per-annotation effects](figure/fft4_loss_ablation/edge_locations.png) · [All ablation scores](data/fft4_loss_ablation/scores.csv) · [Three-seed comparison](edge_mind_contribution.md) · [Ablation notebook](fft4_loss_ablation.ipynb)

### 2.5 Should FFT start from a silhouette prefilter?

**Two search paths.** The original FFT4 is the fourth result of an independent wide MIND search. It skips the silhouette shortlist. Seeded FFT starts from ten prefilter candidates. These tests end at the rigid plane, before any deformation. They use each search’s first result and leave the original pipeline unchanged.

**Stage 1 and stage 2 on known planes.** Repeat the five simulated queries from the earlier initial-pose notebook. Pre 9 and Pre 49 cross three and seven tilt angles per axis. Seed 9 refines the first shortlist with FFT. Seed 49 refines the expanded shortlist and adds diagonal local tilts. Show mean 3D grid error in reduced voxels, each spanning six original voxels.

<!-- table:known_planes -->

| Query | Pre 9 | Pre 49 | Seed 9 | Seed 49 |
| :--- | ---: | ---: | ---: | ---: |
| Q1 | 1.18 | 1.18 | 0.55 | 0.55 |
| Q2 | 0.87 | 0.87 | 0.53 | 0.53 |
| Q3 | 13.14 | 2.65 | 5.05 | 0.75 |
| Q4 | 2.75 | 2.75 | 0.34 | 0.18 |
| Q5 | 9.22 | 4.90 | 3.27 | 1.00 |
| Mean | 5.43 | 2.47 | 1.95 | 0.60 |

<!-- end -->

**Finding.** More normals help especially on Q3 and Q5, which fall between the original sampled directions. On Q3 below, the first row shows the expanded prefilter and the second shows the seeded FFT. Each row has its own ranking.

![Q3 query and the top four candidates at each rigid stage](figure/global_pose/Q3.png)

**Figure 8. Rigid candidate ranking on simulated query Q3.** Each row starts with the known query and shows the four highest-ranked planes after silhouette prefiltering (top) or seeded FFT search (bottom). Candidates are ranked independently at each stage.

**Full-scale test.** Seed 49 axial changes only the seed bank relative to Seed 9. Seed + Dice replaces the Seed 49 score with 75% MIND and 25% Dice. Wide 25 and Wide 169 independently scan the depth range. Wide 169 also adds diagonal local tilts. The Rigid, W0 and W1 columns give mean errors against the underlying base plane in full-resolution voxels. The 3B column gives projected anatomical error in pixels. Dice and Tissue NMI average all seven real sections. The separate 7B Dice column focuses on the observed failure.

<!-- table:global_search -->

| Search | Rigid | W0 | W1 | 3B px | 7B Dice | Dice | Tissue NMI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre 9 | 70.15 | 464.68 | 176.50 | 75.80 | 0.834 | 0.846 | 1.0142 |
| Pre 49 | 425.09 | 464.68 | 174.07 | 254.11 | 0.848 | 0.851 | 1.0143 |
| Seed 9 | 13.12 | 271.15 | 110.76 | 39.44 | 0.685 | 0.742 | 1.0165 |
| Seed 49 axial | 4.71 | 148.70 | 119.86 | 33.18 | 0.731 | 0.749 | 1.0165 |
| Seed 49 | 3.39 | 148.70 | 118.15 | 37.91 | 0.731 | 0.753 | 1.0166 |
| Seed + Dice | 3.47 | 129.42 | 145.18 | 54.12 | 0.810 | 0.846 | 1.0141 |
| Wide 25 | 3.49 | 13.43 | 16.11 | 39.09 | 0.731 | 0.758 | 1.0160 |
| Wide 169 | 2.96 | 14.47 | 18.47 | 33.54 | 0.713 | 0.746 | 1.0165 |

<!-- end -->

**Finding.** On 3B, Pre 49 gives **254.11 px** error. Seed 49 recovers from the eighth prefilter candidate to reach **37.91 px**. With axial local tilts, the winning seed comes from rank four and reaches **33.18 px**. Wide 169 achieves **33.54 px**. On W0 and W1 even the closest of ten expanded prefilter candidates misses the true plane by over 150 voxels. The independent Wide 25 search reaches **13.43 and 16.11 voxels**. Keep an independent search available when a silhouette shortlist misses the correct region.

**7B explains why the score matters.** Pre 49 covers 75.4% of the lower foreground. Seed 49 starts from that winning parent and drops to 6.4%. Seed + Dice chooses a different parent and reaches 76.1%. Adding Dice improves foreground overlap on 7/7 sections but increases 3B projected error to 54.12 px. A better outline alone cannot validate the pose.

![Seven B search stages, with lower foreground recall and whole-section Dice](figure/global_pose/0040243-7B.png)

**Figure 9. Sensitivity of 7B to the rigid search strategy.** The overlays compare candidate planes before deformation. Whole-section Dice measures overall overlap, while lower-third recall reveals how much tissue the selected plane misses near the bottom of the section.

[Executed global pose notebook](global_pose.ipynb) · [All stage comparisons, overlays and interpretations](global_pose.md) · [Ranked candidate scores](data/global_pose/candidates.csv)

### 2.6 Can the prefilter replace FFT level 0?

**Change.** Send the ten 49-normal prefilter hits directly into FFT 1. Keep four candidates for FFT 2. Both passes use joint local tilts. Score with MIND only, a fixed 25% Dice contribution, or 50% Dice at level 1 then 25% at level 2. The prior seeded controls include the additional coarse FFT pass. All searches end before deformation.

**Output.** The first three measures average seven sections. The remaining columns show projected error on 3B, foreground Dice on 7B and the percentage of lower-third 7B tissue recovered. Each row reports that stage’s top result. The leading candidate can change.

<!-- table:fft_layers -->

| Stage | Dice | Edge F1 | tissue_nmi | 3B px | 7B Dice | 7B lower % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefilter | 0.851 | 0.347 | 1.01 | 254.11 | 0.848 | 75.44 |
| MIND · 1 | 0.771 | 0.280 | 1.02 | 38.31 | 0.786 | 43.98 |
| MIND · 2 | 0.772 | 0.297 | 1.02 | 33.48 | 0.777 | 45.64 |
| Fixed · 1 | 0.851 | 0.345 | 1.01 | 51.33 | 0.859 | 79.86 |
| Fixed · 2 | 0.849 | 0.330 | 1.01 | 56.48 | 0.857 | 78.02 |
| Progressive · 1 | 0.861 | 0.356 | 1.01 | 51.84 | 0.857 | 76.54 |
| Progressive · 2 | 0.849 | 0.332 | 1.01 | 54.47 | 0.841 | 86.57 |
| Prior seeded MIND | 0.753 | 0.283 | 1.02 | 37.91 | 0.731 | 6.41 |
| Prior seeded mix | 0.846 | 0.333 | 1.01 | 54.12 | 0.810 | 76.12 |

<!-- end -->

**3B.** MIND-only final error falls from 37.91 to 33.48 px when the prefilter replaces FFT 0. The winning path starts at prefilter rank three (52.26 px), passes through FFT 1 rank three (36.97 px) and finishes first. The 254.11 px top silhouette error includes the effect of choosing a different candidate.

![3B before and after the two finer FFT levels for each scoring schedule](figure/fft_layers/0040243-3B.png)

**Figure 10. Effect of FFT scoring on 3B.** Each row follows one scoring schedule from the silhouette prefilter through two FFT layers. MIND alone yielded the lowest final projected error among these schedules at 33.48 px.

**7B.** Fixed Dice scoring yields the highest final overlap. Progressive scoring recovers the most lower tissue, but its winning pose has a different orientation. The two schedules reach similar mean Dice across all seven sections. Independent 7B landmarks would be needed to resolve the orientation.

**Simulation.** Two MIND passes achieve 0.605 reduced voxels on the five clean queries, close to the earlier 0.602. The same two passes miss the generating planes on W0 and W1 by 156.83 and 149.19 source voxels. The wide search remains important when the shortlist omits the right region.

[Executed layer notebook](fft_layers.ipynb) · [Stage results and figures](fft_layers.md) · [Winning candidate paths](data/fft_layers/ancestry.csv)

#### Earlier development experiments and parameter sweeps

These exploratory results describe choices made on 3B before the matched comparisons. The same fits occur in several archives. They provide context for the design and add no independent test sections.

**Pose search.** The early study varied how the rigid candidate was found on a rigid simulation, W0, W1 and 3B. Wide MIND-only search gave the lowest errors among these four choices. Here the original top candidate was used. FFT4 uses the fourth candidate selected in prior development.

<!-- table:search -->

| Search | Rigid vox | W0 vox | W1 vox | 3B px |
| :--- | ---: | ---: | ---: | ---: |
| Silhouette | 70.15 | 464.68 | 176.50 | 75.80 |
| Seeded FFT | 12.94 | 166.15 | 123.61 | 56.01 |
| Wide FFT | 3.96 | 128.56 | 123.86 | 53.91 |
| Wide MIND only | 3.49 | 13.43 | 16.11 | 39.09 |

<!-- end -->

**Mixture and channels.** Vary the Edge MIND fraction, channel representation and intensity inversion. The 70/30 raw channel average gave the lowest combined error of these eight variants. This is why 3B is treated as a development case.

<!-- table:mix -->

| ID | Variant | Edge weight | Jacobian | Gradient | Bending | 3B px |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| D8 | 80/20 • avg • raw | 0.80 | 2.50 | 0 | 1 | 30.62 |
| D7 | 70/30 • avg • raw | 0.70 | 2.50 | 0 | 1 | 29.03 |
| D6 | 60/40 • avg • raw | 0.60 | 2.50 | 0 | 1 | 35.89 |
| E8 | 80/20 • avg • inverted | 0.80 | 2.50 | 0 | 1 | 36.04 |
| E7 | 70/30 • avg • inverted | 0.70 | 2.50 | 0 | 1 | 36.70 |
| E6 | 60/40 • avg • inverted | 0.60 | 2.50 | 0 | 1 | 30.53 |
| G8 | 80/20 • 4 ch • raw | 0.80 | 2.50 | 0 | 1 | 46.22 |
| F8 | 80/20 • 4 ch • inverted | 0.80 | 2.50 | 0 | 1 | 45.61 |

<!-- end -->

**Penalties and local correlation.** Hold the Edge MIND weight at 0.70. Change the remaining 0.30 intensity term and toggle gradient, Jacobian and bending penalties. The bending-only MB run reduced projected error relative to MJB while allowing more compression. Squared local NCC here differs from global NCC in the main table.

<!-- table:regularizers -->

| ID | Variant | Edge weight | Jacobian | Gradient | Bending | 3B px |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 | MSE · 1 input(s) | 0.70 | 0.00 | 0.00 | 0.00 | 36.58 |
| MJ | MSE · 1 input(s) | 0.70 | 2.50 | 0.00 | 0.00 | 37.18 |
| MG | MSE · 1 input(s) | 0.70 | 0.00 | 0.05 | 0.00 | 31.92 |
| MB | MSE · 1 input(s) | 0.70 | 0.00 | 0.00 | 1.00 | 27.30 |
| MJG | MSE · 1 input(s) | 0.70 | 2.50 | 0.05 | 0.00 | 32.32 |
| MJB | MSE · 1 input(s) | 0.70 | 2.50 | 0.00 | 1.00 | 29.03 |
| MGB | MSE · 1 input(s) | 0.70 | 0.00 | 0.05 | 1.00 | 39.39 |
| MJGB | MSE · 1 input(s) | 0.70 | 2.50 | 0.05 | 1.00 | 37.83 |
| L0 | LNCC squared · 1 input(s) | 0.70 | 0.00 | 0.00 | 0.00 | 48.08 |
| LJ | LNCC squared · 1 input(s) | 0.70 | 2.50 | 0.00 | 0.00 | 48.10 |
| LG | LNCC squared · 1 input(s) | 0.70 | 0.00 | 0.05 | 0.00 | 47.14 |
| LB | LNCC squared · 1 input(s) | 0.70 | 0.00 | 0.00 | 1.00 | 44.31 |
| LJG | LNCC squared · 1 input(s) | 0.70 | 2.50 | 0.05 | 0.00 | 47.14 |
| LJB | LNCC squared · 1 input(s) | 0.70 | 2.50 | 0.00 | 1.00 | 44.31 |
| LGB | LNCC squared · 1 input(s) | 0.70 | 0.00 | 0.05 | 1.00 | 45.47 |
| LJGB | LNCC squared · 1 input(s) | 0.70 | 2.50 | 0.05 | 1.00 | 45.47 |
| L4JB | LNCC squared · 4 input(s) | 0.70 | 2.50 | 0.00 | 1.00 | 39.90 |

<!-- end -->

**Earlier loss combinations.** Change data weights in group A, regularization at a 50/50 mixture in group B, and Dice or boundary terms in group C. At the 50/50 setting the Jacobian-only B5 variant beat the other B variants on 3B. This differs from the 70/30 ranking. Some rows repeat a control across groups.

<!-- table:pilots -->

| ID | Variant | Edge weight | Jacobian | Gradient | Bending | 3B px |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | Edge MIND only | 1.00 | 2.50 | 0.00 | 1 | 39.38 |
| A2 | 80% Edge MIND + 20% MSE | 0.80 | 2.50 | 0.00 | 1 | 30.62 |
| A3 | 50% Edge MIND + 50% MSE | 0.50 | 2.50 | 0.00 | 1 | 35.38 |
| B1 | Gradient + Jacobian | 0.50 | 2.50 | 0.05 | 0 | 36.46 |
| B2 | Bending + Jacobian | 0.50 | 2.50 | 0.00 | 1 | 35.38 |
| B3 | All three | 0.50 | 2.50 | 0.05 | 1 | 38.73 |
| B4 | Gradient only | 0.50 | 0.00 | 0.05 | 0 | 36.33 |
| B5 | Jacobian only | 0.50 | 2.50 | 0.00 | 0 | 33.86 |
| C1 | Neither | 0.50 | 2.50 | 0.05 | 0 | 36.46 |
| C2 | Dice | 0.50 | 2.50 | 0.05 | 0 | 37.34 |
| C3 | Boundary | 0.50 | 2.50 | 0.05 | 0 | 35.60 |
| C4 | Dice + boundary | 0.50 | 2.50 | 0.05 | 0 | 36.83 |
| C5 | Boundary • matched | 0.50 | 2.50 | 0.05 | 0 | 33.93 |
| C6 | Both • matched | 0.50 | 2.50 | 0.05 | 0 | 35.20 |

<!-- end -->

**Separate bending sweep.** An earlier 50-step study used the top FFT candidate and an image MIND plus Edge MIND loss. It varied displacement and bending penalties. None of its tested weights recovered the imposed local strain. That setup differs from the current 200-step, 70/30 pipeline. [Bending sweep and local control](../legacy/0415-test0/bending_sweep.md) · [Earlier FFT experiments](fft4_components.ipynb) · [Pose study](fft_initial_pose.ipynb)

## 3. Consistency across 30 real sections

### 3.1 How consistent is alignment across sections?

**Input.** We registered 15 sections from each of two Xenium series to the same microCT volume. All 30 use the same 900 × 600 training resolution, seed 42 and 200 updates. The cohort includes development section 0040243-3B. No manual points or curves enter this experiment.

**Rough affine** uses the existing 2D mask alignment to the fixed microCT slice at TIFF depth 500. This reference already benefits from matching tissue outlines. **Rigid plane** is the plane selected by the [automatic global search](top5_pose.md) before training. **Refined** adds the learned 3D displacement with the full loss from Section 2. All three produce coordinate maps, CT reslices and mapped cell centroids.

![Within-section changes from rough affine through local refinement](figure/consistency/stages.png)

**Figure 11. Alignment across 30 Xenium sections.** Each line tracks one section from rough affine alignment through rigid plane selection and refinement. Dark bars and labels show equally weighted means. Refinement yielded the highest mean Dice, whole-image NMI and gene coherence, while tissue NMI peaked at the rigid plane.

<!-- table:stages30 -->

| Stage | Dice | NMI | Tissue NMI | Gene η² | Edge F1 | Coverage % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rough affine | 0.848 | 1.0655 | 1.0132 | 0.123 | 0.335 | 100.00 |
| Rigid plane | 0.790 | 1.0572 | 1.0157 | 0.165 | 0.306 | 99.03 |
| Refined | 0.879 | 1.0863 | 1.0137 | 0.207 | 0.424 | 99.02 |

<!-- end -->

**Outline agreement.** Refinement raised Dice and whole-image NMI relative to the rigid plane on all 30 sections. Final Dice exceeded the rough affine reference on 25 sections. It averaged **0.879 ± 0.047** (mean ± sample SD), with a median of 0.892.

**Internal agreement.** The rigid plane scored highest on tissue NMI. Refinement reduced this metric by 0.0020 on average. Gene η² rose from 0.165 to 0.207 on average and improved on 23 sections relative to the rigid plane and 29 relative to rough affine. The comparison used 685,351 matched cells, with equal weight per section.

**How to read the scores.** Dice compares automated foreground masks. Coverage measures how much Xenium tissue lies inside the CT crop. Whole-image normalized mutual information (NMI) includes background. Tissue NMI restricts the comparison to Xenium foreground. All stages use the same valid pixels per section. Channel 1 contributes to the training average, but the optimizer never uses NMI. Edge F1 uses a 5-pixel tolerance and shares edge information with training.

**Independent signal.** Expression is excluded from registration. Gene η² measures how much CT intensity variance is explained by eight expression clusters among cells valid at all three stages. Higher values can reflect stronger compartment separation, spatial autocorrelation or differences in CT contrast.

[Stage figure (PDF)](figure/consistency/stages.pdf) · [LaTeX table with SD](data/consistency/stages.tex) · [Paired changes](data/consistency/paired.csv) · [Summary statistics](data/consistency/summary.csv)

### 3.2 Does the pattern hold across both series?

![Matched rigid plane and refined scores with deformation quality for every section](figure/consistency/sections.png)

**Figure 12. Section-level agreement and deformation regularity.** Open circles and green dots show rigid and refined scores for each section. The final two columns show variation in log projected area and the percentage of strongly compressed grid cells after refinement.

The table averages the final maps within each series.

<!-- table:quality30 -->

| Series | Dice | Tissue NMI | Gene η² | sdLogJ | Compressed % | Fold % | Bend × 10⁴ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0040240 | 0.903 | 1.0131 | 0.189 | 0.360 | 2.20 | 0.00 | 11.53 |
| 0040243 | 0.854 | 1.0143 | 0.224 | 0.333 | 3.36 | 0.00 | 11.28 |
| All sections | 0.879 | 1.0137 | 0.207 | 0.347 | 2.78 | 0.00 | 11.41 |

<!-- end -->

**The series differ.** Mean refined Dice was 0.903 in 0040240 and 0.854 in 0040243. The latter series had higher mean gene coherence. We observed no nonpositive projected areas. On average, 2.78% of grid cells had less than half their original projected area.

**Coverage matters.** Section 0040243-6A had the lowest final Dice (0.715). Only 70.6% of its foreground stayed inside the CT crop after refinement, compared with over 99.9% for every other section. We retained it throughout. Its NMI describes only the shared valid region. The full field of view appears on page 9 of the atlas.

**Geometry.** J is the signed area of each surface grid cell projected onto the best-fit plane. Fold % counts J ≤ 0. Compressed % counts J < 0.5. sdLogJ measures variability in log area among positive cells. Bending measures mean squared second derivatives. A smooth surface can still have the wrong orientation or depth.

[Section figure (PDF)](figure/consistency/sections.pdf) · [All stage scores](data/consistency/metrics.csv)

### 3.3 What do individual sections look like?

![Full-section overlays for 0040243-1A, 3B and 7B](figure/consistency/examples.png)

**Figure 13. Alignment examples from series 0040243.** Each row shows the Xenium average and three microCT reslices in a common field of view. Cyan traces channel 1 edges and plum marks samples outside the CT crop. The lower boundary of 7B remains mismatched after refinement.

[Examples (PDF)](figure/consistency/examples.pdf) · [All 30 sections, ten-page atlas](figure/consistency/atlas.pdf)

#### Final results by section

Δ Dice is the refined score minus the rigid plane score.

<!-- table:sections30 -->

| Section | Dice | Δ Dice | Tissue NMI | Gene η² | Coverage % | sdLogJ | Compressed % | Fold % | Bend × 10⁴ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0040240-1A | 0.909 | +0.100 | 1.0132 | 0.214 | 99.99 | 0.443 | 0.34 | 0.00 | 17.79 |
| 0040240-1B | 0.876 | +0.057 | 1.0098 | 0.185 | 100.00 | 0.363 | 3.75 | 0.00 | 11.20 |
| 0040240-2A | 0.896 | +0.117 | 1.0097 | 0.095 | 100.00 | 0.267 | 0.16 | 0.00 | 6.09 |
| 0040240-2B | 0.914 | +0.120 | 1.0125 | 0.244 | 100.00 | 0.285 | 5.06 | 0.00 | 9.54 |
| 0040240-3A | 0.912 | +0.108 | 1.0114 | 0.158 | 100.00 | 0.315 | 1.47 | 0.00 | 11.35 |
| 0040240-3B | 0.943 | +0.100 | 1.0104 | 0.185 | 100.00 | 0.508 | 6.35 | 0.00 | 15.42 |
| 0040240-4A | 0.893 | +0.069 | 1.0128 | 0.183 | 100.00 | 0.441 | 1.46 | 0.00 | 12.66 |
| 0040240-4B | 0.903 | +0.063 | 1.0121 | 0.190 | 100.00 | 0.342 | 0.04 | 0.00 | 13.96 |
| 0040240-5A | 0.915 | +0.110 | 1.0132 | 0.192 | 100.00 | 0.319 | 2.16 | 0.00 | 11.74 |
| 0040240-5B | 0.920 | +0.117 | 1.0123 | 0.192 | 100.00 | 0.444 | 3.48 | 0.00 | 8.95 |
| 0040240-6A | 0.891 | +0.129 | 1.0136 | 0.188 | 100.00 | 0.296 | 0.05 | 0.00 | 10.97 |
| 0040240-6B | 0.897 | +0.104 | 1.0152 | 0.260 | 100.00 | 0.300 | 2.87 | 0.00 | 9.16 |
| 0040240-7A | 0.863 | +0.058 | 1.0197 | 0.185 | 100.00 | 0.456 | 3.67 | 0.00 | 10.06 |
| 0040240-7B | 0.920 | +0.100 | 1.0144 | 0.200 | 100.00 | 0.343 | 1.78 | 0.00 | 12.86 |
| 0040240-8A | 0.898 | +0.079 | 1.0157 | 0.161 | 100.00 | 0.272 | 0.33 | 0.00 | 11.23 |
| 0040243-1A | 0.917 | +0.099 | 1.0159 | 0.179 | 100.00 | 0.370 | 1.54 | 0.00 | 10.23 |
| 0040243-1B | 0.854 | +0.058 | 1.0099 | 0.156 | 100.00 | 0.307 | 3.62 | 0.00 | 13.21 |
| 0040243-2A | 0.884 | +0.054 | 1.0129 | 0.149 | 100.00 | 0.269 | 0.00 | 0.00 | 8.82 |
| 0040243-2B | 0.815 | +0.081 | 1.0141 | 0.331 | 100.00 | 0.360 | 6.24 | 0.00 | 11.30 |
| 0040243-3A | 0.882 | +0.092 | 1.0141 | 0.151 | 100.00 | 0.425 | 6.24 | 0.00 | 13.43 |
| 0040243-3B | 0.905 | +0.134 | 1.0132 | 0.226 | 100.00 | 0.303 | 1.36 | 0.00 | 11.33 |
| 0040243-4A | 0.809 | +0.036 | 1.0191 | 0.229 | 100.00 | 0.395 | 0.64 | 0.00 | 9.35 |
| 0040243-4B | 0.890 | +0.120 | 1.0117 | 0.255 | 100.00 | 0.387 | 4.18 | 0.00 | 19.69 |
| 0040243-5A | 0.879 | +0.074 | 1.0137 | 0.225 | 100.00 | 0.317 | 1.81 | 0.00 | 13.09 |
| 0040243-5B | 0.895 | +0.066 | 1.0141 | 0.152 | 100.00 | 0.272 | 4.00 | 0.00 | 7.86 |
| 0040243-6A | 0.715 | +0.062 | 1.0094 | 0.151 | 70.65 | 0.310 | 5.57 | 0.00 | 9.36 |
| 0040243-6B | 0.789 | +0.023 | 1.0145 | 0.379 | 100.00 | 0.346 | 3.89 | 0.00 | 11.34 |
| 0040243-7A | 0.878 | +0.131 | 1.0106 | 0.193 | 100.00 | 0.318 | 5.83 | 0.00 | 8.09 |
| 0040243-7B | 0.825 | +0.089 | 1.0205 | 0.312 | 100.00 | 0.297 | 2.47 | 0.00 | 10.50 |
| 0040243-8A | 0.877 | +0.109 | 1.0207 | 0.276 | 100.00 | 0.324 | 2.99 | 0.00 | 11.67 |

<!-- end -->

### 3.4 Separate diagnosis of 0040243-7B

**Where the mismatch begins.** The prefilter favors silhouette overlap. The two FFT layers rank local MIND similarity. Their 85% validity check requires foreground to lie inside the volume, where it can still land on background. Every lower-third tissue pixel stayed inside the crop.

**Which candidate won.** The best prefilter plane covered 84.5% of lower-third tissue. Its best first-layer proposal covered 90.6%. The fourth prefilter candidate dropped from 81.0% to 46.1% on its way to second place in layer 1. Its descendant won layer 2 by just 0.000229 MIND score over the best remaining proposal from seed 1. Lower recall was 42.8% on the selected plane and 40.2% after training.

![Lower foreground recovery under two diagnostic searches](figure/consistency/diagnosis_7B.png)

**Figure 14. Lower-third tissue recovery on 0040243-7B.** The dashed line marks the evaluation region’s upper boundary. Using only the top prefilter seed recovered 56.3% of lower tissue. Retaining all five seeds and adding 25% Dice to the search score recovered 91.4%.

**Why the lower tissue disappears.** Relative to the top prefilter, the selected plane center shifted 37.9 rows down and 30.1 voxels shallower. Applying only the new center to the original plane reduced lower recall to 45.4%. Applying only the new rotation preserved 86.3%. The center shift explains most of the loss.

**Two checks.** Restricting the search to the first seed gave 56.3% lower recall. Retaining all five seeds and scoring both FFT layers with 75% MIND and 25% Dice recovered 91.4% and increased whole-section Dice from 0.735 to 0.846. This single-section test rewards shape explicitly. It leaves the cohort results unchanged and cannot verify anatomical depth.

[Diagnostic figure (PDF)](figure/consistency/diagnosis_7B.pdf) · [Branch scores and controls](trace_7b.md)

### 3.5 Does adding Dice to the search help across sections?

**Paired comparison.** Each section starts with its original five candidates. We changed the ranking score in both search layers from MIND alone to 75% MIND + 25% foreground Dice. We then trained from each selected plane with the same full-resolution objective, seed 42 and 200 updates. This comparison leaves the MIND-only reference in Sections 3.1–3.3 unchanged.

<!-- table:mixed_search -->

| Output | Metric | MIND | Mixed | Mean change | 95% interval | Higher |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rigid plane | Dice | 0.7901 | 0.8450 | +0.0549 | [+0.0450, +0.0650] | 30/30 |
| Rigid plane | NMI | 1.0568 | 1.0656 | +0.0088 | [+0.0064, +0.0112] | 26/30 |
| Rigid plane | Tissue NMI | 1.0157 | 1.0134 | -0.0023 | [-0.0035, -0.0011] | 9/30 |
| Refined | Dice | 0.8788 | 0.9112 | +0.0325 | [+0.0213, +0.0450] | 25/30 |
| Refined | NMI | 1.0858 | 1.0894 | +0.0035 | [+0.0013, +0.0058] | 23/30 |
| Refined | Tissue NMI | 1.0137 | 1.0125 | -0.0012 | [-0.0019, -0.0005] | 8/30 |

<!-- end -->

Change is the mixed score minus the MIND-only score for the same section. The intervals are paired 95% bootstrap intervals for the mean change across 30 sections. The Higher column counts sections with a strictly positive change. NMI uses the same valid pixels across both rigid and both refined maps. That intersection differs from the support in Section 3.1.

![Paired changes in Dice and NMI from adding Dice to global pose search](figure/mixed_fft/paired_changes.png)

**Rigid plane.** The mixed objective increased Dice on all 30 sections. Whole-image NMI increased on 26. Inside tissue, NMI decreased on 21.

**After training.** The mean Dice advantage narrowed to 0.0325. It held in both series (+0.0214 for 0040240 and +0.0435 for 0040243). Whole-image NMI rose on 23 sections, while tissue NMI fell on 22. The mixed objective improved outline agreement more consistently than it improved internal agreement.

**Sensitivity to 7B.** On 0040243-7B, refined Dice rose from 0.825 to 0.886. Lower-third recall rose from 40.2% to 68.0%. Excluding that section, the mean refined changes were +0.0315 Dice, +0.0036 whole-image NMI and −0.0012 tissue NMI.

Dice rewards a quantity used directly in the mixed search. Whole-image NMI can also rise when more background lines up. Tissue NMI helps check whether the alignment within the specimen improves. None of these metrics establishes correct 3D depth.

[Figure (PDF)](figure/mixed_fft/paired_changes.pdf) · [Scores](data/mixed_fft/scores.csv) · [Changes for every section](data/mixed_fft/changes.csv) · [Series and sensitivity summaries](data/mixed_fft/summary.csv) · [Protocol](mixed_fft.md)

### Scope and reproducibility

These sections come from different brains. The study measures consistency across sections at one seed. It cannot establish serial spacing or true 3D target error. The original 3B benchmark and ablations retain their historical starting plane. The [earlier pooled screen](multisection.md) and [7B diagnostic](diagnose_7b.md) remain separate.

**Rebuild.** From `0415-test0` in the cos429 environment run `MPLBACKEND=Agg python consistency.py` then `MPLBACKEND=Agg python trace_7b.py`, `MPLBACKEND=Agg python mixed_fft.py` and `MPLBACKEND=Agg python evaluation_report.py`. For figures from saved scores run `MPLBACKEND=Agg python consistency.py --stage plot`. The report command regenerates the manuscript panels, exports the tables, executes the notebook and embeds the figures in HTML. The 3B methods table requires pdflatex, booktabs, standalone and pdftoppm.

To reproduce the ten-seed study, run `MPLBACKEND=Agg python repeat_3b.py`. For the unregularized fits and Section 2 figures, run `MPLBACKEND=Agg python paper_ablation.py --train` before rebuilding. To rebuild the rigid stage experiment, run `python search_planes.py`, `MPLBACKEND=Agg python evaluate_planes.py` and `MPLBACKEND=Agg python global_pose.py`. For the two-pass comparison run `python fft_layers.py`, `MPLBACKEND=Agg python score_fft_layers.py` and `MPLBACKEND=Agg python report_fft_layers.py`. To rebuild the reused illustrations from their original inputs, run `python plot_fft4_stages.py --dpi 180 --output figure/fft4_best_stages.png`, `python plot_fft4_ablation.py`, `python edge_mind_contribution.py --plot-only`, and `python plot_benchmark.py`.

[Benchmark protocol](benchmark.md) · [Ablation protocol](fft4_loss_ablation.md) · [Multi-section protocol](consistency.md) · [All section overlays](figure/consistency/atlas.pdf) · [Report generator](evaluation_report.py)

The HTML embeds the main figures and tables. Links to detailed experiments and datasets use the local project directory.
