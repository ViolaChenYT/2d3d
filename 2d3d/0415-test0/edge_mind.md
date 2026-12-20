# Warped Edge MIND

`prepare_warped` computes the fixed Xenium edge descriptors and proximity
weights. It calibrates CT gradient strength on the starting plane. On each
update, the current warped CT image supplies new soft edges and descriptors.
Three radial rings and twelve angular bins yield 36 channels before MIND.
The reference uses stride 8.

Run the [training command](train.md) to fit the surface. To inspect the
contribution of this loss from the saved scores, run

```bash
python edge_mind_contribution.py --plot-only
```

The [three-seed comparison](edge_mind_contribution.md) describes both MSE
controls and the figures under `figure/fft4_loss_ablation/`.

# MIND on edge shape context

[Evaluation notebook](edge_mind.ipynb) · [current methods and equations](registration_methods.tex) · [training](train.md)

Use the project Python environment with the prepared Xenium reference, CT volume and automatically estimated initial pose shortlist. Both commands call train.py from the project directory and save five separate runs. Repeating a command replaces its own experiment outputs.

```sh
START=first ./train_edge_mind.sh
START=contour ./train_edge_mind.sh
```

Set PYTHON_BIN to the Python executable if needed. The default sample is xenium_0040243_3B. The first experiment takes the first silhouette candidate. The second recomputes the automatic arc matches on that plane and transfers their fitted center and rotation without scale. Neither reads annotation files, saved guided matches or manual transforms. Use only the automatic branch of contour_match.py. The earlier guided comparison is historical.

The two output prefixes are data/<sample>_edgepilot_ and data/<sample>_arcfit_. Each contains runs named intensity, edge, blend, mse and mseblend with standard train.py coordinate, residual, baseline and plane outputs. Extra CLI arguments override the pilot settings. The evaluation notebook assumes the supplied defaults, including 50 updates, stride 8 and the 3B annotation layout. Run it after both commands to regenerate the summary CSV and figures.

The descriptors come from the same selected masks as compare_patches.ipynb. The channel mean is used for a multi-channel Xenium edge input. The fixed CT descriptor grid provides in-plane information only. Bilinear interpolation of descriptors can reduce loss even for an incorrect match. A lower objective across different loss definitions is not a registration metric. Use the same projected errors for comparison and check depth separately.

## Recompute morphology after sampling

Run **./train_warped_mind.sh** for three contour-initialized experiments, then open [warped_mind.ipynb](warped_mind.ipynb). The runner uses train_edge_mind.sh with START=contour and EDGE_MODE=warped. It writes its own warped_start and warped_* results. Prior arcfit results are optional comparisons in the notebook.

With --edge_mode warped, each forward pass samples the learned surface from the CT intensity volume and computes soft edges, shape context and MIND on that image. Only the Xenium descriptors, pooling filters, weights and initial CT gradient calibration stay fixed. The stride range is 2 to 16 pixels, default 8. Finer grids increase computation and memory. The 80th percentile sets a continuous half-response on CT gradient energy. The CT outline, binary thresholding and connected-component cleanup are omitted for backpropagation. Hard CT edges are still used for automatic initialization.

The learned coordinates can translate and rotate the surface as well as bend it. Training penalizes movement away from the most recent rigid fit within each block. The fit follows the learned coordinates between blocks. The depth sweep is diagnostic only. Its minimum does not set the initial pose.
