# Nonlinear CT simulations

The [benchmark](benchmark.md) evaluates two synthetic surfaces in
`cropped_img.npy`. To regenerate the images and coordinates from this
directory with the saved anchor settings, run

```bash
python generate_nll_sim.py --output_name sample_nll_0 --seed 42 --drift0 0.05 --drift1 0.05
python generate_nll_sim.py --output_name sample_nll_1 --seed 888
```

Both start at the same tilted plane with tangent 0.2. Ten random anchors
at least 140 pixels apart and four fixed corners define a thin-plate
spline displacement. W0 uses 5% row and column drift bounds. W1 uses 4%.
Both use a 4% depth bound. The contrast-reversed case comes from W1 in
[benchmark preparation](prepare_benchmark.md).

The benchmark reads `data/sample_nll_{0,1}.npy` and the corresponding
`_gt_coords.npy` files. The pose comparison uses `_gt_base_coords.npy`.
The `_anchors.npz` files record the settings. Rerunning also writes
diagnostic figures, flow and residual arrays and replaces the selected
sample. Run `python -m unittest test_benchmark.TestData.test_truth`
to verify that sampling the volume at the known coordinates reproduces
both images.
