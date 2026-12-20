# Xenium to microCT registration
(written by Gen AI)

Use Python 3.12. From the repository root, install the dependencies and run the
tests. These include a small synthetic registration that needs no external data.

```sh
python -m pip install -r requirements.txt
(cd 2d3d/pipeline && python -m unittest discover)
```

## Register section 0040243-3B

Place the original `Z1224-18TF_Segmentation-Interpolated.tif` in
`3d_bee_brains/` and the matching H5AD in `3d_bee_brains/xenium_data/`.
The data and generated files stay local. Start at the repository root.

```sh
cd 2d3d/inspects
python dump_xenium_images.py --sample-ids 0040243 --labels 3B --skip-figures
python rough_align_xenium_to_volume.py --label-glob '0040243-3B-avg.npy'
python prepare_xenium_train_input.py
cd ../pipeline
python estimate_initial_pose.py --volume_path data/xenium_0040243_3B_volume.npy \
  --reference_path data/xenium_0040243_3B_ref.npy --fft_wide --fft_dice_weight 0
python prepare_benchmark.py
python run_benchmark.py
python eval_coords.py
```

The wide FFT search saves four poses. The reference experiment uses candidate
4 (index 3) on the expanded comparison grid. Training starts fresh and fits
a 3D displacement field for 200 steps using 70% warped Edge MIND and 30%
standardized MSE, with Jacobian and bending penalties. Use `--steps 3` on
`run_benchmark.py` for a quick check. Reruns replace the same output files.

Compare the rigid and deformed surfaces in `data/benchmark/core.csv`.
Metrics include coverage, normalized mutual information, edge F1, folding
and bending. The case directory contains the coordinate fields in local
row, column, depth order, sampled CT images, validity masks and mapped cells.
The optional `data/xenium_0040243_3B_manual_pose_1.npz` enables projected
point and curve errors. Only evaluation reads those annotations.
Use `--targets pairs.csv` for independent 3D landmark errors in micrometers.
Columns are `case,h,w,row,col,depth` with source pixels on the comparison
grid and destination voxels in the original TIFF.

## Other inputs

For a prepared simulation, put `cropped_img.npy` in `2d3d/pipeline/` and
`sample_nll_0.npy` and `sample_nll_0_gt_coords.npy` in its `data/` directory.
Run the last three commands there with `--cases nll0` on each. Scores go
to `data/benchmark/subset.csv` and include coordinate errors in voxels.

For custom NumPy pairs, `train.py` provides the separate alternating
rigid and residual training workflow. It saves coordinates, residuals,
a baseline and fitted plane under `data/`. See `python train.py --help`.
