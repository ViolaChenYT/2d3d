# Single-section registration on 0040243-3B

Both trials start from the existing rough-aligned average and CT crop. Neither algorithm receives an FFT transform, manual landmarks or curves. The common data loader reads the archived pose but the trial discards it. The image axes specify the approximate cutting orientation.

From 0415-test0 in the cos429 environment with the benchmark dependencies installed, use the following commands. The first four lines are only needed on a fresh checkout.

```bash
git clone https://github.com/Fouga/SliVo.git data/slice_tools/SliVo
git -C data/slice_tools/SliVo checkout 0363553d49f52abf7071d609ebd1275d2f5fa749
git clone https://github.com/spittayapong/histo2mri.git data/slice_tools/histo2mri
git -C data/slice_tools/histo2mri checkout 7e554e6c622aa88ef8e402a9249caa588026d828
# Once per machine, if absent
conda create -y -p "$PWD/data/slice_tools/octave-env" --override-channels -c conda-forge octave=11.3
MPLBACKEND=Agg python slice_trial.py prepare histo score slivo --stride 4
MPLBACKEND=Agg python evaluation_report.py
```

The script uses the existing data/benchmark_lib SimpleITK installation. It smooths with a Gaussian of sigma 2 native voxels, samples every fourth index beginning at zero and maps the 0.2 to 99.9 percentile range to 8-bit grayscale independently. The 225 × 150 image and 254 × 175 × 75 volume have a common effective pitch of 18.1221 μm. Results are under data/slice_tools/3B_4.

## histo2mri

The first Otsu mask on the slide retained only 2.4% and no patch survived. Use the automatic rough-alignment tissue mask stored under the mask key in avg_poses.npz, padded by 50 columns on either side before subsampling. This retains 36.1%. For CT use a global Otsu threshold, then close, fill holes and keep the largest connected component per slice. Run the upstream register_files pipeline in axial orientation with the default CPU profile. It completed in 114 s with 21 clean matches at the scale ceiling of 1.30. This is a preliminary run.

The score action multiplies the normalized sheet by the CT dimensions minus one and restores native spacing. Use the upstream inverse_surface_image_to_hr function for each coordinate component, including positions beyond CT boundaries. It distributes contributions bilinearly and fills holes by nearest support. 98.89% of the low-resolution grid received direct contributions. All seven point locations and 448 sampled curve locations had support. Interpolate onto 900 × 600, storing row, column and depth in local CT voxels. Evaluate with eval_coords.evaluate. The results.csv file records 258.87 px for points and 238.34 px for curves, averaging 248.61 px. The manual marks enter only after fitting.

## SliVo

Run the upstream find_features and matching_plane stages with default SURF and density-weighted RANSAC. Octave uses a short temporary home path, fieldnames for fields, an empty matrix for double.empty, and inverse CDF sampling with replacement for the MATLAB statistics toolbox call. Disable plotting in a local copy. The upstream sources remain unchanged. Seed 42 gave 34 inliers from 66 filtered candidates on both runs.

The surface action converts the one-based plane coefficients from plane.mat into native CT coordinates. The estimated plane crosses the crop center at local depth 51.67, tilts 23.25 degrees from axial and lies inside CT for 67.54% of the CT footprint. See plane.json and slivo_ct.npy. This is a CT-grid section. Assigning Xenium pixel positions to it would require additional in-plane registration, so its projected point and curve scores are unavailable.
