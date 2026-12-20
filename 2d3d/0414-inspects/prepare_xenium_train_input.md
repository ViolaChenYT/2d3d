# Prepare Xenium and CT inputs

From `0414-inspects`, run the following to regenerate the inputs. These
commands replace local arrays. Skip them when using the saved preparation.

```bash
python dump_xenium_images.py --skip-figures
python rough_align_xenium_to_volume.py
python prepare_xenium_train_input.py
```

The [image export](dump_xenium_images.md) provides the native channel stacks
and their averages. [Rough alignment](rough_align_xenium_to_volume.md) saves
each aligned average and its affine at TIFF depth 500. The 3B preparation
uses `data/0040243-3B-avg-rough-aligned-z500.npy` and CT channel 0 at rows
100–999, columns 250–749 and depths 400–699. The outputs in
`../0415-test0/data/` share the prefix `xenium_0040243_3B_` and end in
`ref.npy`, `volume.npy` and `prep.npz`.

[Pose search](../0415-test0/estimate_initial_pose.md) uses the 900 × 500
reference. [Benchmark preparation](../0415-test0/prepare_benchmark.md)
expands the frame for refinement and warps channel 1 with the average affine
for evaluation. The four-channel check in the original training notebook
also reads `xenium_0040243_3B_all_ref.npy`. To reproduce that check, save
the nonzero native channels from `select_reference_channels(path, "all")`
without the appended average, cropped to `[:-1, 100:1000, 250:750]`.
