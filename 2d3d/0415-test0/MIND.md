# MIND descriptors

`mind_descriptor_2d_multichannel` compares shifted neighborhoods across
channels and returns one normalized descriptor per offset. The FFT pose
search uses intensity images. The [warped loss](edge_mind.md) uses polar
edge histograms. To compute descriptors as part of a fresh pose search, run

```bash
python estimate_initial_pose.py --volume_path data/xenium_0040243_3B_volume.npy --reference_path data/xenium_0040243_3B_ref.npy --fft_wide --fft_dice_weight 0
```

See [pose estimation](estimate_initial_pose.md) for the saved candidates.
