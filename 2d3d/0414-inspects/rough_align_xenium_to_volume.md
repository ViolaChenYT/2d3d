# rough_align_xenium_to_volume.py

This standalone script performs a rough first-pass alignment from the 5x
downsampled Xenium average intensity images to a fixed 2D slice from the 3D
volume.

Prompt context:

> In the current `0415-test0` codebase, alignment assumes that we know a rough
> `z0` and that the tissue is centered. What if we do not know these values very
> well? For now, assume all Xenium slices are roughly matched at `z=500`, but
> there will be an affine transformation that matches these images after
> z-normalization. Create a standalone code file under `0414-inspects` that
> performs a rough alignment and outputs the aligned image.

The script uses the volume TIFF slice `z=500`, channel 0, and estimates an affine
transform for each requested 2D Xenium reference image. The default input glob is
`0414-inspects/data/*-avg.npy`, but channel-specific inputs such as
`0414-inspects/data/0040243-3B-ch1.npy` are supported with `--label-glob`.

1. robust intensity normalization,
2. largest tissue-mask extraction,
3. centroid and principal-axis matching,
4. a small candidate search over PCA axis flips and scale multipliers.

It writes:

- aligned images: `0414-inspects/data/{sample-label}-rough-aligned-z500.npy`
- affine metadata: `0414-inspects/data/{sample-label}-rough-affine-z500.npz`
- diagnostics: `0414-inspects/figure/rough_align_{sample-label}_z500.png`

Run:

```bash
/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3 0414-inspects/rough_align_xenium_to_volume.py
```

To test one label first:

```bash
/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3 0414-inspects/rough_align_xenium_to_volume.py --labels 1A
```

To rough-align the channel-1 reference for `0040243-3B`:

```bash
/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3 0414-inspects/rough_align_xenium_to_volume.py \
  --label-glob "0040243-3B-ch1.npy"
```
