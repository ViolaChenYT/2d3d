# dump_xenium_images.py

This script inspects the Xenium AnnData files used by `0610-xenium-inspect.ipynb`.
It reads each `.h5ad` file from the Xenium data directory, prints the shape and dtype
of the image stored at `adata.uns["image"]`, and writes a PNG figure under
`0414-inspects/figure/`. It also writes 5x block-averaged image arrays under
`0414-inspects/data/`: one per-channel array named like `0040240-1A.npy` and one
2D reference array. By default the 2D reference is the channel average named like
`0040240-1A-avg.npy`; with `--reference-channel 1 --reference-suffix ch1`, it is
channel 1 named like `0040240-1A-ch1.npy`.

Prompt context:

> There is a file called `0610-xenium-inspect.ipynb` which contains code to inspect a
> custom AnnData object that has a very weird format: it has gene expressions and
> inside one of the `uns` fields it stores a full image. As the first step: create
> Python code under `0414-inspects/` that prints the size of these images and dumps
> them as png figures. Iterate over the AnnData files mentioned in the original
> notebook, labelled through their ID like `1A`, `1B`, ..., now including the data up
> to `8B` when present.

Run with the project Python:

```bash
/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3 0414-inspects/dump_xenium_images.py
```

By default the script discovers every `.h5ad` file in
`/n/fs/ragr-data/datasets/3d_bee_brains/xenium_data`, so newly present labels are
included without editing the file. To restrict labels:

```bash
/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3 0414-inspects/dump_xenium_images.py --labels 1A 1B 2A 2B
```

The saved PNGs are downsampled quicklook figures, not raw full-resolution image
exports. The printed shape is the native stored size. The `.npy` files are
quantitative 5x block averages stored as `float32`.

To regenerate only the `.npy` dumps without PNG quicklooks:

```bash
/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3 0414-inspects/dump_xenium_images.py --skip-figures
```

To save channel 1 as the 2D reference for one sample/label:

```bash
/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3 0414-inspects/dump_xenium_images.py \
  --skip-figures \
  --sample-ids 0040243 \
  --labels 3B \
  --reference-channel 1 \
  --reference-suffix ch1
```
