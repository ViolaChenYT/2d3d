# plot_volume_xenium_overview.py

This script creates the initial comparison figure for planning alignment between
the 3D volume and the Xenium intensity images.

Prompt context:

> The ultimate goal is to re-center the average intensity image so it could be
> aligned into the 3D volume from a potentially different modality. As an initial
> step, simply make a figure showing every slice in the 3D volume along z axis
> split by 50 pixels on one row, and all downsampled Xenium images on the other row.

The script reads the volume TIFF at
`/n/fs/ragr-data/datasets/3d_bee_brains/Z1224-18TF_Segmentation-Interpolated.tif`
as `ZCYX`, uses channel 0, and samples z planes with `--z-step 50`. It reads the
Xenium average intensity files from `0414-inspects/data/*-avg.npy`.

Run after generating the Xenium `.npy` files:

```bash
/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3 0414-inspects/plot_volume_xenium_overview.py
```

The default output is `0414-inspects/figure/volume_z_xenium_overview.png`.
