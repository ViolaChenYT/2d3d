# Export Xenium images

From `0414-inspects`, run

```bash
python dump_xenium_images.py --skip-figures
```

Read the image in `uns["image"]` from each H5AD file under
`3d_bee_brains/xenium_data/`. Average 5 × 5 blocks and save the channel
stack as `data/<section>.npy` and the channel average as
`data/<section>-avg.npy`. The benchmark uses the native stack to warp
channel 1 with the affine from [the average](rough_align_xenium_to_volume.md).

Use `--sample-ids 0040243 --labels 3B` to limit the export to the annotated
section. Rerunning replaces that section's arrays.
