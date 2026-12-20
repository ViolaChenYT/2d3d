# Rough alignment to CT depth 500

Run after [exporting the channel stacks and averages](dump_xenium_images.md)
from `0414-inspects`.

```bash
python rough_align_xenium_to_volume.py
```

The reference is channel 0 at depth 500 of the segmented CT TIFF. For
each `data/*-avg.npy`, the aligner normalizes intensities, extracts tissue
masks, matches centroids and principal axes, then scores candidate flips
and scales. It saves the aligned average and moving-to-fixed affine as
`data/<section>-avg-rough-aligned-z500.npy` and
`data/<section>-avg-rough-affine-z500.npz`. Inspect the diagnostic PNGs
under `figure/` before [preparing the 3B crop](prepare_xenium_train_input.md).
