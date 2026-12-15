# prepare_xenium_train_input.py

This script prepares a practical CPU-sized training pair for the first real
Xenium alignment attempt using `0415-test0/train.py`.

Prompt context:

> Try aligning one Xenium slice, `0040243-3B`, to the 3D volume using the rough
> alignment parameters. Create necessary input files, run train scripts and
> visualization scripts.

The script reads `0414-inspects/data/0040243-3B-rough-aligned-z500.npy` and
crops it using the same spatial TIFF bounds used for `0415-test0/cropped_img.npy`:

```text
Z: 400:700
Y: 100:1000
X: 250:750
```

For `train.py`, the TIFF crop is reoriented from `Z,Y,X` to `Y,X,Z`, so the
reference image shape is `(900, 500)` and the volume shape is `(900, 500, 300)`.
The default `init_z` is therefore `100`, corresponding to original TIFF `z=500`
inside the cropped `Z=400:700` range. It writes:

- `0415-test0/data/xenium_0040243_3B_ref.npy`
- `0415-test0/data/xenium_0040243_3B_volume.npy`
- `0415-test0/data/xenium_0040243_3B_prep.npz`
- `0414-inspects/data/xenium_0040243_3B_rough_aligned_matching_cropped_img.npy`

Run:

```bash
/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3 0414-inspects/prepare_xenium_train_input.py
```

An already rough-aligned reference can also be a channel-first `(C,H,W)` stack. Cropping and block averaging act on each channel in the same spatial frame. The saved reference retains the channel axis.
