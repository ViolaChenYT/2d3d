# region_match.py

Prompt (paraphrased): for each initial pose, align the microCT slice with the Xenium section using
RANSAC on local descriptors (SIFT or MIND) rather than an edge overlay. Not everything will match,
but a set of *confident local matches* on clear structures (arcs, blobs) should give a decent
alignment. Show the result in a figure like `figure/xenium_0040243_3B_result.png`.

What the module does, mapping Xenium pixels (row, col) to CT-slice pixels (row, col):

1. **Salient Xenium keypoints.** These are bright blobs (difference-of-Gaussians), arc and sheath centreline peaks
   (Sato ridge filter), and grid patches whose structure energy is above a percentile. Non-maximum
   suppression keeps them apart.
2. **Descriptor.** Dense MIND self-similarity maps (8 neighbours at dilations 8 and 16 px) are computed on
   heavily smoothed images. Each keypoint samples them on a 7×7 grid with 24 px spacing, giving a
   144 px region-level context. MIND compares each image with itself, so it does not care that the
   two modalities have different intensities. Dense SIFT was tried and returned almost no
   matches across modalities.
3. **Confident matching.** The best CT location is searched within `radius` px of the identity location.
   A match is kept only if it beats the best location at least `excl` px away by the Lowe ratio
   `ratio`. Repeated structures, such as the layered optic-lobe arcs, are therefore dropped rather than
   guessed.
4. **2-point RANSAC.** A similarity transform is fitted with MSAC scoring and least-squares refits. OpenCV's
   MAGSAC++ only supports full affine, not similarity.
5. **Guided re-matching.** Every keypoint is re-matched within `guided_radius` of the predicted location, then
   a **MAGSAC++ affine** (`cv2.USAC_MAGSAC`) is fitted on those matches.
6. **Smoothed thin-plate spline.** An optional TPS on the affine inliers gives in-plane deformation.

Candidates are ranked by the number of affine inliers. `describe_affine` reports scale, rotation
and the displacement of the image centre. The raw 2×3 translation column refers to pixel (0, 0),
so it mixes scale with the centre position and looks larger than the real shift.
`lift_to_3d` maps a 2D transform back to volume coordinates for one candidate pose. The CT volume is
then sampled once at those coordinates.

All parameters are fields of `MatchParams`. The notebook `region_match_xenium.ipynb` runs the
pipeline on `xenium_0040243_3B` and writes `figure/xenium_0040243_3B_region_matches.png` and
`figure/xenium_0040243_3B_region_result.png`.
