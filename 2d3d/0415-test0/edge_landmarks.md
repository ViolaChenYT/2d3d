# Contour landmarks

Run sections 1–4 of `compare_patches.ipynb` from this directory. The filename is retained for existing links. Use the cos429 Python environment.

```sh
python -m nbconvert --execute --to notebook --inplace compare_patches.ipynb
```

The notebook takes the prepared Xenium reference, CT volume and pose shortlist. It writes ridge retention, landmark and correspondence figures plus landmark_matches.csv under figure/<sample>_patches/notebook. The standalone patch experiment is separate.

## What qualifies as a feature

The detector traces a skeleton copy as a graph. The descriptors and plots use the full Xenium hysteresis and CT Canny + outline masks. It ignores diagonal shortcuts around square corners. Junctions need at least three sustained branches. Bends need a change of direction over two arms of arm_length steps. Spatial suppression favors junctions, then sharper bends. Endpoints are excluded because a threshold can split one smooth line into several fragments.

## Reading the results

Each landmark has a shape context built from contour pixels in five radial bands and twelve angular bins. Angles are relative to the current pose. This assumes roughly aligned orientations. The matcher tests reciprocal nearest candidates of the same kind within the search radius, then applies the best-to-second distance ratio. A missing runner-up is ambiguous. Rows without a candidate are counted separately in the notebook. Inspect tentative pairs visually before using them to estimate any transform. No anatomical accuracy or pose ranking is inferred.
