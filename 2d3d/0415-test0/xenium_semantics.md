# xenium_semantics.py

Prompt (paraphrased): the Xenium semantic segmentation used by `semantic_align` is weaker than it
could be. Find what gives the best results, including whether clustering the 101-gene panel helps.

The module puts every Xenium source onto the prepared reference grid (`data/<sample>_ref.npy`, 900×500):

- **Morphology stains.** The native 5-channel image is in `0414-inspects/data/<slide>-<section>.npy`.
  It is warped with the rough affine of the `avg` reference and cropped like `*_prep.npz`.
  Channel 0 is a nuclear stain: cell bodies. Channel 1 is a membrane/boundary stain: bright
  neuropil, with optic-lobe layering visible much as in the CT. Channel 4 is empty. The warped stack is
  cached as `data/<sample>_stains.npy`.
- **Cells.** These come from the section's h5ad. Microns are converted to full-resolution pixels
  (`/0.2125 − crop origin`), then to native pixel centres (`/5 − 0.5`), then through the affine and crop.
  Cell density lands on the bright cell-body rind of the reference, which checks the mapping.
- **Leiden clusters** of normalised expression (counts/100, log1p, scaled, 30 PCs, 15 neighbours,
  resolution 0.6) are cached as `data/<sample>_leiden_r0.6.npz` with the top marker genes. The clusters are spatially
  coherent: lamina and optic-lobe rims, medulla cortex, Kenyon-cell clumps at the calyces, and one
  glia-like cluster scattered through the neuropil (detected automatically as the cluster most
  enriched in low-nuclear-density pixels).

Semantic variants have the same layout `semantic_align` expects (`lab, cls, conf, sem, conf_map, img`):

| variant | regions | class |
|---|---|---|
| `avg` | ridge edges of the averaged image | Otsu on log intensity (original) |
| `dapi` | pixel-level | Otsu on smoothed nuclear stain |
| `membrane` | Canny regions of the membrane stain (CT pipeline) | bright membrane = neuropil |
| `membrane_dapi` | Canny regions of the membrane stain | Otsu on region nuclear-stain medians |
| `domains` | k-means spatial domains on cell-type composition + density + stains | a domain is cell body if its non-glia cell density is above the largest gap in log density |
| `membrane_domains` | Canny regions of the membrane stain | majority domain class |

The comparison in `xenium_semantics.ipynb` puts every variant through the same CT semantics and
alignment for all candidate poses. It reports the **class-balanced** agreement: the mean of the neuropil
and cell-body Dice. `membrane_dapi` agrees best with the CT, with balanced Dice ≈ 0.45 against 0.33 for
the original. It also separates the top candidate most clearly. The `domains` map is the most
anatomically detailed, but it does not score better, because the CT's dark/bright split is coarser than
"cell-body rind vs neuropil". Finer CT classes (pixel-level Otsu) did not change this.
