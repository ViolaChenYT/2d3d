# Expression inputs for evaluation

`read_expression` loads gene names and cell counts from a Xenium H5AD file.
`normalized` scales each nonempty cell to a total of 10,000 and applies
`log1p`. The multi-section evaluator computes PCA and clusters to measure
expression coherence after registration.

From `0415-test0`, run the following with the saved full-resolution fits.

```bash
python multisection.py --suite focus
```

The [multi-section protocol](../0415-test0/multisection.md) lists outputs in
`data/multisection/` and the settings for the 30-section screen.

# Xenium gene PCA

Requested task: compute five principal components from the 101-gene Xenium
panel and save five channels for downstream experiments.

Run with the cos429 environment:

```bash
python xenium_gene_pca.py
```

The script reads cell expression directly from each h5ad CSR X matrix,
checks that the 101 gene names agree, and aligns gene order across sections.
It fits a shared PCA across all nonzero cells in all 30 sections. Each cell is
normalized to 10,000 counts, log1p transformed, then each gene is centered and
scaled using pooled sample statistics. PCA uses the eigendecomposition of
the standardized 101-by-101 covariance matrix. Each component's largest
absolute loading is made positive to fix its sign reproducibly. Cells receive
equal weight, so larger sections contribute more to the fit. Zero-count cells
receive zero score placeholders and have expression_valid=False.

Outputs in data/xenium_gene_pca5:

- pca_model.npz contains gene order, means, scales, five loadings, eigenvalues,
  variance ratios, normalization target, and fitting cell count.
- manifest.json records source files, settings, dimensions, and counts.
- Each section directory contains cells.npz with cell IDs, five scores,
  spatial coordinates in microns and local image pixels.
- channels.npy has float32 shape (5,H,W), ordered PC1 through PC5.
- expression_valid.npy identifies cells used in the spatial image.
- support_mask.npy identifies spatial pixels with expression support.

Spatial construction uses x,y microns / 0.2125 minus crop_coords/min.
The existing image dimensions define the grid. Binning uses the same factor
5 and cropped lower/right edges as dump_xenium_images.py. Both score sums
and cell counts are Gaussian filtered with sigma 10 microns, truncated at
3 sigma. Their ratio is the average local expression score. Pixels with
smoothed counts <= 1e-6 are zero-filled and marked unsupported. Zero-count
cells are excluded from the image. These are smoothed centroid maps.
The source cell scores remain available for alternative rasterization.

PCA scores are signed. Use support_mask.npy to distinguish unsupported pixels
from true zero scores. These image channels retain the native Xenium crop
orientation and require the spatial alignment transform for volume training.
They can be loaded with numpy.load; the first axis selects PC1 through PC5.
The training program currently averages multichannel references for MSE.

All numeric settings are exposed through --components, --target-sum,
--pixel-size, --downscale, and --sigma-um. Input/output directories are
configurable. Re-running replaces the same outputs.
