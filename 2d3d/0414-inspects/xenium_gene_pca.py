"""Fit shared PCA to Xenium cell expression and export scores and spatial channels."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter

BASE = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE.parents[1] / "3d_bee_brains" / "xenium_data"
DEFAULT_OUTPUT = BASE / "data" / "xenium_gene_pca5"
DEFAULT_COMPONENTS = 5
DEFAULT_TARGET_SUM = 10000.0
DEFAULT_PIXEL_SIZE = 0.2125
DEFAULT_DOWNSCALE = 5
DEFAULT_SIGMA_UM = 10.0


def read_expression(path, genes=None):
    with h5py.File(path) as f:
        names = f["var/_index"].asstr()[:]
        x = f["X"]
        counts = sparse.csr_matrix(
            (x["data"][:], x["indices"][:], x["indptr"][:]),
            shape=tuple(x.attrs["shape"]),
        ).toarray().astype(np.float64)
    if genes is not None:
        lookup = {gene: i for i, gene in enumerate(names)}
        if set(lookup) != set(genes):
            raise ValueError(f"Gene panel differs in {path}")
        counts = counts[:, [lookup[gene] for gene in genes]]
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError(f"Invalid expression values in {path}")
    return names, counts


def normalized(counts, target_sum):
    totals = counts.sum(axis=1, keepdims=True)
    return np.log1p(counts * np.divide(target_sum, totals,
                                     out=np.zeros_like(totals), where=totals > 0))


def export_images(path, scores, nonzero, directory, args):
    with h5py.File(path) as f:
        xy = f["obsm/spatial"][:]
        origin = f["uns/crop_coords/min"][:]
        height, width = f["uns/image"].shape[-2:]
        ids = f["obs/cell_id"].asstr()[:]
    local = xy / args.pixel_size - origin
    shape = (height // args.downscale, width // args.downscale)
    bins = np.floor(local / args.downscale).astype(int)
    inside = ((bins[:, 0] >= 0) & (bins[:, 0] < shape[1])
              & (bins[:, 1] >= 0) & (bins[:, 1] < shape[0]))
    included = inside & nonzero
    index = bins[included, 1] * shape[1] + bins[included, 0]
    counts = np.bincount(index, minlength=np.prod(shape)).reshape(shape).astype(np.float32)
    sigma = args.sigma_um / (args.pixel_size * args.downscale)
    density = gaussian_filter(counts, sigma=sigma, truncate=3)
    valid = density > 1e-6
    channels = np.lib.format.open_memmap(directory / "channels.npy", mode="w+",
                                        dtype=np.float32, shape=(args.components, *shape))
    for component in range(args.components):
        weighted = np.bincount(index, weights=scores[included, component],
                               minlength=np.prod(shape)).reshape(shape).astype(np.float32)
        smoothed = gaussian_filter(weighted, sigma=sigma, truncate=3)
        channels[component] = np.divide(smoothed, density,
                                       out=np.zeros_like(smoothed), where=valid)
    channels.flush()
    np.save(directory / "support_mask.npy", valid)
    np.savez_compressed(directory / "cells.npz", scores=scores, cell_ids=ids,
                        spatial_um=xy, local_xy_pixels=local,
                        inside_image=inside, crop_origin_xy=origin,
                        image_shape_hw=np.array([height, width]))
    return dict(image_shape=list(channels.shape), excluded_cells=int((~inside).sum()),
                supported_pixels=int(valid.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--components", type=int, default=DEFAULT_COMPONENTS)
    parser.add_argument("--target-sum", type=float, default=DEFAULT_TARGET_SUM)
    parser.add_argument("--pixel-size", type=float, default=DEFAULT_PIXEL_SIZE)
    parser.add_argument("--downscale", type=int, default=DEFAULT_DOWNSCALE)
    parser.add_argument("--sigma-um", type=float, default=DEFAULT_SIGMA_UM)
    args = parser.parse_args()
    paths = sorted(args.input.glob("*.h5ad"))
    if not paths:
        raise ValueError("No h5ad files found")
    if min(args.components, args.target_sum, args.pixel_size, args.downscale, args.sigma_um) <= 0:
        raise ValueError("All numeric parameters must be positive")
    genes, _ = read_expression(paths[0])
    if len(genes) != 101 or args.components > len(genes):
        raise ValueError("Expected the 101-gene panel and at most 101 components")
    total = 0
    sums = np.zeros(len(genes))
    cross = np.zeros((len(genes), len(genes)))
    for path in paths:
        _, counts = read_expression(path, genes)
        x = normalized(counts, args.target_sum)
        valid = counts.sum(axis=1) > 0
        x = x[valid]
        sums += x.sum(axis=0)
        cross += x.T @ x
        total += len(x)
    mean = sums / total
    cov = (cross - total * np.outer(mean, mean)) / (total - 1)
    scale = np.sqrt(np.maximum(np.diag(cov), 0))
    scale[scale < 1e-12] = 1
    covariance = cov / np.outer(scale, scale)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1][:args.components]
    components = eigenvectors[:, order].T
    signs = np.sign(components[np.arange(args.components), np.abs(components).argmax(axis=1)])
    components *= signs[:, None]
    ratios = eigenvalues[order] / np.trace(covariance)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "pca_model.npz", genes=genes.astype(str), mean=mean,
                        scale=scale, components=components, explained_variance=eigenvalues[order],
                        explained_variance_ratio=ratios, fitting_cell_count=total,
                        target_sum=args.target_sum)
    manifest = dict(preprocessing="Normalize each nonzero cell to target_sum, log1p, gene z-score",
                    fit="Shared PCA across all sections, equal weight per nonzero cell",
                    image_method="Gaussian weighted mean of cell scores at centroid bins, truncate=3 sigma",
                    target_sum=args.target_sum, pixel_size_um=args.pixel_size,
                    downscale=args.downscale, sigma_um=args.sigma_um,
                    channels=[f"PC{i+1}" for i in range(args.components)],
                    explained_variance_ratio=ratios.tolist(), fitting_cells=total, sections=[])
    for path in paths:
        _, counts = read_expression(path, genes)
        scores = ((normalized(counts, args.target_sum) - mean) / scale @ components.T).astype(np.float32)
        nonzero = counts.sum(axis=1) > 0
        # Zero-count cells have no expression evidence and are excluded from the image.
        scores[~nonzero] = 0
        stem = path.stem.split("__")[1] + "-" + path.stem.rsplit("_", 1)[1]
        directory = args.output / stem
        directory.mkdir(exist_ok=True)
        image_info = export_images(path, scores, nonzero, directory, args)
        np.save(directory / "expression_valid.npy", nonzero)
        entry = dict(section=stem, source=str(path.resolve()), cells=len(scores),
                     zero_count_cells=int((~nonzero).sum()), **image_info)
        manifest["sections"].append(entry)
        print(entry, flush=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Explained variance", ratios, "total", ratios.sum(), flush=True)


if __name__ == "__main__":
    main()
