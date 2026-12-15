"""
xenium_semantics.py - Xenium semantic maps (neuropil / cell body) in the prepared training frame.

Sources that are put on the prepared (H, W) reference grid of `data/<sample>_ref.npy`:
  * morphology stains of the native Xenium image: channel 0 = nuclear stain (DAPI-like),
    channel 1 = membrane / boundary stain (bright neuropil, CT-like layering); 2-3 other stains;
  * cells from the h5ad (101-gene panel): centroids, Leiden clusters of normalised expression.
Mapping: h5ad microns -> full-res pixels (/0.2125 - crop origin) -> native image (/5, pixel centres)
-> rough affine of the `avg` reference (skimage (x, y) convention) -> crop (row0, col0) of the prep step.

Semantic variants (all return the dict expected by semantic_align: lab, cls, conf, sem, conf_map, img):
  avg            : the original edge/ridge pipeline on the averaged image (semantic_align.xenium_semantics)
  dapi           : pixel-level Otsu on smoothed nuclear stain (dense nuclei = cell body)
  membrane       : membrane channel through the CT pipeline (Canny regions, bright = neuropil)
  membrane_dapi  : membrane-channel edge regions, each classified by its nuclear-stain median   <- best for CT
  domains        : spatial domains = k-means on local cell-type composition + cell density + stains;
                   a domain is cell body if its non-glia cell density is above the largest gap in log density
  membrane_domains: membrane-channel regions labelled by their majority domain class
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from skimage import filters, measure, morphology

import semantic_align as sa

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
ROUGH_DIR = BASE.parent / "0414-inspects" / "data"
H5AD_DIR = BASE.parents[1] / "3d_bee_brains" / "xenium_data"
PIXEL_UM, DOWNSCALE = 0.2125, 5
NUCLEAR, MEMBRANE = 0, 1


# ============================================================================ frame mapping
def _ids(sample):
    """'xenium_0040243_3B' -> ('0040243', '3B')."""
    _, slide, section = sample.split("_")[:3]
    return slide, section


def frame(sample):
    """Rough affine (native (x,y) -> fixed (x,y)), crop offsets and the prepared shape."""
    with np.load(DATA_DIR / f"{sample}_prep.npz") as p:
        r0, c0 = int(p["row0"]), int(p["col0"])
        shape = tuple(int(v) for v in p["ref_shape"])
        aligned = Path(str(p["reference_path"]))
    stem, _, depth = aligned.stem.rpartition("-rough-aligned-z")
    directory = aligned.parent if aligned.exists() else ROUGH_DIR
    with np.load(directory / f"{stem}-rough-affine-z{depth}.npz") as z:
        M = z["moving_to_fixed_affine"].astype(np.float64)
    return M, r0, c0, shape, directory


def native_xy_to_ref_rc(sample, xy):
    M, r0, c0, _, _ = frame(sample)
    f = xy @ M[:2, :2].T + M[:2, 2]
    return np.stack([f[:, 1] - r0, f[:, 0] - c0], -1)


def warp_native_to_ref(sample, img, order=1):
    M, r0, c0, (H, W), _ = frame(sample)
    Minv = np.linalg.inv(M)
    rr, cc = np.indices((H, W)).astype(np.float64)
    fx, fy = cc + c0, rr + r0
    nx = Minv[0, 0] * fx + Minv[0, 1] * fy + Minv[0, 2]
    ny = Minv[1, 0] * fx + Minv[1, 1] * fy + Minv[1, 2]
    return ndi.map_coordinates(img, [ny, nx], order=order, mode="constant", cval=0).astype(np.float32)


def stain_channels(sample, cache=True):
    """(C, H, W) native morphology stains warped to the prepared frame (cached in data/)."""
    path = DATA_DIR / f"{sample}_stains.npy"
    if cache and path.exists():
        return np.load(path)
    slide, section = _ids(sample)
    _, _, _, _, directory = frame(sample)
    native = np.load(directory / f"{slide}-{section}.npy", mmap_mode="r")
    out = np.stack([warp_native_to_ref(sample, np.asarray(native[i])) for i in range(native.shape[0])])
    if cache:
        np.save(path, out)
    return out


def h5ad_path(sample):
    slide, section = _ids(sample)
    hits = sorted(H5AD_DIR.glob(f"*__{slide}__*_{section}.h5ad"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one h5ad for {sample} in {H5AD_DIR}, found {hits}")
    return hits[0]


def load_cells(sample):
    with h5py.File(h5ad_path(sample)) as f:
        xy = f["obsm/spatial"][:]
        origin = f["uns/crop_coords/min"][:]
        x = f["X"]
        X = sparse.csr_matrix((x["data"][:], x["indices"][:], x["indptr"][:]), shape=tuple(x.attrs["shape"]))
        genes = f["var/_index"].asstr()[:]
    native = (xy / PIXEL_UM - origin) / DOWNSCALE - 0.5       # pixel centres of the 5x block average
    return dict(rc=native_xy_to_ref_rc(sample, native), X=X, genes=genes)


def rasterize(rc, shape, weights=None, sigma=0.0):
    q = np.round(rc).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < shape[0]) & (q[:, 1] >= 0) & (q[:, 1] < shape[1])
    out = np.zeros(shape, np.float64)
    np.add.at(out, (q[ok, 0], q[ok, 1]), 1.0 if weights is None else weights[ok])
    return ndi.gaussian_filter(out, sigma) if sigma else out


# ============================================================================ gene clusters
def leiden_clusters(sample, resolution=0.6, min_counts=10, n_pcs=30, n_neighbors=15, seed=0, cache=True):
    """Leiden clusters of normalised (counts/100, log1p, scaled) expression. Cached in data/."""
    path = DATA_DIR / f"{sample}_leiden_r{resolution:g}.npz"
    if cache and path.exists():
        with np.load(path) as z:
            return dict(rc=z["rc"], lab=z["lab"], markers=z["markers"])
    import anndata as ad
    import scanpy as sc
    cells = load_cells(sample)
    a = ad.AnnData(cells["X"].astype(np.float32))
    a.var_names = cells["genes"]
    keep = np.asarray(a.X.sum(1)).ravel() >= min_counts
    a, rc = a[keep].copy(), cells["rc"][keep]
    sc.pp.normalize_total(a, target_sum=100)
    sc.pp.log1p(a)
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(a, n_neighbors=n_neighbors, random_state=seed)
    sc.tl.leiden(a, resolution=resolution, flavor="igraph", n_iterations=2, random_state=seed)
    lab = a.obs["leiden"].astype(int).values
    sc.tl.rank_genes_groups(a, "leiden", method="wilcoxon")
    names = a.uns["rank_genes_groups"]["names"]
    markers = np.array([[names[str(k)][i] for i in range(3)] for k in range(lab.max() + 1)])
    if cache:
        np.savez(path, rc=rc, lab=lab, markers=markers)
    return dict(rc=rc, lab=lab, markers=markers)


def neuropil_fraction(cl, neuropil_mask):
    """Per cluster: fraction of its cells whose centroid lies in `neuropil_mask`."""
    q = np.round(cl["rc"]).astype(int)
    H, W = neuropil_mask.shape
    ok = (q[:, 0] >= 0) & (q[:, 0] < H) & (q[:, 1] >= 0) & (q[:, 1] < W)
    inside = np.zeros(len(q), bool)
    inside[ok] = neuropil_mask[q[ok, 0], q[ok, 1]]
    return np.array([inside[cl["lab"] == k].mean() if (cl["lab"] == k).any() else 0.0
                     for k in range(cl["lab"].max() + 1)])


def glia_like_clusters(cl, neuropil_mask, min_frac=0.2):
    """The single cluster most enriched inside neuropil (glia sit among synapses, not in the rinds).
    Glia also line neuropil borders, so even this cluster has well under half its cells strictly inside."""
    frac = neuropil_fraction(cl, neuropil_mask)
    k = int(np.argmax(frac))
    return [k] if frac[k] >= min_frac else []


# ============================================================================ variants
def from_pixel_score(score, tissue, high_class=sa.CELLBODY, min_area=300, img=None):
    """2-class map from Otsu on a pixel score inside tissue; connected components become regions."""
    low_class = sa.NEUROPIL if high_class == sa.CELLBODY else sa.CELLBODY
    thr = filters.threshold_otsu(score[tissue])
    spread = np.subtract(*np.percentile(score[tissue], [75, 25])) + 1e-8
    hi = morphology.remove_small_objects(morphology.opening((score > thr) & tissue, morphology.disk(2)), max_size=min_area)
    lo = morphology.remove_small_objects(tissue & ~hi, max_size=min_area)
    sem = np.zeros(tissue.shape, int)
    sem[hi], sem[lo] = high_class, low_class
    lab = np.zeros(tissue.shape, int)
    n = 0
    for m in (hi, lo):
        l, k = measure.label(m, return_num=True)
        lab[m] = l[m] + n
        n += k
    cls, conf = np.zeros(n + 1, int), np.zeros(n + 1)
    pc = np.clip(np.abs(score - thr) / (0.5 * spread), 0, 1)
    for r in measure.regionprops(lab):
        cls[r.label] = sem[tuple(r.coords[0])]
        conf[r.label] = pc[tuple(r.coords.T)].mean()
    return dict(lab=lab, cls=cls, conf=conf, sem=cls[lab], conf_map=conf[lab], img=img, thr=thr)


def label_regions_by_class(lab, sem_source):
    """Give each region of `lab` the majority class of `sem_source`; confidence = majority margin."""
    cls, conf = np.zeros(lab.max() + 1, int), np.zeros(lab.max() + 1)
    for r in measure.regionprops(lab):
        v = sem_source[tuple(r.coords.T)]
        v = v[v > 0]
        if len(v) == 0:
            continue
        f = (v == sa.CELLBODY).mean()
        cls[r.label] = sa.CELLBODY if f > 0.5 else sa.NEUROPIL
        conf[r.label] = abs(f - 0.5) * 2
    return cls, conf


def spatial_domains(cl, stains, tissue, K=6, sigma=3.0, glia=(), seed=0, min_cells=100):
    """k-means over pixels on [local cell-type composition, log cell density, nuclear, membrane]."""
    from sklearn.cluster import KMeans
    shape = tissue.shape
    ks = [k for k in range(cl["lab"].max() + 1) if (cl["lab"] == k).sum() >= min_cells]
    D = np.stack([rasterize(cl["rc"][cl["lab"] == k], shape, sigma=sigma) for k in ks])
    tot = D.sum(0)
    comp = D / (tot + 1e-3)
    non_glia = sum(D[i] for i, k in enumerate(ks) if k not in glia)
    nuc = np.log1p(filters.gaussian(stains[NUCLEAR], sigma, preserve_range=True))
    mem = filters.gaussian(sa.norm01(stains[MEMBRANE]), sigma)
    z = lambda x: (x - x[tissue].mean()) / (x[tissue].std() + 1e-8)
    comp_w = comp / np.sqrt(comp[:, tissue].var(1).sum() + 1e-8)          # composition block ~ unit variance
    feats = np.concatenate([comp_w, np.stack([z(np.log1p(tot * 50)), z(nuc), z(mem)]) / np.sqrt(3)])
    X = feats[:, tissue].T
    rng = np.random.default_rng(seed)
    km = KMeans(K, n_init=10, random_state=seed).fit(X[rng.choice(len(X), min(60000, len(X)), replace=False)])
    dom = np.zeros(shape, int)
    dom[tissue] = km.predict(X) + 1
    oh = np.stack([ndi.uniform_filter((dom == d).astype(float), 9) for d in range(1, K + 1)])
    dom = np.where(tissue, oh.argmax(0) + 1, 0)                            # 9x9 majority filter
    density = np.array([non_glia[dom == d].mean() for d in range(1, K + 1)])
    lc = np.sort(np.log10(density + 1e-4))
    g = int(np.argmax(np.diff(lc)))
    thr = 10 ** ((lc[g] + lc[g + 1]) / 2)                                  # largest gap in log density
    cls_d = np.where(density > thr, sa.CELLBODY, sa.NEUROPIL)
    top = [[ks[i] for i in np.argsort(-comp[:, dom == d].mean(1))[:3]] for d in range(1, K + 1)]
    return dict(dom=dom, density=density, thr=thr, cls_d=cls_d, top_types=top, mem=mem, nuc=nuc)


def domains_to_semantics(D, img=None):
    dom, cls_d, density, thr = D["dom"], D["cls_d"], D["density"], D["thr"]
    lab = np.zeros(dom.shape, int)
    n = 0
    for d in range(1, dom.max() + 1):
        l, k = measure.label(dom == d, return_num=True)
        m = dom == d
        lab[m] = l[m] + n
        n += k
    lab = morphology.remove_small_objects(lab, max_size=200)
    cls, conf = np.zeros(n + 1, int), np.zeros(n + 1)
    for r in measure.regionprops(lab):
        d = dom[tuple(r.coords[0])]
        cls[r.label] = cls_d[d - 1]
        conf[r.label] = np.clip(abs(np.log10(density[d - 1] + 1e-4) - np.log10(thr)), 0.2, 1)   # decades from thr
    return dict(lab=lab, cls=cls, conf=conf, sem=cls[lab], conf_map=conf[lab], img=img)


VARIANTS = ("avg", "dapi", "membrane", "membrane_dapi", "domains", "membrane_domains")


def build_variants(sample, ref, p: sa.Params, which=VARIANTS, K=6, leiden_resolution=0.6, glia=None):
    """Return ({name: semantics dict}, aux) for the requested variants."""
    base = sa.xenium_semantics(ref, p)
    tissue = base["mask"] & (ref != p.xen_pad_value)
    stains = stain_channels(sample)
    nuc = np.log1p(filters.gaussian(stains[NUCLEAR], 4, preserve_range=True))
    mem01 = sa.norm01(stains[MEMBRANE])
    out, aux = {}, dict(tissue=tissue, stains=stains)
    if "avg" in which:
        out["avg"] = base
    dapi = from_pixel_score(nuc, tissue, img=sa.norm01(stains[NUCLEAR]))
    if "dapi" in which:
        out["dapi"] = dapi
    if {"membrane", "membrane_dapi", "membrane_domains"} & set(which):
        E = sa.ct_edges(stains[MEMBRANE], p)
        lab_m = sa.regions_from_edges(E["edges"], tissue, p)
        aux["membrane_edges"], aux["membrane_regions"] = E["edges"], lab_m
        if "membrane" in which:
            out["membrane"] = {**sa.classify_regions(lab_m, filters.gaussian(mem01, p.class_sigma), sa.NEUROPIL, p),
                               "img": mem01, "edges": E["edges"]}
        if "membrane_dapi" in which:
            out["membrane_dapi"] = {**sa.classify_regions(lab_m, nuc, sa.CELLBODY, p), "img": mem01, "edges": E["edges"]}
    if {"domains", "membrane_domains"} & set(which):
        cl = leiden_clusters(sample, leiden_resolution)
        glia = glia_like_clusters(cl, tissue & (dapi["sem"] == sa.NEUROPIL)) if glia is None else list(glia)
        D = spatial_domains(cl, stains, tissue, K=K, glia=glia)
        aux.update(clusters=cl, glia=glia, domains=D)
        sem_d = domains_to_semantics(D, img=mem01)
        if "domains" in which:
            out["domains"] = sem_d
        if "membrane_domains" in which:
            cls, conf = label_regions_by_class(aux["membrane_regions"], sem_d["sem"])
            lab_m = aux["membrane_regions"]
            out["membrane_domains"] = dict(lab=lab_m, cls=cls, conf=conf, sem=cls[lab_m], conf_map=conf[lab_m], img=mem01)
    return out, aux
