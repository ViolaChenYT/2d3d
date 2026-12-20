"""Shared CT and Xenium edges and affine coordinate helpers."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, feature, filters, morphology


@dataclass
class Params:
    # edges
    ct_canny_sigma: float = 3.0
    ct_canny_quant: tuple = (0.75, 0.90)
    xen_pad_value: float = 0.0          # prepared Xenium refs pad with exactly 0
    xen_density_sigma: float = 1.5
    xen_ridge_sigmas: tuple = (2, 3, 4)
    xen_ridge_pct: float = 85
    xen_close_r: int = 3
    min_edge_len: int = 30
    # Optional local contrast enhancement before Sato. Preserve existing runs by default.
    xen_clahe_clip: float = 0.0
    xen_clahe_tile: int = 64
    xen_hysteresis_pct: tuple | None = None  # enables directional ridge suppression
    xen_nms_sigma: float = 1.5


# ============================================================================ preprocessing
def norm01(x, lo=1, hi=99.5):
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / (b - a + 1e-8), 0, 1)


def tissue_mask(img01, sigma=4, frac=1.0):
    s = filters.gaussian(img01, sigma)
    m = morphology.remove_small_objects(s > frac * filters.threshold_otsu(s), max_size=2000)
    return ndi.binary_fill_holes(morphology.closing(m, morphology.disk(7)))


def xenium_density(ref, p: Params, sigma=0.0):
    valid = ref != p.xen_pad_value
    r = np.where(valid, ref, ref[valid].min())
    x = norm01(np.log1p(r - r.min()), 0, 99.8)
    return (filters.gaussian(x, sigma) if sigma else x), valid


def outline(m):
    return m ^ morphology.erosion(m, morphology.disk(1))


# ============================================================================ 1. edges
def ct_edges(ct, p: Params):
    x = norm01(ct)
    m = tissue_mask(x)
    e = feature.canny(x, sigma=p.ct_canny_sigma, low_threshold=p.ct_canny_quant[0],
                      high_threshold=p.ct_canny_quant[1], use_quantiles=True)
    e &= morphology.dilation(m, morphology.disk(6))
    e = morphology.remove_small_objects(e | outline(m), max_size=p.min_edge_len, connectivity=2)
    return dict(img=x, mask=m, edges=e)


def suppress_ridges(ridge, sigma):
    """Keep maxima across a bright ridge along the most negative Hessian direction."""
    if sigma <= 0:
        raise ValueError("xen_nms_sigma must be positive")
    rr, rc, cc = feature.hessian_matrix(
        ridge, sigma=sigma, order="rc", use_gaussian_derivatives=True
    )
    angle = 0.5 * np.arctan2(-2 * rc, cc - rr)
    step = np.stack((np.cos(angle), np.sin(angle)))
    grid = np.indices(ridge.shape)
    plus = ndi.map_coordinates(ridge, grid + step, order=1, mode="nearest")
    minus = ndi.map_coordinates(ridge, grid - step, order=1, mode="nearest")
    curved = rr + cc < np.hypot(rr - cc, 2 * rc)
    return np.where(curved & (ridge > minus) & (ridge >= plus), ridge, 0)


def ridge_hysteresis(peaks, low, high):
    """Keep weak maxima reachable from a strong maximum, including diagonal links."""
    if not 0 <= low <= high:
        raise ValueError("Expected 0 <= low <= high")
    return ndi.binary_propagation(peaks > high, mask=peaks > low,
                                  structure=np.ones((3, 3), dtype=bool))


def xenium_response(ref, p: Params):
    """Compute the shared Xenium stages through the continuous Sato response."""
    x, valid = xenium_density(ref, p)
    m = tissue_mask(x, sigma=6, frac=0.6)
    blurred = filters.gaussian(x, p.xen_density_sigma)
    if not 0 <= p.xen_clahe_clip <= 1 or p.xen_clahe_tile < 1:
        raise ValueError("Use a CLAHE clip limit in [0, 1] and a positive tile size.")
    ridge_input = blurred
    if p.xen_clahe_clip > 0:
        ridge_input = exposure.equalize_adapthist(
            blurred, kernel_size=p.xen_clahe_tile, clip_limit=p.xen_clahe_clip
        )
    ridge = filters.sato(ridge_input, sigmas=p.xen_ridge_sigmas, black_ridges=False)
    ridge *= morphology.erosion(m, morphology.disk(3))
    return dict(img=x, mask=m, ridge=ridge, blurred=blurred, ridge_input=ridge_input,
                valid=morphology.erosion(valid, morphology.disk(3)))


def xenium_edges(ref, p: Params):
    result = xenium_response(ref, p)
    m, ridge, valid = result["mask"], result["ridge"], result["valid"]
    baseline = (ridge > np.percentile(ridge[m], p.xen_ridge_pct)) | outline(m)
    result["edges"] = clean_ridges(morphology.closing(baseline, morphology.disk(p.xen_close_r)),
                                   valid, p.min_edge_len)
    if p.xen_hysteresis_pct is None:
        return result
    result["peaks"] = suppress_ridges(ridge, p.xen_nms_sigma)
    return threshold_ridges(result, p.xen_hysteresis_pct, p.min_edge_len)


def clean_ridges(binary, valid, min_length):
    return morphology.remove_small_objects(morphology.skeletonize(binary) & valid,
                                           max_size=min_length, connectivity=2)


def threshold_ridges(source, percentiles, min_length):
    """Set min_length=None to use hysteresis directly without cleanup or an outline."""
    low, high = percentiles
    if not 0 <= low < high <= 100:
        raise ValueError("Use 0 <= low < high <= 100 for Xenium hysteresis percentiles")
    # The original distribution avoids the zeros introduced by suppression.
    mask = source["mask"]
    thresholds = np.percentile(source["ridge"][mask], (low, high))
    linked = ridge_hysteresis(source["peaks"], *thresholds)
    edges = linked if min_length is None else clean_ridges(linked | outline(mask), source["valid"], min_length)
    result = dict(source, thresholds=thresholds, linked=linked, edges=edges)
    if "edges" in source:
        result.setdefault("baseline", source["edges"])
    return result


def apply_affine(A, P):
    return P @ A[:, :2].T + A[:, 2]


def lift_to_3d(pose, f, shape):
    """coords3d(h, w) = p + (u - (H-1)/2) e1 + (v - (W-1)/2) e2 with (u, v) = f(h, w)."""
    H, W = shape
    grid = np.indices((H, W)).reshape(2, -1).T.astype(np.float64)
    R = pose.rotation.as_matrix()
    uv = f(grid) - np.array([(H - 1) / 2, (W - 1) / 2])
    return (pose.center + uv[:, :1] * R[:, 0] + uv[:, 1:] * R[:, 1]).reshape(H, W, 3)
