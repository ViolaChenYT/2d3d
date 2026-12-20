"""
semantic_align.py - Align a Xenium section to microCT slices through edge-derived semantic maps.

Pipeline (the 2D map T sends Xenium pixel (row, col) to CT-slice pixel (row, col)):
  1. Edges.     CT: coarse-scale Canny (smooth density boundaries) + tissue outline.
                Xenium: Sato ridge centrelines of log transcript density + outline, gaps closed, thinned.
  2. Regions.   Seeded watershed on the blurred edge map (seeds = points far from every edge),
                so a gap in an edge cannot merge two compartments.
  3. Semantics. Per-region class from a cue shared by both modalities:
                  Xenium: transcripts live in cell bodies -> dense = CELL BODY, sparse = NEUROPIL
                  CT:     neuropil is denser             -> bright = NEUROPIL, dark = CELL BODY
                Thin, elongated regions (optic-lobe strata carved out by layer edges) are LAYERED.
                Each region gets a confidence from how far its median is from the class threshold.
  4. Score.     Confidence-weighted soft Dice per Xenium class against the compatible CT classes
                (Xenium neuropil <-> CT neuropil or layered, cell body <-> cell body, layered <-> neuropil
                or layered), plus a tissue-silhouette Dice that anchors global placement. Classes are
                weighted equally by default (class_balance), so no class can dominate by its area.
  5. Align.     Coarse similarity search (rotation x scale grid, all translations at once by FFT),
                then Powell affine refinement. Weak priors keep the 2D correction modest: the candidate
                poses already come from silhouette matching (centre shift, rotation, scale, anisotropy).
  6. Deform.    Each confident Xenium region searches a local shift that best overlaps the
                same-class CT map; accepted shifts become control points of a smoothed thin-plate spline.
Candidate poses are ranked by the affine-stage score.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize
from scipy.signal import fftconvolve
from skimage import exposure, feature, filters, measure, morphology, segmentation

OUTSIDE, NEUROPIL, CELLBODY, LAYERED = 0, 1, 2, 3
TISSUE = 0      # channel 0 of the soft maps is the tissue silhouette (label 0 = outside in the label maps)
CLASS_NAMES = {OUTSIDE: "outside", NEUROPIL: "neuropil", CELLBODY: "cell body", LAYERED: "layered"}
CLASS_COLORS = ["black", "tab:blue", "tab:orange", "tab:cyan"]

# rows: Xenium channel, cols: CT channel (0 = tissue silhouette). 1 = these should overlap.
COMPAT = np.array([[1, 0, 0, 0],
                   [0, 1, 0, 1],
                   [0, 0, 1, 0],
                   [0, 1, 0, 1]], dtype=float)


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
    # regions
    edge_blur: float = 3.0
    seed_min_dist: int = 12
    min_region_area: int = 400
    # semantics
    class_sigma: float = 4.0            # smoothing of the intensity used to classify regions
    layered_width: float = 14.0         # 2*area/perimeter below this ...
    layered_elong: float = 2.5          # ... and major/minor axis above this -> LAYERED
    # scoring
    soft_sigma: float = 4.0             # blur of the one-hot class maps
    tissue_weight: float = 1.0          # weight of the tissue-silhouette channel
    class_balance: bool = True          # True: every class present counts equally; False: weight by class mass
                                        # (mass weighting lets a map that calls almost everything one class win)
    eval_ds: int = 2                    # evaluation grid stride for the affine refinement
    # coarse search
    thetas_deg: tuple = tuple(range(-12, 13, 3))
    scales: tuple = (0.90, 0.95, 1.00, 1.05, 1.10)
    max_shift: int = 90
    coarse_ds: int = 3
    # priors (score units: Dice); a deviation of one "sigma" costs prior_weight
    prior_weight: float = 0.02
    shift_sigma: float = 40.0           # px, displacement of the image centre
    rot_sigma_deg: float = 8.0
    scale_sigma: float = 0.08           # in log-scale
    aniso_sigma: float = 0.05           # in log-anisotropy
    # deformation
    local_radius: int = 30              # px a confident region may move beyond the affine
    local_margin: int = 20
    min_conf: float = 0.5
    min_gain: float = 0.02              # accept a local shift only if region Dice improves this much
    tps_smoothing: float = 5e3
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


# ============================================================================ 2. regions
def regions_from_edges(edges, mask, p: Params):
    """Seeded watershed on the blurred edge map; seeds = local maxima of the distance to the nearest edge."""
    relief = filters.gaussian(edges.astype(float), p.edge_blur)
    dist = ndi.distance_transform_edt(~edges)
    seeds = feature.peak_local_max(dist, min_distance=p.seed_min_dist, labels=mask.astype(int), exclude_border=False)
    markers = np.zeros(mask.shape, int)
    markers[tuple(seeds.T)] = np.arange(1, len(seeds) + 1)
    lab = segmentation.watershed(relief, markers, mask=mask)
    small = np.flatnonzero(np.bincount(lab.ravel()) < p.min_region_area)
    lab = segmentation.watershed(relief, np.where(np.isin(lab, small), 0, lab), mask=mask)
    return measure.label(lab, background=0)


# ============================================================================ 3. semantics
def classify_regions(lab, value, bright_class, p: Params):
    """Per-region class + confidence. `bright_class` is the class of regions above the threshold."""
    dark_class = CELLBODY if bright_class == NEUROPIL else NEUROPIL
    props = measure.regionprops(lab, intensity_image=value)
    n = lab.max()
    med = np.full(n + 1, np.nan)
    area = np.zeros(n + 1)
    layered = np.zeros(n + 1, bool)
    for r in props:
        med[r.label] = np.median(value[tuple(r.coords.T)])
        area[r.label] = r.area
        width = 2 * r.area / max(r.perimeter, 1)
        elong = r.major_axis_length / max(r.minor_axis_length, 1)
        layered[r.label] = width < p.layered_width and elong > p.layered_elong
    ok = np.isfinite(med) & (area > 0) & ~layered
    thr = filters.threshold_otsu(np.repeat(med[ok], np.maximum((area[ok] // 50).astype(int), 1)))
    spread = np.subtract(*np.percentile(med[ok], [75, 25])) + 1e-8
    cls = np.where(med > thr, bright_class, dark_class)
    cls[layered] = LAYERED
    conf = np.clip(np.abs(med - thr) / (0.5 * spread), 0, 1)
    conf[layered] = 1.0
    cls[0], conf[0] = OUTSIDE, 0.0
    return dict(lab=lab, cls=cls, conf=conf, thr=thr, sem=cls[lab], conf_map=conf[lab])


def xenium_semantics(ref, p: Params):
    E = xenium_edges(ref, p)
    lab = regions_from_edges(E["edges"], E["mask"], p)
    dens, _ = xenium_density(ref, p, p.class_sigma)
    S = classify_regions(lab, dens, bright_class=CELLBODY, p=p)      # dense transcripts = cell bodies
    return {**E, **S}


def ct_semantics(ct, p: Params):
    E = ct_edges(ct, p)
    lab = regions_from_edges(E["edges"], E["mask"], p)
    S = classify_regions(lab, filters.gaussian(E["img"], p.class_sigma), bright_class=NEUROPIL, p=p)
    return {**E, **S}


def soft_maps(S, p: Params, weighted=True, n_classes=4):
    """(n_classes, H, W) blurred one-hot maps, optionally scaled by region confidence."""
    w = S["conf_map"] if weighted else np.ones_like(S["conf_map"])
    maps = [filters.gaussian((S["sem"] > 0).astype(np.float32), p.soft_sigma)]         # channel 0: tissue
    for c in range(1, n_classes):
        maps.append(filters.gaussian((S["sem"] == c).astype(np.float32) * w, p.soft_sigma))
    return np.stack(maps).astype(np.float32)


# ============================================================================ 4. score
def class_weights(p: Params):
    w = np.ones(4)
    w[TISSUE] = p.tissue_weight
    return w


def soft_dice(Xm, Cw, p: Params):
    """Xm: Xenium soft maps (4, N) on evaluation points; Cw: CT soft maps sampled at T(points) (4, N).
    Per Xenium class a: Dice(X_a, sum_b COMPAT[a,b] C_b); combined weighted by Xenium class mass."""
    w = class_weights(p)
    C_tilde = COMPAT @ Cw
    inter = (Xm * C_tilde).sum(1)
    denom = Xm.sum(1) + C_tilde.sum(1)
    d = 2 * inter / np.maximum(denom, 1e-8)
    mass = (Xm.sum(1) > 0) * w if p.class_balance else Xm.sum(1) * w
    return float((d * mass).sum() / max(mass.sum(), 1e-8)), d


# ============================================================================ 5. affine alignment
def apply_affine(A, P):
    return P @ A[:, :2].T + A[:, 2]


def similarity(theta, s, t, center):
    R = s * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return np.hstack([R, (center - R @ center + t)[:, None]])


def _warp_maps(maps, A, out_shape):
    """Resample maps (K,H,W) so that out[y] = maps[A(y)] (A maps output (row,col) -> input (row,col))."""
    S = np.array([[0, 1], [1, 0]])
    M = np.empty((2, 3))
    M[:, :2] = S @ A[:, :2] @ S
    M[:, 2] = S @ A[:, 2]
    return np.stack([cv2.warpAffine(m, M, (out_shape[1], out_shape[0]),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0) for m in maps])


def coarse_search(XM, CM, p: Params):
    """Similarity grid; for every (theta, s) all translations scored at once by FFT cross-correlation.
    Numerator and CT mass use the full CT maps, so the score approximates soft Dice."""
    H, W = XM.shape[1:]
    ds = p.coarse_ds
    ctr = np.array([(H - 1) / 2, (W - 1) / 2])
    w = class_weights(p)
    Ct = np.einsum("ab,bhw->ahw", COMPAT, CM)[:, ::ds, ::ds]                 # CT maps compatible with each Xenium class
    ct_mass = Ct.sum((1, 2))
    ms = p.max_shift // ds
    c0 = np.array(Ct.shape[1:]) // 2
    best = (-np.inf, None)
    for th in np.deg2rad(p.thetas_deg):
        for s in p.scales:
            A = similarity(th, s, np.zeros(2), ctr)                             # Xenium -> CT
            # Xenium maps pushed into the CT frame: Xc(y) = X(A^-1 y)
            Ainv = np.linalg.inv(np.vstack([A, [0, 0, 1]]))[:2]
            Xc = _warp_maps(XM, Ainv, (H, W))[:, ::ds, ::ds]
            x_mass = Xc.sum((1, 2))
            num = np.zeros((2 * ms + 1, 2 * ms + 1))
            den_w = 0.0
            for a in range(4):
                if w[a] == 0 or x_mass[a] <= 0:
                    continue
                corr = fftconvolve(Ct[a], Xc[a][::-1, ::-1], mode="same")
                win = corr[c0[0] - ms:c0[0] + ms + 1, c0[1] - ms:c0[1] + ms + 1]
                m = 1.0 if p.class_balance else x_mass[a]
                num += w[a] * m * 2 * win / (x_mass[a] + ct_mass[a])
                den_w += w[a] * m
            sc = num / max(den_w, 1e-8)
            yy, xx = (np.indices(sc.shape) - ms) * ds
            sc -= p.prior_weight * (((yy ** 2 + xx ** 2) / p.shift_sigma ** 2)
                                    + (np.degrees(th) / p.rot_sigma_deg) ** 2 + (np.log(s) / p.scale_sigma) ** 2)
            k = np.unravel_index(np.argmax(sc), sc.shape)
            if sc[k] > best[0]:
                # correlation peak at shift k means CT content sits at Xenium-content + shift
                t = (np.array(k) - ms) * ds
                best = (float(sc[k]), similarity(th, s, t, ctr))
    return best


def eval_points(S, p: Params, margin=25):
    m = morphology.dilation(S["lab"] > 0, morphology.disk(margin))
    P = np.argwhere(m[::p.eval_ds, ::p.eval_ds]).astype(float) * p.eval_ds
    return P


def sample_maps(maps, P):
    return np.stack([ndi.map_coordinates(m, P.T, order=1, mode="constant") for m in maps])


def prior_penalty(L, shift, p: Params):
    """Weak Gaussian priors (in Dice units) on centre shift, rotation, log-scale and log-anisotropy."""
    sv = np.linalg.svd(L, compute_uv=False)
    rot = np.degrees(np.arctan2(L[1, 0] - L[0, 1], L[0, 0] + L[1, 1]))
    return p.prior_weight * ((shift ** 2).sum() / p.shift_sigma ** 2 + (rot / p.rot_sigma_deg) ** 2
                             + (np.log(np.sqrt(sv[0] * sv[1])) / p.scale_sigma) ** 2
                             + (np.log(sv[0] / sv[1]) / p.aniso_sigma) ** 2)


def refine_affine(XM, CM, Sx, A0, p: Params):
    P = eval_points(Sx, p)
    Xm = sample_maps(XM, P)
    H, W = XM.shape[1:]
    c = np.array([(H - 1) / 2, (W - 1) / 2])
    L0, t0 = A0[:, :2], apply_affine(A0, c[None])[0]
    unpack = lambda x: (L0 + x[:4].reshape(2, 2) * 0.05, t0 + x[4:] * 5)

    def objective(x):
        L, t = unpack(x)
        return soft_dice(Xm, sample_maps(CM, (P - c) @ L.T + t), p)[0]

    cost = lambda x: -objective(x) + prior_penalty(unpack(x)[0], unpack(x)[1] - c, p)
    r = minimize(cost, np.zeros(6), method="Powell", options=dict(xtol=1e-3, ftol=1e-6, maxfev=3000))
    L, t = unpack(r.x)
    return np.hstack([L, (t - L @ c)[:, None]]), objective(r.x), objective(np.zeros(6))


def score_map(XM, CM, Sx, f, p: Params):
    P = eval_points(Sx, p)
    return soft_dice(sample_maps(XM, P), sample_maps(CM, f(P)), p)


# ============================================================================ 6. confident-region deformation
def local_region_shifts(Sx, XM, CM, A, p: Params):
    """For each confident Xenium region: best local shift (within local_radius) of the CT maps already
    warped by A, measured as soft Dice of that region's class against the compatible CT classes."""
    H, W = Sx["lab"].shape
    grid = np.indices((H, W)).reshape(2, -1).T.astype(np.float64)
    Cw = sample_maps(CM, apply_affine(A, grid)).reshape(CM.shape)              # CT maps in the Xenium frame
    Ct = np.einsum("ab,bhw->ahw", COMPAT, Cw)
    R, mg = p.local_radius, p.local_margin
    out = []
    for r in measure.regionprops(Sx["lab"]):
        i = r.label
        cls, conf = Sx["cls"][i], Sx["conf"][i]
        if cls == OUTSIDE or conf < p.min_conf:
            continue
        r0, c0, r1, c1 = r.bbox
        r0, c0, r1, c1 = max(r0 - mg, 0), max(c0 - mg, 0), min(r1 + mg, H), min(c1 + mg, W)
        tmpl = filters.gaussian((Sx["lab"][r0:r1, c0:c1] == i).astype(float), p.soft_sigma)
        R0, C0, R1, C1 = max(r0 - R, 0), max(c0 - R, 0), min(r1 + R, H), min(c1 + R, W)
        tgt = Ct[cls, R0:R1, C0:C1]
        corr = fftconvolve(tgt, tmpl[::-1, ::-1], mode="valid")                 # corr[dy, dx]: template at (R0+dy, C0+dx)
        ct_sq = fftconvolve(tgt, np.ones_like(tmpl), mode="valid")              # CT mass under the template window
        dice = 2 * corr / (tmpl.sum() + ct_sq + 1e-8)
        oy, ox = r0 - R0, c0 - C0                                               # zero-shift position
        k = np.unravel_index(np.argmax(dice), dice.shape)
        gain = dice[k] - dice[oy, ox]
        shift = np.array(k) - [oy, ox]
        # uniqueness: best response at least R/2 away from the winner must be clearly lower
        yy, xx = np.indices(dice.shape)
        far = (yy - k[0]) ** 2 + (xx - k[1]) ** 2 > (R / 2) ** 2
        second = dice[far].max() if far.any() else 0.0
        out.append(dict(label=i, cls=cls, conf=conf, centroid=np.array(r.centroid), shift=shift,
                        dice0=float(dice[oy, ox]), dice=float(dice[k]), gain=float(gain),
                        peak_ratio=float(dice[k] / max(second, 1e-8)),
                        accepted=bool(gain >= p.min_gain and np.hypot(*shift) <= R)))
    return out


def tps_from_shifts(A, shifts, shape, p: Params):
    """f(P) = A(P + g(P)): g is a smoothed TPS through accepted region centroids (plus zero-shift anchors
    on a coarse grid of the frame border so the map stays near-affine far from confident regions)."""
    acc = [s for s in shifts if s["accepted"]]
    if len(acc) < 3:
        return lambda P: apply_affine(A, P), acc
    X = np.array([s["centroid"] for s in acc])
    D = np.array([s["shift"] for s in acc], float)
    H, W = shape
    br = np.linspace(0, H - 1, 6)
    bc = np.linspace(0, W - 1, 4)
    border = np.array([(r, c) for r in br for c in bc if r in (br[0], br[-1]) or c in (bc[0], bc[-1])])
    X = np.vstack([X, border])
    D = np.vstack([D, np.zeros((len(border), 2))])
    rbf = RBFInterpolator(X, D, kernel="thin_plate_spline", smoothing=p.tps_smoothing, degree=1)
    return (lambda P: apply_affine(A, P + rbf(P))), acc


def describe_affine(A, shape):
    c = np.array([(shape[0] - 1) / 2, (shape[1] - 1) / 2])
    sv = np.linalg.svd(A[:, :2], compute_uv=False)
    return dict(scale=float(np.sqrt(sv[0] * sv[1])), aniso=float(sv[0] / sv[1]),
                rot_deg=float(np.degrees(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))),
                centre_shift=apply_affine(A, c[None])[0] - c)


# ============================================================================ 3D lifting
def lift_to_3d(pose, f, shape):
    """coords3d(h, w) = p + (u - (H-1)/2) e1 + (v - (W-1)/2) e2 with (u, v) = f(h, w)."""
    H, W = shape
    grid = np.indices((H, W)).reshape(2, -1).T.astype(np.float64)
    R = pose.rotation.as_matrix()
    uv = f(grid) - np.array([(H - 1) / 2, (W - 1) / 2])
    return (pose.center + uv[:, :1] * R[:, 0] + uv[:, 1:] * R[:, 1]).reshape(H, W, 3)


def sample_volume(vol, coords):
    return ndi.map_coordinates(vol, np.moveaxis(coords, -1, 0), order=1, mode="nearest").astype(np.float32)


def warp_to_xenium(img, f, shape, order=1):
    grid = np.indices(shape).reshape(2, -1).T.astype(np.float64)
    return ndi.map_coordinates(img, f(grid).T, order=order, mode="constant").reshape(shape)


# ============================================================================ driver
def align_candidate(ct, Sx, XM, p: Params):
    Sc = ct_semantics(ct, p)
    CM = soft_maps(Sc, p)
    ident = lambda P: P
    s_id = score_map(XM, CM, Sx, ident, p)[0]
    s_coarse, A0 = coarse_search(XM, CM, p)
    A, s_aff, s_start = refine_affine(XM, CM, Sx, A0, p)
    return dict(ct=ct, S=Sc, CM=CM, A0=A0, A=A, score_identity=s_id, score_coarse=s_start, score_affine=s_aff)
