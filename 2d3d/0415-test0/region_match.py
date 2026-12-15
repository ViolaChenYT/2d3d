"""
region_match.py - Confident local-structure matching between a Xenium section and microCT slices.

Pipeline (Xenium pixel (row, col) -> CT-slice pixel (row, col)):
  1. Pick salient Xenium keypoints: bright blobs (DoG), arc / sheath centrelines (Sato ridge peaks)
     and patches with strong local structure.
  2. Describe every keypoint with a large-context MIND patch descriptor (modality independent).
  3. Match each keypoint inside a search window of the CT slice and keep only *confident* matches,
     i.e. whose best CT location clearly beats the best location >= `excl` px away (Lowe ratio).
  4. 2-point RANSAC (MSAC scoring + least-squares refit) for a similarity transform.
  5. Guided re-matching in a small window around the predicted location, MAGSAC++ affine on those.
  6. Optional smoothed thin-plate spline on the affine inliers for in-plane deformation.
Candidate poses are ranked by the number of affine inliers (= confident, geometrically consistent matches).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from skimage import feature, filters, morphology


@dataclass
class MatchParams:
    xen_sigma: float = 8.0            # Gaussian on Xenium log density before MIND (suppresses punctate texture)
    ct_sigma: float = 4.0             # Gaussian on the CT slice before MIND
    mind_dilations: tuple = (8, 16)   # MIND self-similarity offsets (8 neighbours per dilation)
    cell: int = 24                    # descriptor = MIND sampled on an n x n grid with this spacing (px)
    n: int = 7                        #   -> footprint (n-1)*cell = 144 px: region-level context
    blob_sigmas: tuple = (4, 20)      # DoG blob size range
    ridge_sigmas: tuple = (3, 5, 8)   # Sato ridge scales for arcs
    structure_pct: float = 40         # keep grid patches whose structure energy is above this percentile
    grid_stride: int = 12
    nms_radius: float = 10
    ct_stride: int = 3                # CT candidate locations grid
    radius: float = 90                # search window around the identity location (px)
    excl: float = 40                  # "second best" must be at least this far from the best
    ratio: float = 0.95               # confident if d_best < ratio * d_second
    ransac_thr: float = 8.0
    ransac_iters: int = 5000
    scale_range: tuple = (0.7, 1.4)
    guided_radius: float = 25
    guided_ratio: float = 0.97
    affine_thr: float = 6.0
    tps_smoothing: float = 50.0       # larger = stiffer TPS
    pad_value: float = 0.0            # prepared Xenium refs pad with exactly 0


# ----------------------------------------------------------------------------- preprocessing
def norm01(x, lo=1, hi=99.5):
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / (b - a + 1e-8), 0, 1)


def prep_ct(ct, sigma=1.0):
    return filters.gaussian(norm01(ct), sigma)


def prep_xenium(ref, sigma=2.0, pad_value=0.0):
    valid = ref != pad_value
    r = np.where(valid, ref, ref[valid].min())
    return filters.gaussian(norm01(np.log1p(r - r.min()), 0, 99.8), sigma)


def tissue_mask(img01, sigma=6, frac=0.6):
    s = filters.gaussian(img01, sigma)
    m = morphology.remove_small_objects(s > frac * filters.threshold_otsu(s), max_size=2000)
    return ndi.binary_fill_holes(morphology.closing(m, morphology.disk(7)))


# ----------------------------------------------------------------------------- descriptors
def mind_dense(img, dilations=(8, 16), sigma=None):
    """MIND-SSC style self-similarity maps (K, H, W), K = 8 * len(dilations)."""
    sigma = dilations[0] / 2 if sigma is None else sigma
    offs = [(dy * d, dx * d) for d in dilations for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    D = np.stack([filters.gaussian((img - ndi.shift(img, o, order=0, mode="nearest")) ** 2, sigma) for o in offs])
    M = np.exp(-D / (D.mean(0, keepdims=True) + 1e-6))
    return (M / M.max(0, keepdims=True)).astype(np.float32)


def patch_descriptor(F, pts, cell=24, n=7):
    """Sample feature maps F (K,H,W) on an n x n grid around each point; zero-mean, unit-norm vector."""
    o = (np.arange(n) - (n - 1) / 2) * cell
    gy, gx = np.meshgrid(o, o, indexing="ij")
    q = (pts[:, None, :] + np.stack([gy.ravel(), gx.ravel()], -1)[None]).reshape(-1, 2).T
    d = np.stack([ndi.map_coordinates(f, q, order=1, mode="nearest").reshape(len(pts), -1) for f in F], -1)
    d = d.reshape(len(pts), -1)
    d -= d.mean(1, keepdims=True)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
    return d.astype(np.float32)


# ----------------------------------------------------------------------------- keypoints
def grid_points(mask, stride):
    r, c = np.mgrid[stride // 2:mask.shape[0]:stride, stride // 2:mask.shape[1]:stride]
    keep = mask[r, c]
    return np.stack([r[keep], c[keep]], -1).astype(np.float64)


def _nms(pts, score, radius):
    keep, taken = [], np.zeros(len(pts), bool)
    for i in np.argsort(-score):
        if taken[i]:
            continue
        keep.append(i)
        taken |= np.linalg.norm(pts - pts[i], axis=1) <= radius
    return np.array(keep, int)


KIND_NAMES = ("blob", "arc", "structured patch")


def salient_keypoints(ref, p: MatchParams):
    """Blobs + arc centreline peaks + high-structure grid patches inside the tissue. Returns pts, kind."""
    x2 = prep_xenium(ref, 2, p.pad_value)
    inner = morphology.erosion(tissue_mask(x2), morphology.disk(5))
    inside = lambda P: P[inner[P[:, 0].astype(int), P[:, 1].astype(int)]]
    blobs = inside(feature.blob_dog(prep_xenium(ref, 1, p.pad_value), min_sigma=p.blob_sigmas[0],
                                    max_sigma=p.blob_sigmas[1], threshold=0.05)[:, :2])
    ridge = filters.sato(x2, sigmas=p.ridge_sigmas, black_ridges=False) * inner
    arcs = feature.peak_local_max(ridge, min_distance=12, threshold_rel=0.15, num_peaks=600).astype(float)
    energy = filters.gaussian(filters.sobel(prep_xenium(ref, p.xen_sigma, p.pad_value)) ** 2, 12)
    grid = grid_points(inner, p.grid_stride)
    ge = energy[grid[:, 0].astype(int), grid[:, 1].astype(int)]
    grid = grid[ge > np.percentile(ge, p.structure_pct)]
    pts = np.vstack([blobs, arcs, grid])
    kind = np.r_[np.zeros(len(blobs)), np.ones(len(arcs)), np.full(len(grid), 2)].astype(int)
    score = energy[pts[:, 0].astype(int), pts[:, 1].astype(int)] + (kind < 2) * 1e3   # prefer blobs/arcs
    keep = _nms(pts, score, p.nms_radius)
    return pts[keep], kind[keep]


# ----------------------------------------------------------------------------- matching
def match_confident(dX, px, dC, pc, radius, excl, prior=None):
    """For each Xenium descriptor, best CT location within `radius` of prior(px) and its Lowe ratio
    against the best CT location at least `excl` px away. Returns (matched CT pts, similarity, ratio)."""
    S = (torch.from_numpy(dX) @ torch.from_numpy(dC).T).numpy()
    q = px if prior is None else prior(px)
    S = np.where(((q[:, None] - pc[None]) ** 2).sum(-1) <= radius ** 2, S, -np.inf)
    j = S.argmax(1)
    best = S[np.arange(len(px)), j]
    second = np.where(((pc[None] - pc[j][:, None]) ** 2).sum(-1) > excl ** 2, S, -np.inf).max(1)
    dist = lambda s: np.sqrt(np.maximum(2 - 2 * s, 0))           # cosine similarity -> L2 on unit vectors
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(np.isfinite(second), dist(best) / np.maximum(dist(second), 1e-6), 0.0)
    ratio[~np.isfinite(best)] = np.inf
    return pc[j], best, ratio


# ----------------------------------------------------------------------------- robust geometry
def apply_affine(A, P):
    return P @ A[:, :2].T + A[:, 2]


def umeyama(X, Y):
    """Least-squares similarity Y ~ s R X + t (no reflection), 2x3 in (row, col)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / Xc.var(0).sum()
    return np.hstack([s * R, (my - s * R @ mx)[:, None]])


def ransac_similarity(X, Y, thr=8.0, iters=5000, scale_range=(0.7, 1.4), seed=0):
    """2-point RANSAC, MSAC (truncated quadratic) score, then least-squares refits on the inliers.
    OpenCV's MAGSAC++ is not available for similarity models; 2-point samples need far fewer
    iterations than 3-point affine samples at the low inlier ratios typical across modalities."""
    n = len(X)
    if n < 3:
        return None, np.zeros(n, bool)
    rng = np.random.default_rng(seed)
    best, bestA = np.inf, None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        if np.linalg.norm(X[i] - X[j]) < 20:
            continue
        A = umeyama(X[[i, j]], Y[[i, j]])
        if not scale_range[0] <= np.sqrt(abs(np.linalg.det(A[:, :2]))) <= scale_range[1]:
            continue
        cost = np.minimum(((apply_affine(A, X) - Y) ** 2).sum(1), thr ** 2).sum()
        if cost < best:
            best, bestA = cost, A
    if bestA is None:
        return None, np.zeros(n, bool)
    A = bestA
    for _ in range(5):
        inl = ((apply_affine(A, X) - Y) ** 2).sum(1) < thr ** 2
        if inl.sum() < 3:
            break
        A = umeyama(X[inl], Y[inl])
    return A, ((apply_affine(A, X) - Y) ** 2).sum(1) < thr ** 2


def magsac_affine(X, Y, thr=6.0):
    """Full affine with OpenCV MAGSAC++ (OpenCV works in (x, y); we convert to (row, col))."""
    if len(X) < 3:
        return None, np.zeros(len(X), bool)
    M, inl = cv2.estimateAffine2D(X[:, ::-1].astype(np.float32), Y[:, ::-1].astype(np.float32),
                                  method=cv2.USAC_MAGSAC, ransacReprojThreshold=thr,
                                  maxIters=20000, confidence=0.9999)
    if M is None:
        return None, np.zeros(len(X), bool)
    S = np.array([[0, 1], [1, 0]])
    A = np.empty((2, 3))
    A[:, :2] = S @ M[:, :2] @ S
    A[:, 2] = S @ M[:, 2]
    return A, inl.ravel().astype(bool)


def tps_map(A, X, Y, smoothing):
    """Affine + smoothed thin-plate-spline residual through the matched points."""
    rbf = RBFInterpolator(X, Y - apply_affine(A, X), kernel="thin_plate_spline", smoothing=smoothing, degree=1)
    return lambda P: apply_affine(A, P) + rbf(P)


def describe_affine(A, shape):
    """Scale, rotation (deg) and displacement of the image centre - easier to read than the 2x3 matrix,
    whose translation column refers to pixel (0, 0) and so mixes in scale * centre."""
    c = np.array([(shape[0] - 1) / 2, (shape[1] - 1) / 2])
    sv = np.linalg.svd(A[:, :2], compute_uv=False)
    return dict(scale=float(np.sqrt(sv[0] * sv[1])), aniso=float(sv[0] / sv[1]),
                rot_deg=float(np.degrees(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))),
                centre_shift=apply_affine(A, c[None])[0] - c)


# ----------------------------------------------------------------------------- per-candidate driver
@dataclass
class XeniumFeatures:
    pts: np.ndarray
    kind: np.ndarray
    desc: np.ndarray
    img: np.ndarray            # display image


def xenium_features(ref, p: MatchParams) -> XeniumFeatures:
    pts, kind = salient_keypoints(ref, p)
    F = mind_dense(prep_xenium(ref, p.xen_sigma, p.pad_value), p.mind_dilations)
    return XeniumFeatures(pts, kind, patch_descriptor(F, pts, p.cell, p.n), prep_xenium(ref, 2, p.pad_value))


@dataclass
class CandidateResult:
    ct: np.ndarray
    n_confident: int = 0
    A_sim: np.ndarray | None = None
    sim_inliers: np.ndarray | None = None       # indices into Xenium keypoints
    A_aff: np.ndarray | None = None
    X: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))   # affine-inlier Xenium points
    Y: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))   # their CT matches
    Y_conf: np.ndarray | None = None            # first-pass CT matches for all Xenium keypoints
    conf: np.ndarray | None = None              # first-pass confident mask

    @property
    def score(self):
        return len(self.X)


def align_candidate(ct, xf: XeniumFeatures, p: MatchParams) -> CandidateResult:
    ct01 = prep_ct(ct)
    pc = grid_points(morphology.dilation(tissue_mask(ct01, 4, 1.0), morphology.disk(10)), p.ct_stride)
    dC = patch_descriptor(mind_dense(prep_ct(ct, p.ct_sigma), p.mind_dilations), pc, p.cell, p.n)
    res = CandidateResult(ct=ct)

    Y, _, ratio = match_confident(xf.desc, xf.pts, dC, pc, p.radius, p.excl)
    conf = ratio < p.ratio
    res.Y_conf, res.conf, res.n_confident = Y, conf, int(conf.sum())
    A, inl = ransac_similarity(xf.pts[conf], Y[conf], p.ransac_thr, p.ransac_iters, p.scale_range)
    if A is None:
        return res
    res.A_sim, res.sim_inliers = A, np.flatnonzero(conf)[inl]

    # guided re-matching: every keypoint gets a second chance in a small window around the prediction
    Y2, _, ratio2 = match_confident(xf.desc, xf.pts, dC, pc, p.guided_radius, p.excl,
                                    prior=lambda P: apply_affine(A, P))
    good = (np.linalg.norm(apply_affine(A, xf.pts) - Y2, axis=1) < p.ransac_thr) & (ratio2 < p.guided_ratio)
    A2, inl2 = magsac_affine(xf.pts[good], Y2[good], p.affine_thr)
    if A2 is None:
        A2, inl2 = A, np.ones(good.sum(), bool)
    res.A_aff, res.X, res.Y = A2, xf.pts[good][inl2], Y2[good][inl2]
    return res


# ----------------------------------------------------------------------------- 3D lifting
def lift_to_3d(pose, f, shape):
    """coords3d(h, w) = p + (u - (H-1)/2) e1 + (v - (W-1)/2) e2 with (u, v) = f(h, w)."""
    H, W = shape
    grid = np.indices((H, W)).reshape(2, -1).T.astype(np.float64)
    R = pose.rotation.as_matrix()
    uv = f(grid) - np.array([(H - 1) / 2, (W - 1) / 2])
    return (pose.center + uv[:, :1] * R[:, 0] + uv[:, 1:] * R[:, 1]).reshape(H, W, 3)


def sample_volume(vol, coords):
    return ndi.map_coordinates(vol, np.moveaxis(coords, -1, 0), order=1, mode="nearest").astype(np.float32)
