"""Compare local Xenium to microCT matches before registration."""
import argparse
import csv
import inspect
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, morphology

from estimate_initial_pose import Pose, sample_volume_at_pose
from region_match import mind_dense
from semantic_align import Params as EdgeParams, ct_edges, xenium_edges


def prepare_edges(d):
    interior = morphology.erosion(d["mask"], morphology.disk(8))
    d["interior"] = interior
    d["internal"] = d["edges"] & interior
    if "baseline" in d:
        d["baseline_internal"] = d["baseline"] & interior
    d["distance"] = np.minimum(ndi.distance_transform_edt(~d["internal"]), 20).astype("f")
    return d


def add_mind(d, sigma):
    d["smooth"] = filters.gaussian(d["img"], sigma).astype("f")
    d["mind"] = mind_dense(d["smooth"])


def prepare(d, sigma):
    prepare_edges(d)
    add_mind(d, sigma)
    return d


def crop(a, p, size):
    r, c = np.asarray(p) - size // 2
    return a[..., r:r+size, c:c+size]


def saliency(x, sizes, count):
    """Measure direction variation on two scales and reward distributed edge support."""
    e = x["internal"].astype("f")
    rr, rc, cc = feature.structure_tensor(e, sigma=2)
    angle = np.arctan2(2 * rc, rr - cc)  # doubled axial angle
    u, v = e * np.cos(angle), e * np.sin(angle)
    junction = e * (ndi.convolve(e, np.ones((3, 3))) >= 4)

    def diversity(n):
        avg = lambda a: ndi.uniform_filter(a, n)
        return np.clip(1 - np.hypot(avg(u), avg(v)) / np.maximum(avg(e), 1e-6), 0, 1)

    bend = e * diversity(13)
    spread = ndi.maximum_filter(e, 13)
    maps, queries = {}, []
    for size in sizes:
        avg = lambda a: ndi.uniform_filter(a, size)
        density = avg(e)
        valid = (avg(x["mask"].astype("f")) >= .65) & (density > .005) & x["mask"]
        h = size // 2
        valid[:h] = valid[:, :h] = False
        valid[len(e)-h+1:] = valid[:, e.shape[1]-h+1:] = False
        if not valid.any():
            raise ValueError(f"No valid tissue patches at size {size}")
        features = [density, diversity(size), avg(bend)/np.maximum(density, 1e-6),
                    avg(junction), avg(spread)]
        score = sum(np.clip(a / max(np.percentile(a[valid], 95), 1e-6), 0, 1)
                    for a in features) / len(features)
        maps[size] = np.where(valid, score, np.nan)
        grid = np.nan_to_num(maps[size][::8, ::8])
        selected = []
        for i in np.argsort(-grid.ravel()):
            p = np.array(np.unravel_index(i, grid.shape)) * 8
            if grid.flat[i] <= 0 or len(selected) >= count:
                break
            if all(np.linalg.norm(p-q) >= .75*size for q in selected):
                selected.append(p)
                queries.append((size, *p))
    return maps, queries


def correlate(a, kernel):
    return cv2.matchTemplate(a.astype("f", copy=False), kernel.astype("f", copy=False),
                             cv2.TM_CCORR)


def normalize(a):
    lo, hi = np.nanpercentile(a, [2, 98])
    # Keep the tails ordered so clipping does not create ties at the optimum.
    return (a - lo) / max(hi - lo, 1e-6)


def compare(x, ct, query, radius=90, alpha=.5, *, edges_only=False):
    """Return distance maps and the absolute row/column of the first CT center."""
    size, *p = query
    if size < 8 or size % 2 or np.any(np.array(p) < size//2) or np.any(
            np.array(p) + size//2 > x["mask"].shape):
        raise ValueError("Choose an even patch fully inside the image")
    start = np.maximum(0, np.array(p) - size//2 - radius)
    end = np.minimum(ct["mask"].shape, np.array(p) + size//2 + radius)
    r, c = start
    region = np.s_[r:end[0], c:end[1]]
    xe = crop(x["internal"], p, size).astype("f")
    ce = ct["internal"][region].astype("f")
    xd = crop(x["distance"], p, size)
    ones = np.ones_like(xe)
    n = correlate(ce, ones)
    valid = (n >= 1) & (correlate(ct["mask"][region], ones) >= .5*size**2)
    valid &= ct["mask"][r+size//2:r+size//2+n.shape[0], c+size//2:c+size//2+n.shape[1]]
    if not valid.any() or not xe.any():
        return {}, start + size//2

    # Distances use full-image context at the patch boundary.
    shape = .5 * (correlate(ct["distance"][region], xe) / xe.sum()
                  + correlate(ce, xd) / np.maximum(n, 1))
    if edges_only:
        shape[~valid] = np.nan
        return {"Shape": shape}, start + size//2
    xf = crop(x["mind"], p, size)
    cf = ct["mind"][:, region[0], region[1]]
    energy = (cf**2).sum(0)

    def ssd(w):
        # Expand weighted squared differences into sliding correlations.
        cross = sum(correlate(b, a*w) for a, b in zip(xf, cf))
        return np.maximum(0, correlate(energy, w) + (xf**2*w).sum() - 2*cross) / w.sum()

    mind = ssd(ones)
    weighted = ssd(.05 + np.exp(-.5*(xd/5)**2))
    for a in (shape, mind, weighted):
        a[~valid] = np.nan
    combined = alpha*normalize(shape) + (1-alpha)*normalize(mind)
    return dict(Shape=shape, MIND=mind, Combined=combined, Weighted=weighted), start + size//2


def top_three(a, separation):
    b = np.nan_to_num(a, nan=np.inf)
    y, x = np.indices(a.shape)
    for _ in range(3):
        r, c = np.unravel_index(b.argmin(), b.shape)
        if not np.isfinite(b[r, c]):
            break
        yield r, c
        b[(y-r)**2 + (x-c)**2 < separation**2] = np.inf


def check_shift():
    rng = np.random.default_rng(34)
    image = filters.gaussian(rng.random((220, 220)), 3)
    edges = feature.canny(image, sigma=1, use_quantiles=True)
    def make(shift):
        return prepare(dict(img=np.roll(image, shift, (0, 1)),
                            edges=np.roll(edges, shift, (0, 1)),
                            mask=np.ones_like(edges)), 2)
    maps, offset = compare(make((0, 0)), make((11, -7)), (64, 110, 110), 24)
    assert len(maps) == 4
    for name, a in maps.items():
        np.testing.assert_array_equal(offset + next(top_three(a, 16)), [121, 103], err_msg=name)


def show(ax, a, title="", edges=None):
    ax.imshow(a, cmap="gray")
    if edges is not None:
        ax.imshow(np.dstack((edges, .75*edges, .15*edges, .9*edges)))
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()


def save(fig, path):
    fig.savefig(path, dpi=115, bbox_inches="tight")
    plt.close(fig)


def ridge_comparison(x, path):
    """Compare centerlines from a common Sato response without computing MIND."""
    fig, axes = plt.subplots(1, 5, figsize=(15, 6), layout="constrained")
    for ax, (key, title) in zip(axes, [
        ("ridge", "Sato response"), ("peaks", "Directional maxima"),
        ("linked", "After hysteresis"), ("baseline_internal", "Single threshold"),
        ("internal", "NMS + hysteresis"),
    ]):
        show(ax, x[key], title)
        if key in ("ridge", "peaks"):
            ax.images[0].set_clim(0, x["ridge"].max())
        else:
            ax.images[0].set_interpolation("nearest")
    save(fig, path)


def diagnostics(x, ct, path):
    fig, axes = plt.subplots(2, 5, figsize=(12, 9), layout="constrained")
    for ax, (key, title) in zip(axes[0], [
        ("img", "Xenium log density"), ("blurred", "Gaussian blur"),
        ("ridge_input", "Sato input"), ("ridge", "Sato response"),
    ]):
        show(ax, x[key], title)
        if key != "ridge":
            ax.images[0].set_clim(0, 1)
    show(axes[0, 4], x["img"], "Internal ridges", x["internal"])
    show(axes[1, 0], ct["img"], "microCT")
    show(axes[1, 1], ct["mask"], "Tissue mask")
    show(axes[1, 2], ct["edges"], "Canny + outline")
    show(axes[1, 3], ct["internal"], "Internal edges")
    show(axes[1, 4], ct["img"], "CT overlay", ct["internal"])
    save(fig, path)


def selection(x, maps, queries, path):
    fig, axes = plt.subplots(1, len(maps), figsize=(4*len(maps), 7), squeeze=False,
                             layout="constrained")
    for ax, (size, a) in zip(axes[0], maps.items()):
        show(ax, x["img"], f"{size} px")
        ax.imshow(a, cmap="magma", alpha=.65, vmin=0, vmax=1)
        for i, (s, r, c) in enumerate(queries, 1):
            if s == size:
                ax.add_patch(plt.Rectangle((c-s//2, r-s//2), s, s, fill=False, color="cyan"))
                ax.text(c, r, str(i), ha="center", color="white", backgroundcolor="black")
    save(fig, path)


def edge_review(x, ct, query, scores, origin, path):
    """Show the exact binary query, CT candidates and their local overlap."""
    size, r, c = query
    xe = crop(x["internal"], (r, c), size)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), layout="constrained")
    for ax in axes.flat:
        ax.set_axis_off()
    show(axes[0, 0], xe, "Xenium edges")
    show(axes[1, 0], crop(x["img"], (r, c), size), f"Query ({r}, {c})", xe)
    ax = axes[2, 0]
    ax.imshow(-scores, cmap="magma", interpolation="nearest")
    ax.set_title("Brighter = lower distance", fontsize=10)
    ax.plot(c-origin[1], r-origin[0], "+", color="white")
    rows = []
    for k, (y, z) in enumerate(top_three(scores, max(20, size//4)), 1):
        q = origin + [y, z]
        ce = crop(ct["internal"], q, size)
        cost = scores[y, z]
        show(axes[0, k], ce, f"CT {k}    ({q[0]}, {q[1]})")
        show(axes[1, k], crop(ct["img"], q, size), f"Chamfer {cost:.2f} px", ce)
        overlay = np.stack([xe, ce, ce], axis=-1).astype(float)
        show(axes[2, k], overlay, "Xenium red · CT cyan")
        ax.text(z, y, str(k), ha="center", va="center", color="cyan",
                bbox=dict(facecolor="black", alpha=.6, pad=1))
        rows.append(["Shape", k, *q, cost])
    save(fig, path)
    return rows


def review(x, ct, query, maps, origin, path):
    if set(maps) == {"Shape"}:
        return edge_review(x, ct, query, maps["Shape"], origin, path)
    if not maps:
        fig, ax = plt.subplots()
        show(ax, x["internal"], "No valid search locations")
        save(fig, path)
        return []
    size, r, c = query
    fig, axes = plt.subplots(4, 5, figsize=(12, 10), layout="constrained")
    for ax in axes.flat:
        ax.set_axis_off()
    show(axes[0, 0], crop(x["img"], (r, c), size), "Xenium")
    show(axes[1, 0], crop(x["smooth"], (r, c), size), "Query edges",
         crop(x["internal"], (r, c), size))
    axes[2, 0].text(0, .45, f"{size} px square\nCenter ({r}, {c})\n\nBright = lower cost\n+ = initial center\n1–3 = CT matches")
    rows = []
    for j, (name, a) in enumerate(maps.items(), 1):
        ax = axes[0, j]
        ax.set_title(name)
        ax.imshow(-a, cmap="magma", interpolation="nearest")
        ax.plot(c-origin[1], r-origin[0], "+", color="white")
        for k, (y, z) in enumerate(top_three(a, max(20, size//4)), 1):
            q = origin + [y, z]
            ax.text(z, y, str(k), color="cyan", ha="center", va="center",
                    bbox=dict(facecolor="black", alpha=.6, pad=1))
            show(axes[k, j], crop(ct["smooth"], q, size), f"{k}   ({q[0]}, {q[1]})",
                 crop(ct["internal"], q, size))
            rows.append([name, k, *q, a[y, z]])
    save(fig, path)
    return rows


def run(sample="xenium_0040243_3B", poses=(1, 2, 4), sizes=(64, 128, 256),
        count=4, radius=90, alpha=.5, output=None):
    base = Path(__file__).resolve().parent
    data = base / "data"
    out = Path(output) if output else base / "figure" / f"{sample}_patches"
    out.mkdir(parents=True, exist_ok=True)
    vol = np.load(data / f"{sample}_volume.npy", mmap_mode="r")
    ref = np.load(data / f"{sample}_ref.npy").astype("f")
    candidates = np.load(data / f"{sample}_ref_initial_pose.npz")["candidate_poses"]
    if not 0 <= alpha <= 1 or radius < 1 or count < 1 or any(
            s < 8 or s % 2 or s > min(ref.shape) for s in sizes):
        raise ValueError("Use even patch sizes within the image and valid search settings")
    if any(i < 1 or i > len(candidates) for i in poses):
        raise ValueError("Pose ranks start at 1 and must be in the shortlist")
    edge_params = EdgeParams()
    x = prepare(xenium_edges(ref, edge_params), 8)
    maps, queries = saliency(x, sizes, count)
    selection(x, maps, queries, out / "selection.png")
    print("Selected", len(queries), "patches", flush=True)
    run_batch(x, queries, vol, candidates, poses, edge_params, out, radius, alpha)
    return out


def run_batch(x, queries, vol, candidates, poses, edge_params, out, radius=90, alpha=.5, *, edges_only=False):
    """Match the current Xenium queries against fresh CT slices using the same detectors."""
    fields = "pose query size row col method rank ct_row ct_col cost".split()
    results = []
    with (out / "matches.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for rank in poses:
            pose = Pose.from_6dof(candidates[rank-1])
            ct = prepare_edges(ct_edges(sample_volume_at_pose(vol, pose, x["img"].shape), edge_params))
            if not edges_only:
                add_mind(ct, 4)
            diagnostics(x, ct, out / f"edges_{rank}.png")
            for i, query in enumerate(queries, 1):
                scores, origin = compare(x, ct, query, radius, alpha, edges_only=edges_only)
                rows = review(x, ct, query, scores, origin, out / f"pose_{rank}_query_{i}.png")
                for row in rows:
                    record = [rank, i, *query, *row]
                    writer.writerow(record)
                    results.append(dict(zip(fields, record)))
            print("Completed pose", rank, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key, param in inspect.signature(run).parameters.items():
        value = param.default
        if isinstance(value, tuple):
            parser.add_argument("--"+key, type=int, nargs="+", default=value)
        else:
            parser.add_argument("--"+key, type=type(value) if value is not None else str, default=value)
    check_shift()
    print(run(**vars(parser.parse_args())))
