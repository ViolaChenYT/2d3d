"""Detect junctions and bends on edge skeletons and match their geometric context."""
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist
from skimage.morphology import skeletonize

from region_match import _nms
from compare_patches import save, show


@dataclass
class Landmarks:
    points: np.ndarray
    kind: np.ndarray
    descriptors: np.ndarray


def adjacency(edges):
    """Suppress diagonal shortcuts around right-angle skeleton corners."""
    pixels = set(map(tuple, np.argwhere(skeletonize(edges)).tolist()))
    graph = {}
    for r, c in sorted(pixels):
        neighbors = []
        for dr, dc in ((-1,0),(1,0),(0,1),(0,-1),(-1,1),(-1,-1),(1,1),(1,-1)):
            q = r+dr, c+dc
            if q not in pixels:
                continue
            if dr and dc and ((r+dr,c) in pixels or (r,c+dc) in pixels):
                continue
            neighbors.append(q)
        graph[r,c] = neighbors
    return graph


def arm(graph, prev, node, steps):
    for _ in range(steps-1):
        neighbors = graph[node]
        if len(neighbors) != 2:
            return None
        prev, node = node, neighbors[0] if neighbors[1] == prev else neighbors[1]
    return node


def polar_bins(y, x):
    """Ring and interpolated angular indices shared by point and dense contexts."""
    ring = np.searchsorted([8, 16, 32, 64, 128], np.hypot(y, x))
    angle = (np.arctan2(y, x)*6/np.pi) % 12
    angular = np.floor(angle).astype(int)
    return ring, angular, angle-angular


def shape_context(points, edges):
    """Polar histograms of contour pixels, in the common orientation of the initial pose."""
    pixels = np.argwhere(edges)
    desc = []
    for point in points:
        y, x = (pixels-point).T
        ring, angular, frac = polar_bins(y, x)
        hist = np.zeros((6, 12))
        np.add.at(hist, (ring, angular % 12), 1-frac)
        np.add.at(hist, (ring, (angular+1) % 12), frac)
        hist = hist[:5]
        hist /= np.maximum(hist.sum(1, keepdims=True), 1)
        desc.append(np.sqrt(hist).ravel())
    return np.asarray(desc).reshape(-1, 60)


def detect(edges, arm_length=12, min_turn=35, spacing=20):
    """Follow connected edge paths to find three-way branches and sharp turns."""
    if arm_length < 2 or spacing < 0 or not 0 < min_turn < 180:
        raise ValueError("Use arm length >= 2, nonnegative spacing and a turn in (0,180).")
    graph = adjacency(edges)
    points, kinds, scores = [], [], []
    for p, neighbors in graph.items():
        if len(neighbors) < 2:
            continue
        if len(neighbors) >= 3:
            # Require three persistent arms to avoid labeling single-pixel spurs.
            reach = sum(arm(graph, p, q, max(2, arm_length//3)) is not None for q in neighbors)
            if reach < 3:
                continue
            kind, score = "junction", 180+reach
        else:
            ends = [arm(graph, p, q, arm_length) for q in neighbors]
            if None in ends:
                continue
            a, b = np.subtract(ends, p)
            cosine = -(a @ b)/max(1, np.linalg.norm(a)*np.linalg.norm(b))
            score = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            if score < min_turn:
                continue
            kind = "bend"
        points.append(p)
        kinds.append(kind)
        scores.append(score)
    points = np.array(points, int).reshape(-1, 2)
    keep = _nms(points, np.asarray(scores), spacing)
    return Landmarks(points[keep], np.asarray(kinds, dtype=str)[keep],
                     shape_context(points[keep], edges))


def match(a, b, radius=90, ratio=.9):
    """Require same type, reciprocal nearest descriptors and a distinct runner-up."""
    if not 0 < ratio <= 1 or radius <= 0:
        raise ValueError("Use a positive search radius and a ratio in (0,1].")
    cost = cdist(a.descriptors, b.descriptors)
    allowed = (a.kind[:, None] == b.kind) & (cdist(a.points, b.points) <= radius)
    cost[~allowed] = np.inf
    rows = []
    for i, row in enumerate(cost):
        candidates = np.flatnonzero(np.isfinite(row))
        if not len(candidates):
            continue
        order = candidates[np.argsort(row[candidates])]
        j = order[0]
        second = row[order[1]] if len(order)>1 else np.nan
        relative = row[j]/second if second > 0 else np.nan
        if cost[:, j].argmin() != i:
            status = "not reciprocal"
        elif not np.isfinite(relative) or relative >= ratio:
            status = "ambiguous"
        else:
            status = "tentative"
        rows.append(dict(kind=a.kind[i], row=a.points[i,0], col=a.points[i,1],
                         ct_row=b.points[j,0], ct_col=b.points[j,1],
                         distance=row[j], ratio=relative, status=status))
    return sorted(rows, key=lambda r:r["distance"])


def plot(x, ct, a, b, path, rows=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 9), layout="constrained")
    for ax, d, f, name in zip(axes, (x,ct), (a,b), ("Xenium", "microCT")):
        show(ax, d["edges"], name)
        if rows is None:
            for kind, color, marker in (("junction", "cyan", "s"), ("bend", "orange", "o")):
                pts = f.points[f.kind == kind]
                ax.scatter(pts[:,1], pts[:,0], s=55, facecolors="none", edgecolors=color,
                           marker=marker, label=f"{kind} ({len(pts)})")
            ax.legend(loc="upper left", fontsize=9)
    if rows is not None:
        kept = [r for r in rows if r["status"] == "tentative"]
        fig.suptitle(f"{len(kept)} tentative pairs · same number on both sides")
        for i, r in enumerate(kept, 1):
            for ax, prefix in zip(axes, ("", "ct_")):
                p = r[prefix+"col"], r[prefix+"row"]
                color = "cyan" if r["kind"] == "junction" else "orange"
                ax.scatter(*p, s=55, facecolors="none", edgecolors=color)
                ax.annotate(str(i), p, xytext=(4,4), textcoords="offset points",
                            color=color, fontsize=10, backgroundcolor="black")
    save(fig, path)
