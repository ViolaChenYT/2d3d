"""Historical ordered contour matching in the common pose grid."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

from annotate_landmarks import sample_curve
from edge_landmarks import adjacency, shape_context
from region_match import apply_affine, ransac_similarity


@dataclass(frozen=True)
class Settings:
    span: float = 40
    stride: float = 12
    radius: float = 155
    candidates: int = 12
    neighbors: int = 12
    tolerance: float = 24
    bandwidth: float = 70
    graph_weight: float = 1.5
    warp_weight: float = .6


def chains(mask):
    """Visit each undirected skeleton link once, including isolated cycles."""
    graph = adjacency(mask)
    used = set()
    for start in sorted(graph, key=lambda p: len(graph[p]) == 2):
        for node in graph[start]:
            if (start, node) in used:
                continue
            path = [start]
            while True:
                prev = path[-1]
                used.update(((prev,node),(node,prev)))
                path.append(node)
                adj = graph[node]
                if node == start or len(adj) != 2:
                    break
                node = adj[0] if adj[1] == prev else adj[1]
            yield np.array(path)


def arcs(mask, cfg):
    pieces = []
    for path in chains(mask):
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        if length < cfg.span:
            continue
        # Equal arc length sampling at approximately 2 px per step.
        half = round(cfg.span/4)
        n = round(length*half*2/cfg.span)
        line = sample_curve(path,n+1)
        closed = np.array_equal(path[0], path[-1])
        if closed:
            line = np.vstack((line[:-1],line[:2*half]))
        starts = list(range(0,len(line)-2*half,max(1,round(cfg.stride*n/length))))
        if not closed and starts[-1] != n-2*half:
            starts.append(n-2*half)
        for i in starts:
            pieces.append(sample_curve(line[i:i+2*half+1],21))
    if len(pieces)<3:
        raise ValueError('Too few connected arcs. Reduce span or inspect the mask.')
    return np.stack(pieces)


def signature(lines):
    """Unit tangent and signed changes of direction at two smoothing scales."""
    signals = []
    for sigma in (1, 2.5):
        v = np.gradient(gaussian_filter1d(lines,sigma,axis=1),axis=1)
        v /= np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-9)
        angle = np.unwrap(np.arctan2(v[:,:,0],v[:,:,1]),axis=1)
        if sigma==1:
            signals.append(v)
        signals.append(2*np.gradient(angle,axis=1)[...,None])
    return np.concatenate(signals,axis=2)


def warp(a,b):
    """Batched DTW with a three-sample band and a penalty for sliding."""
    n,m,_ = a.shape
    cost = np.full((m+1,m+1,n),np.inf)
    cost[0,0] = 0
    for i in range(1,m+1):
        for j in range(max(1,i-3),min(m,i+3)+1):
            delta = np.linalg.norm(a[:,i-1]-b[:,j-1],axis=1)
            cost[i,j] = delta+np.minimum(cost[i-1,j-1],
                            .12+np.minimum(cost[i-1,j],cost[i,j-1]))
    return cost[m,m]/m


def match(source,target,cfg=Settings(),prior=None):
    if min(cfg.span-3,cfg.stride,cfg.radius,cfg.candidates,cfg.neighbors,
           cfg.tolerance,cfg.bandwidth)<=0:
        raise ValueError('Use span >= 4 and positive search parameters.')
    left,right = [arcs(e,cfg) for e in (source,target)]
    x,y = left[:,10],right[:,10]
    context = [shape_context(p,e)[:,24:] for p,e in ((x,source),(y,target))]
    d = cdist(*context)
    base = x if prior is None else apply_affine(prior,x)
    d[cdist(base,y)>cfg.radius] = np.inf
    valid = np.isfinite(d).any(1)
    left,x,d,base = left[valid],x[valid],d[valid],base[valid]
    if len(x)<3:
        raise ValueError('Too few candidate pairs within search radius.')
    ids = d.argsort(axis=1)[:,:cfg.candidates]
    score = np.take_along_axis(d,ids,axis=1)
    i,j = np.where(np.isfinite(score))
    a,b,rev = map(signature,(left,right,right[:,::-1]))
    dtw = np.minimum(warp(a[i],b[ids[i,j]]),warp(a[i],rev[ids[i,j]]))
    score[i,j] += cfg.warp_weight*dtw
    displacement = y[ids]-base[:,None]
    # Each neighbor casts at most one vote per hypothesis.
    dist = cdist(x,x)
    np.fill_diagonal(dist,np.inf)
    near = dist.argsort(axis=1)[:,:cfg.neighbors]
    weight = np.exp(-(score-score.min(1,keepdims=True))/.25)
    support = np.zeros_like(score)
    for h in near.T:
        diff = displacement[:,:,None]-displacement[h,None,:]
        votes = np.exp(-.5*(diff**2).sum(-1)/cfg.tolerance**2)*weight[h,None,:]
        support += votes.max(2)/near.shape[1]
    ranked = score-cfg.graph_weight*support
    rows = np.arange(len(x))
    best = y[ids[rows,ranked.argmin(1)]]
    if prior is None:
        transform,inliers = ransac_similarity(x,best,thr=cfg.tolerance)
    else:
        transform = prior
        inliers = np.linalg.norm(best-base,axis=1)<=cfg.tolerance
    if transform is None or inliers.sum()<3:
        raise ValueError('No stable similarity consensus.')
    error = np.linalg.norm(apply_affine(transform,x)[:,None]-y[ids],axis=2)
    final = ranked+.6*error/cfg.tolerance
    # Greedy one-to-one assignment among geometrically plausible arcs.
    used_x,used_y,keep = set(),set(),[]
    for k in final.ravel().argsort():
        r,c = np.unravel_index(k,final.shape)
        t = ids[r,c]
        if error[r,c]>cfg.tolerance or not np.isfinite(final[r,c]):
            continue
        if r not in used_x and t not in used_y:
            keep.append((r,t))
            used_x.add(r)
            used_y.add(t)
    if len(keep)<3:
        raise ValueError('Insufficient distinct matches.')
    r,t = np.array(keep).T
    return dict(left=left[r],right=right[t],transform=transform,
                counts=np.array([len(valid),len(right),len(i),inliers.sum(),len(r)]))


def predict(result,points,cfg=Settings()):
    """Smooth residual displacements around the robust similarity."""
    x,y = result['left'][:,10],result['right'][:,10]
    A = result['transform']
    p = points.reshape(-1,2)
    w = np.exp(-.5*(cdist(p,x)/cfg.bandwidth)**2)
    residual = w@(y-apply_affine(A,x))/(1+w.sum(1,keepdims=True))
    return (apply_affine(A,p)+residual).reshape(points.shape)


def curve_error(pred,truth):
    """Symmetric mean closest-sample distance for each pair."""
    return np.array([.5*(cKDTree(p).query(q)[0].mean()+cKDTree(q).query(p)[0].mean())
                     for p,q in zip(pred,truth)])


if __name__ == '__main__':
    import argparse
    from dataclasses import fields
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('masks',type=Path,help='NPZ containing source and target masks')
    parser.add_argument('--output',type=Path,default=Path('data/contour_pairs.npz'))
    parser.add_argument('--guided',action='store_true',help='Use the 2 by 3 prior in the NPZ')
    for field in fields(Settings):
        parser.add_argument('--'+field.name.replace('_','-'),type=field.type,default=field.default)
    args = parser.parse_args()
    cfg = Settings(**{f.name:getattr(args,f.name) for f in fields(Settings)})
    with np.load(args.masks) as inputs:
        result = match(inputs['source'],inputs['target'],cfg,
                       inputs['prior'] if args.guided else None)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(args.output,**result)
    print(result['counts'])
