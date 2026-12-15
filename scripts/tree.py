"""Mask -> rooted tree of tube branches with parent links, and tube/sphere rasterization.

A branch is a polyline of (z, y, x, r) points in mm; branch i has parent[i] (-1 for a root branch). A branch starts at the point where its
parent ends. Spheres are (z, y, x, r) rows used for voxels the tubes do not cover.
Arrays are (z, y, x); `spacing` is (sz, sy, sx) in mm.
"""
import numpy as np, scipy.ndimage as ndi
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

OFF = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])


def _graph(P, spacing, shape):
    ids = -np.ones(shape, np.int64); ids[tuple(P.T)] = np.arange(len(P)); pad = np.pad(ids, 1, constant_values=-1)
    rows, cols, w = [], [], []
    for o in OFF:
        j = pad[tuple((P + 1 + o).T)]; ok = j >= 0
        rows.append(np.nonzero(ok)[0]); cols.append(j[ok]); w.append(np.full(ok.sum(), np.linalg.norm(o * spacing)))
    r, c, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    return r, c, w


def build_tree(mask, spacing, root_xyz=None, spur_mm=3.0, step=3, gap_mm=0.0, prune_passes=2, min_len_mm=0.0, radius_map=None):
    """Skeletonize `mask`; connect pieces closer than gap_mm; root each connected piece (the one nearest root_xyz, in mm, gets that root);
    return (branches, info). Short leaf branches (< spur_mm) are removed; whole pieces shorter than min_len_mm are dropped."""
    spacing = np.asarray(spacing, float); sk = skeletonize(mask).astype(bool); P = np.argwhere(sk)
    if len(P) == 0: return [], dict(nodes=0)
    rad = ndi.distance_transform_edt(mask, sampling=spacing); rr = (rad if radius_map is None else radius_map)[tuple(P.T)]
    r, c, w = _graph(P, spacing, mask.shape); n = len(P)
    if gap_mm > 0:                                           # link separate pieces through their closest pair of skeleton points
        for _ in range(8):
            G = sp.csr_matrix((w, (r, c)), shape=(n, n)); nc, lab = connected_components(G, directed=False)
            if nc == 1: break
            sizes = np.bincount(lab); main = sizes.argmax(); tm = cKDTree(P[lab == main] * spacing); im = np.nonzero(lab == main)[0]; added = 0
            for k in range(nc):
                if k == main: continue
                ik = np.nonzero(lab == k)[0]; d, j = tm.query(P[ik] * spacing); b = d.argmin()
                if d[b] <= gap_mm:
                    a1, a2 = ik[b], im[j[b]]; r = np.r_[r, a1, a2]; c = np.r_[c, a2, a1]; w = np.r_[w, d[b], d[b]]; added += 1
            if not added: break
    G = sp.csr_matrix((w, (r, c)), shape=(n, n)); nc, lab = connected_components(G, directed=False)
    roots = []
    for k in range(nc):
        ik = np.nonzero(lab == k)[0]
        if len(ik) * spacing.min() < min_len_mm: continue
        if root_xyz is not None:
            d = np.linalg.norm(P[ik] * spacing - np.asarray(root_xyz), axis=1); roots.append(ik[d.argmin()])
        else: roots.append(ik[rr[ik].argmax()])
    if not roots: return [], dict(nodes=n)
    dist, pred, src = dijkstra(G, directed=False, indices=roots, return_predecessors=True, min_only=True)
    keep = np.isfinite(dist); pred = np.where(keep, pred, -9999)
    rootset = set(roots)
    for it in range(prune_passes + 2):
        children = [[] for _ in range(n)]
        for v in np.nonzero(keep)[0]:
            if v not in rootset: children[pred[v]].append(v)
        ends = [v for v in np.nonzero(keep)[0] if len(children[v]) != 1]
        endset = set(ends); removed = 0; branches = []
        for e in ends:
            if e in rootset: continue
            path = [e]; u = pred[e]
            while u not in endset and u not in rootset: path.append(u); u = pred[u]
            path.append(u); path = path[::-1]
            L = np.linalg.norm(np.diff(P[path] * spacing, axis=0), axis=1).sum()
            branches.append((u, e, path, L))
            if it <= prune_passes and len(children[e]) == 0 and L < spur_mm and u not in rootset:
                keep[path[1:]] = False; removed += 1
        if not removed: break
    # Build the final branch list with parents.
    by_end = {e: i for i, (u, e, p, L) in enumerate(branches)}; out = []
    for u, e, path, L in branches:
        k = np.array(path); pts = np.c_[P[k] * spacing, rr[k]]
        if len(pts) >= 5: pts[:, 3] = ndi.median_filter(pts[:, 3], 5, mode="nearest")
        ix = sorted(set(list(range(0, len(pts), step)) + [len(pts) - 1])); out.append(pts[ix])
    parent = [by_end.get(u, -1) for u, e, p, L in branches]
    sizes_ = np.bincount(lab[np.array(roots)] if False else lab); info = dict(nodes=int(n), main_piece_nodes=int(sizes_.max()), kept_nodes=int(keep.sum()), pieces=int(nc), roots=len(roots), skeleton_voxels=int(len(P)))
    return [dict(pts=b, parent=p) for b, p in zip(out, parent)], info


_BALLS = {}


def _ball(r, spacing):
    key = (round(float(r), 2), tuple(spacing))
    if key not in _BALLS:
        h = [int(np.ceil(r / s)) for s in spacing]
        z, y, x = np.mgrid[-h[0]:h[0] + 1, -h[1]:h[1] + 1, -h[2]:h[2] + 1]
        _BALLS[key] = ((z * spacing[0]) ** 2 + (y * spacing[1]) ** 2 + (x * spacing[2]) ** 2 <= r * r, h)
    return _BALLS[key]


def paint(vol, p, spacing):
    """Paint one ball (z, y, x, r in mm) into bool volume `vol` in place."""
    c = np.round(p[:3] / spacing).astype(int); m, h = _ball(max(p[3], 0.5 * min(spacing)), tuple(spacing)); h = np.array(h)
    lo = np.maximum(c - h, 0); hi = np.minimum(c + h + 1, vol.shape)
    if np.any(hi <= lo): return
    sub = m[tuple(slice(l - (ci - hh), hi_ - (ci - hh)) for l, hi_, ci, hh in zip(lo, hi, c, h))]
    vol[tuple(slice(l, hi_) for l, hi_ in zip(lo, hi))] |= sub


def raster(branches, spheres, shape, spacing):
    spacing = np.asarray(spacing, float); vol = np.zeros(shape, bool)
    for b in branches:
        T = b["pts"]
        if len(T) == 1: paint(vol, T[0], spacing); continue
        for a, bb in zip(T[:-1], T[1:]):
            n = max(2, int(np.linalg.norm(bb[:3] - a[:3]) / (0.5 * spacing.min()))) + 1
            for t in np.linspace(0, 1, n): paint(vol, a + t * (bb - a), spacing)
    for s in spheres: paint(vol, s, spacing)
    return vol


def fill_spheres(mask, covered, spacing, stop_frac=0.01, max_spheres=2000):
    """Greedy medial spheres: largest inscribed sphere centered on an uncovered voxel, until stop_frac of the mask remains uncovered."""
    spacing = np.asarray(spacing, float); rad = ndi.distance_transform_edt(mask, sampling=spacing); cov = covered.copy(); S = []
    total = int(mask.sum()); order = np.argsort(-rad[mask & ~cov]); cand = np.argwhere(mask & ~cov)[order]
    for c in cand:
        if len(S) >= max_spheres or (mask & ~cov).sum() <= stop_frac * total: break
        if cov[tuple(c)]: continue
        p = np.r_[c * spacing, max(rad[tuple(c)], 0.5 * spacing.min())]; S.append(p); paint(cov, p, spacing)
    return np.array(S).reshape(-1, 4), cov


def dice(a, b): return 2.0 * (a & b).sum() / max(a.sum() + b.sum(), 1)
