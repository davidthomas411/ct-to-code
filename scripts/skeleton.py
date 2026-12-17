"""Articulated skeleton primitives: ribs as tubes with elliptic cross-sections, vertebrae as sets of ellipsoids, and the joints between them.

Arrays (z, y, x); `spacing` (sz, sy, sx) mm; positions in mm.
Rib: centerline sections (z, y, x, a, b, phi): semi-axes a >= b (mm) of the cross-section perpendicular to the centerline; phi is the angle of the
major axis from n1 in the plane (n1, n2). Frame: t = tangent, n1 = z axis made perpendicular to t, n2 = t x n1.
Vertebra: K ellipsoids (center, semi-axes, rotation) from k-means clusters of the mask; semi-axis = sqrt(5) * sd along each principal direction (uniform ellipsoid).
"""
import numpy as np, scipy.ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree
from scipy.cluster.vq import kmeans2
from skimage.morphology import skeletonize
from tree import _graph


def _frames(path):
    d = np.gradient(path, axis=0); t = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    ref = np.tile([1.0, 0, 0], (len(t), 1)); bad = np.abs(t[:, 0]) > 0.95; ref[bad] = [0, 1.0, 0]
    n1 = ref - (ref * t).sum(1, keepdims=True) * t; n1 /= np.linalg.norm(n1, axis=1, keepdims=True); n2 = np.cross(t, n1)
    return t, n1, n2


def longest_path(mask, spacing):
    """Skeletonize and return the longest shortest-path (graph diameter) through the largest piece, as ordered mm points."""
    sp = np.asarray(spacing, float); sk = skeletonize(mask).astype(bool); P = np.argwhere(sk); r, c, w = _graph(P, sp, mask.shape); n = len(P)
    G = csr_matrix((w, (r, c)), shape=(n, n)); nc, lab = connected_components(G, directed=False); main = np.bincount(lab).argmax(); idx = np.nonzero(lab == main)[0]
    d0 = dijkstra(G, directed=False, indices=idx[0]); d0[lab != main] = -1; A = d0.argmax()
    dA, pred = dijkstra(G, directed=False, indices=A, return_predecessors=True); dA[lab != main] = -1; B = dA.argmax()
    path = [B]
    while path[-1] != A: path.append(pred[path[-1]])
    return P[np.array(path)] * sp


def smooth_resample(path, step=3.0, sigma=4.0):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; ds = np.arange(0, s[-1], 0.75); q = np.stack([np.interp(ds, s, path[:, k]) for k in range(3)], 1)
    q = ndi.gaussian_filter1d(q, sigma / 0.75, axis=0, mode="nearest"); s2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    ds2 = np.arange(0, s2[-1], step); ds2 = np.r_[ds2, s2[-1]] if s2[-1] - ds2[-1] > 0.5 * step else ds2
    return np.stack([np.interp(ds2, s2, q[:, k]) for k in range(3)], 1)


def rib_sections(mask, spacing, spine_pt, step=3.0):
    """Return sections (K, 6): z, y, x, a, b, phi, ordered from the end nearest spine_pt (the costovertebral end) to the sternal end."""
    sp = np.asarray(spacing, float); lab, nc = ndi.label(mask, np.ones((3, 3, 3))); sz = np.bincount(lab.ravel())[1:]; pieces = []
    for c in np.nonzero(sz >= 40)[0] + 1:                       # TotalSegmentator rib masks can be broken; join the pieces end to end, nearest to the spine first
        p = longest_path(lab == c, sp)
        if np.linalg.norm(p[0] - spine_pt) > np.linalg.norm(p[-1] - spine_pt): p = p[::-1]
        pieces.append(p)
    pieces.sort(key=lambda p: np.linalg.norm(p[0] - spine_pt)); path = smooth_resample(np.vstack(pieces), step, sigma=3.0)
    if len(path) < 2: raise ValueError("rib centerline has fewer than 2 sections (mask too small or fragmented)")      # a compact blob skeletonizes to one point
    if np.linalg.norm(path[0] - spine_pt) > np.linalg.norm(path[-1] - spine_pt): path = path[::-1]
    vox = np.argwhere(mask) * sp; tree = cKDTree(path); _, k = tree.query(vox); t, n1, n2 = _frames(path); out = np.zeros((len(path), 6)); out[:, :3] = path
    for i in range(len(path)):
        v = vox[k == i]
        if len(v) < 4: out[i, 3:] = [1.0, 1.0, 0.0]; continue
        d = v - path[i]; d = d - (d @ t[i])[:, None] * t[i]; uv = np.c_[d @ n1[i], d @ n2[i]]; cen = uv.mean(0); out[i, :3] += cen[0] * n1[i] + cen[1] * n2[i]
        C = np.cov((uv - cen).T) - np.eye(2) * (spacing[1] ** 2 / 12.0); lam, E = np.linalg.eigh(C); lam = np.maximum(lam, 0.15)
        out[i, 3], out[i, 4] = 2 * np.sqrt(lam[1]), 2 * np.sqrt(lam[0]); out[i, 5] = np.arctan2(E[1, 1], E[0, 1])
    out[:, :3] = ndi.gaussian_filter1d(out[:, :3], 1.0, axis=0, mode="nearest"); return out


def raster_rib(sec, shape, spacing, ds=0.5):
    """Voxels inside the elliptic tube: nearest dense centerline sample, then the ellipse test in that sample's section plane."""
    sp = np.asarray(spacing, float); P = sec[:, :3]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; g = np.arange(0, s[-1] + 1e-6, ds)
    dense = np.stack([np.interp(g, s, sec[:, k]) for k in range(3)], 1); a = np.interp(g, s, sec[:, 3]); b = np.interp(g, s, sec[:, 4])
    ph = np.interp(g, s, np.unwrap(sec[:, 5])); t, n1, n2 = _frames(dense)
    pad = int(np.ceil(sec[:, 3].max() / sp.min())) + 2; lo = np.maximum(np.floor(P.min(0) / sp).astype(int) - pad, 0); hi = np.minimum(np.ceil(P.max(0) / sp).astype(int) + pad + 1, shape)
    zz, yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]; V = np.stack([zz, yy, xx], -1).reshape(-1, 3) * sp
    _, k = cKDTree(dense).query(V); d = V - dense[k]; w = (d * t[k]).sum(1); u = (d * n1[k]).sum(1); v = (d * n2[k]).sum(1)
    c, sn = np.cos(ph[k]), np.sin(ph[k]); uu = c * u + sn * v; vv = -sn * u + c * v
    inside = (np.abs(w) <= 0.75 * ds + 0.5) & ((uu / a[k]) ** 2 + (vv / b[k]) ** 2 <= 1.0); inside &= ~(((k == 0) | (k == len(g) - 1)) & (np.abs(w) > 1.0))
    out = np.zeros(shape, bool); out[tuple(np.round(V[inside] / sp).astype(int).T)] = True; return out


def vertebra_ellipsoids(mask, spacing, K=8, seed=0):
    """k-means clusters of the voxel positions -> ellipsoids (center, semi-axes, rotation columns = axes)."""
    sp = np.asarray(spacing, float); X = np.argwhere(mask) * sp; rng = np.random.RandomState(seed); np.random.seed(seed)
    cen, lab = kmeans2(X, min(K, len(X) // 10), minit="++", seed=seed); out = []
    for i in range(len(cen)):
        v = X[lab == i]
        if len(v) < 6: continue
        m = v.mean(0); C = np.cov((v - m).T) + np.eye(3) * (spacing[1] ** 2 / 12.0); lam, E = np.linalg.eigh(C); out.append(dict(center=m, axes=np.sqrt(5 * np.maximum(lam, 0.2)), R=E))
    return out


def raster_ellipsoids(ell, shape, spacing):
    sp = np.asarray(spacing, float); out = np.zeros(shape, bool)
    for e in ell:
        r = e["axes"].max(); lo = np.maximum(np.floor((e["center"] - r) / sp).astype(int), 0); hi = np.minimum(np.ceil((e["center"] + r) / sp).astype(int) + 1, shape)
        zz, yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]; V = np.stack([zz, yy, xx], -1).reshape(-1, 3) * sp - e["center"]
        q = (V @ e["R"]) / e["axes"]; ins = (q ** 2).sum(1) <= 1.0; out[tuple(np.round((V[ins] + e["center"]) / sp).astype(int).T)] = True
    return out


def kabsch(A, B):
    """Rigid transform (R, t) minimizing |R A + t - B| for matching rows of A and B."""
    ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb); U, S, Vt = np.linalg.svd(H); d = np.sign(np.linalg.det(Vt.T @ U.T)); D = np.diag([1, 1, d]); R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def rot_axis(axis, ang):
    a = axis / np.linalg.norm(axis); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
