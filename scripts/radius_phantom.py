"""Phantom test of vessel radius estimators: cylinders of known radius, blurred like the CT, and a group of three touching cylinders.

Usage: python scripts/radius_phantom.py out.json
Volume: 0.625 mm voxels, background -850 HU, vessel 40 HU, partial-volume anti-aliasing, Gaussian blur (sigma 0.5 mm in plane directions, 1.0 mm along z, the scan axis),
noise sd 20 HU. Tubes run in random directions through the volume center.
Estimators (central 25 mm of each tube):
  scale    sqrt(2) x best scale of the tube filter (the previous method), median over skeleton voxels of the hysteresis mask (7 / 18)
  boundary skeleton of (voxels above -400 HU within 2.5 mm of the filter mask, plus filter-only thin vessels); radius = distance to the mask boundary + half a voxel where the image shows the vessel, sqrt(2) x scale - 0.5 mm elsewhere
Group: three parallel cylinders of radius 3 mm with centers 7.5 mm apart (1.5 mm gaps): number of skeleton lines found and the radius each method gives.
"""
import sys, json, numpy as np, scipy.ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize
vox = 0.625; N = 150; SIG = [0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0]; rs = np.random.RandomState(1)
zz, yy, xx = np.mgrid[0:N, 0:N, 0:N]; P = np.stack([zz, yy, xx], -1).astype(np.float32) * vox; ctr = np.array([N / 2] * 3) * vox


def tube(center, direction, r):
    d = direction / np.linalg.norm(direction); w = P - center; t = (w @ d)[..., None] * d; dist = np.linalg.norm(w - t, axis=-1); return np.clip(0.5 - (dist - r) / vox, 0, 1)


def acquire(frac):
    f = ndi.gaussian_filter(frac, (1.0 / vox, 0.5 / vox, 0.5 / vox)); ct = -850 + 890 * f + rs.normal(0, 20, f.shape); return ndi.gaussian_filter(ct, 0.5).astype(np.float32)


def filt(ct):
    V = np.zeros(ct.shape, np.float32); S = np.zeros(ct.shape, np.float32); pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    for sg in SIG:
        def d(p):
            o = [0, 0, 0]; o[p[0]] += 1; o[p[1]] += 1; return ndi.gaussian_filter(ct, sg / vox, order=o, mode="nearest")
        with ThreadPoolExecutor(6) as ex: H = list(ex.map(d, pairs))
        M = np.empty(ct.shape + (3, 3), np.float32); M[..., 0, 0], M[..., 1, 1], M[..., 2, 2] = H[0], H[1], H[2]; M[..., 0, 1] = M[..., 1, 0] = H[3]; M[..., 0, 2] = M[..., 2, 0] = H[4]; M[..., 1, 2] = M[..., 2, 1] = H[5]
        ev = np.linalg.eigvalsh(M); l1, l2, l3 = ev[..., 0], ev[..., 1], ev[..., 2]
        v = np.where((l1 < 0) & (l2 < 0), sg ** 2 * (-l2) * np.clip(1 - np.abs(l3) / np.maximum(-l2, 1e-6), 0, 1), 0).astype(np.float32); b = v > V; V[b] = v[b]; S[b] = sg
    return V, S


def estimate(ct, central):
    V, S = filt(ct); mf = apply_hysteresis_threshold(V, 7, 18); lab, k = ndi.label(mf, np.ones((3, 3, 3)))
    if k == 0: return None
    mf = lab == (np.bincount(lab.ravel())[1:].argmax() + 1); sk0 = skeletonize(mf) & central
    near = ndi.binary_dilation(mf, iterations=int(round(2.5 / vox))) & (ct > -400)                 # voxels the image itself shows as vessel (half-maximum between vessel and lung)
    M = near | (mf & (S <= 2.0))                 # thin vessels the threshold misses stay as the filter mask
    sk = skeletonize(M) & central; edt = ndi.distance_transform_edt(M, sampling=vox) + 0.5 * vox; r_thin = np.maximum(np.sqrt(2) * S - 0.5, 0.5)
    new = np.where(near, edt, r_thin)
    if sk.sum() == 0 or sk0.sum() == 0: return None
    return dict(scale=float(np.median(np.sqrt(2) * S[sk0])), boundary=float(np.median(new[sk])), skeleton_voxels=int(sk.sum()), lines=int(ndi.label(sk, np.ones((3, 3, 3)))[1]),
                scale_p90=float(np.percentile(np.sqrt(2) * S[sk0], 90)), boundary_p90=float(np.percentile(new[sk], 90)), boundary_per_line=[round(float(np.median(new[sk][ndi.label(sk, np.ones((3, 3, 3)))[0][sk] == q])), 2) for q in range(1, ndi.label(sk, np.ones((3, 3, 3)))[1] + 1) if (ndi.label(sk, np.ones((3, 3, 3)))[0][sk] == q).sum() > 5])


central = np.linalg.norm(P - ctr, axis=-1) <= 25.0; res = dict(single=[], group=None)
for r in (0.6, 0.9, 1.4, 2.0, 3.0, 4.5, 6.0, 9.0):
    dvec = rs.normal(size=3); frac = tube(ctr, dvec, r); ct = acquire(frac); e = estimate(ct, central); print(r, e, flush=True)
    res["single"].append(dict(true_mm=r, **({} if e is None else e), peak_HU=float(np.percentile(ct[frac > 0.99], 50)) if (frac > 0.99).any() else None))
frac = np.zeros((N, N, N), np.float32); cs = [ctr + np.array([0, 0, 0]), ctr + np.array([0, 7.5, 0]), ctr + np.array([0, 3.75, 6.5])]
for c in cs: frac = np.maximum(frac, tube(c, np.array([1.0, 0.0, 0.0]), 3.0))
ct = acquire(frac); e = estimate(ct, central); print("group", e); res["group"] = dict(true_radius_each_mm=3.0, spacing_mm=7.5, tubes=3, **e)
for s in res["single"]:
    if "scale" in s: s["scale_error_mm"] = round(s["scale"] - s["true_mm"], 2); s["boundary_error_mm"] = round(s["boundary"] - s["true_mm"], 2)
json.dump(res, open(sys.argv[1], "w"), indent=1)
