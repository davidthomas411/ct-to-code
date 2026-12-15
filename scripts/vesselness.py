"""Multiscale tube filter on the native CT inside the lungs. Writes a compressed cache of the cropped, isotropic volume.

Usage: python scripts/vesselness.py CASE PHASE out.npz [voxel_mm]
The CT is cropped to the lung box and resampled to isotropic voxels (default 0.625 mm, the in-plane size of case 1).
For each scale sigma (mm), V = sigma^2 * (-l2) * (1 - |l3| / |l2|) where l1 <= l2 <= l3 are the Hessian eigenvalues, kept where l1 < 0 and l2 < 0
(a bright tube has two strongly negative eigenvalues and one near zero). Saved: V (max over scales), S (sigma at the maximum), ct, lung (left=1, right=2).
"""
import sys, time, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
from native import load_native, lung_sides_native

case, phase, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; vox = float(sys.argv[4]) if len(sys.argv) > 4 else 0.625
SIGMAS = [0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0]; t0 = time.time()
im = load_native(case, phase); L, R = lung_sides_native(case, phase, im)
lung = np.zeros(L.shape, np.uint8); lung[L] = 1; lung[R] = 2
idx = np.argwhere(lung > 0); lo = np.maximum(idx.min(0) - 6, 0); hi = np.minimum(idx.max(0) + 7, lung.shape)
sp_zyx = np.array(im.GetSpacing()[::-1])
crop = tuple(slice(a, b) for a, b in zip(lo, hi))
ct = sitk.GetArrayFromImage(im)[crop]; lung = lung[crop]
# Resample to isotropic: linear for CT, nearest for the lung labels.
def iso(a, order):
    f = sp_zyx / vox; return ndi.zoom(a, f, order=order, mode="nearest").astype(a.dtype)
ct = iso(ct, 1); lung = iso(lung, 0); print("iso shape", ct.shape, "lung voxels", int((lung > 0).sum()), f"{time.time() - t0:.0f}s", flush=True)
origin_mm = (lo * sp_zyx).tolist()
inside = ndi.binary_dilation(lung > 0, iterations=2)
raw = ct
dist_out = ndi.distance_transform_edt(lung > 0) * vox   # mm to the nearest non-lung voxel; a tube of radius r needs about r of lung around its axis
V = np.zeros(ct.shape, np.float32); S = np.zeros(ct.shape, np.float32)
pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
for sg in SIGMAS:
    s = sg / vox
    def d(p):
        o = [0, 0, 0]; o[p[0]] += 1; o[p[1]] += 1; return ndi.gaussian_filter(ct, s, order=o, mode="nearest")
    with ThreadPoolExecutor(6) as ex: H = list(ex.map(d, pairs))
    sel = np.nonzero(inside)
    h = np.stack([x[sel] for x in H], 1); del H
    M = np.empty((len(h), 3, 3), np.float32)
    M[:, 0, 0], M[:, 1, 1], M[:, 2, 2] = h[:, 0], h[:, 1], h[:, 2]
    M[:, 0, 1] = M[:, 1, 0] = h[:, 3]; M[:, 0, 2] = M[:, 2, 0] = h[:, 4]; M[:, 1, 2] = M[:, 2, 1] = h[:, 5]; del h
    ev = np.linalg.eigvalsh(M); del M                      # ascending: l1 <= l2 <= l3
    l1, l2, l3 = ev[:, 0], ev[:, 1], ev[:, 2]
    v = np.where((l1 < 0) & (l2 < 0), sg ** 2 * (-l2) * np.clip(1 - np.abs(l3) / np.maximum(-l2, 1e-6), 0, 1), 0).astype(np.float32)
    v = np.where(dist_out[sel] >= 0.7 * np.sqrt(2.0) * sg, v, 0).astype(np.float32)
    cur = V[sel]; better = v > cur; V[sel] = np.where(better, v, cur); S[sel] = np.where(better, sg, S[sel])
    print(f"sigma {sg} mm done, {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(out, V=V, S=S, ct=raw.astype(np.int16), lung=lung, vox=vox, origin_mm=origin_mm)
print("saved", out, f"{time.time() - t0:.0f}s")
