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
# Large scales vary slowly, so they are computed on a coarser grid (factor 2 for sigma 2.8 and 4.0 mm, 4 for 5.6 and 8.0 mm; sigma is then at least 2.2 coarse voxels) and the response is
# interpolated back. EXACT=1 computes every scale on the full grid (the earlier behavior).
import os
COARSE = {} if os.environ.get("EXACT") else {2.8: 2, 4.0: 2, 5.6: 4, 8.0: 4}


def response(vol, sg, vx, inside_g, dist_g):
    """Tube filter value at scale sg (mm) on a grid with voxel size vx, only where inside_g."""
    s = sg / vx
    def d(p):
        o = [0, 0, 0]; o[p[0]] += 1; o[p[1]] += 1; return ndi.gaussian_filter(vol, s, order=o, mode="nearest")
    with ThreadPoolExecutor(6) as ex: H = list(ex.map(d, pairs))
    sel = np.nonzero(inside_g)
    h = np.stack([x[sel] for x in H], 1); del H
    M = np.empty((len(h), 3, 3), np.float32)
    M[:, 0, 0], M[:, 1, 1], M[:, 2, 2] = h[:, 0], h[:, 1], h[:, 2]
    M[:, 0, 1] = M[:, 1, 0] = h[:, 3]; M[:, 0, 2] = M[:, 2, 0] = h[:, 4]; M[:, 1, 2] = M[:, 2, 1] = h[:, 5]; del h
    ev = np.linalg.eigvalsh(M); del M                      # ascending: l1 <= l2 <= l3
    l1, l2, l3 = ev[:, 0], ev[:, 1], ev[:, 2]
    v = np.where((l1 < 0) & (l2 < 0), sg ** 2 * (-l2) * np.clip(1 - np.abs(l3) / np.maximum(-l2, 1e-6), 0, 1), 0).astype(np.float32)
    v = np.where(dist_g[sel] >= 0.7 * np.sqrt(2.0) * sg, v, 0).astype(np.float32)
    out = np.zeros(vol.shape, np.float32); out[sel] = v; return out


for sg in SIGMAS:
    f = COARSE.get(sg, 1)
    if f == 1:
        v_full = response(ct, sg, vox, inside, dist_out)
    else:
        sh = tuple((n // f) * f for n in ct.shape); sl = tuple(slice(0, n) for n in sh); cs = tuple(n // f for n in ct.shape)
        blk = lambda a, fn: fn(a[sl].reshape(cs[0], f, cs[1], f, cs[2], f), axis=(1, 3, 5))
        ct_c = blk(ct.astype(np.float32), np.mean); in_c = blk(inside, np.any); dist_c = blk(dist_out, np.min)   # min: keeps the margin test conservative
        v_c = response(ct_c, sg, vox * f, in_c, dist_c) / f ** 2   # derivatives are taken per voxel, so the coarse grid gives f^2 times the value
        v_full = np.zeros(ct.shape, np.float32); v_full[sl] = ndi.zoom(v_c, f, order=1, mode="nearest")
        v_full[~inside] = 0; v_full[dist_out < 0.7 * np.sqrt(2.0) * sg] = 0
    better = v_full > V; V = np.where(better, v_full, V); S = np.where(better, np.float32(sg), S)
    print(f"sigma {sg} mm done, {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(out, V=V, S=S, ct=raw.astype(np.int16), lung=lung, vox=vox, origin_mm=origin_mm)
print("saved", out, f"{time.time() - t0:.0f}s")
