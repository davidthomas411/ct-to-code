"""Write the lung vessel tree of one CT as a code-only tube program and score it against the vessel mask.

Usage: python scripts/vessel_program.py ct.nii.gz totalsegmentator_dir out_prefix
  ct.nii.gz              CT in HU on the 1.5 x 1.5 x 2 mm working grid of dibh-itv (data/copd_ds/copd_01_exp.nii.gz)
  totalsegmentator_dir   folder with the five lung lobe masks (seg_copd/copd_01_exp)
  out_prefix             writes <out_prefix>.py (the program) and <out_prefix>.json (scores)

Arrays are (z, y, x). Program coordinates are mm: voxel index times (2.0, 1.5, 1.5).
"""
import sys, os, time, json
import numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

ct_path, seg, out = sys.argv[1:4]
SP = np.array([2.0, 1.5, 1.5]); t0 = time.time()
im = sitk.ReadImage(ct_path); assert np.allclose(im.GetSpacing(), (1.5, 1.5, 2.0), atol=1e-3), im.GetSpacing()
ct = sitk.GetArrayFromImage(im).astype(np.float32)
LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
lung = np.zeros(ct.shape, bool)
for l in LOBES: lung |= sitk.GetArrayFromImage(sitk.ReadImage(f"{seg}/{l}.nii.gz")) > 0

# 1. Vessel mask: brighter than the local lung background, inside the lung, away from the pleura. Not checked by eye.
inner = ndi.binary_erosion(lung, iterations=2)
w = ndi.gaussian_filter(lung.astype(np.float32), (3, 4, 4)); bg = ndi.gaussian_filter(np.where(lung, ct, 0), (3, 4, 4)) / np.maximum(w, 1e-3)
ves = inner & (ct > -700) & (ct - bg > 120)
lab, k = ndi.label(ves, np.ones((3, 3, 3))); sz = ndi.sum(ves, lab, range(1, k + 1)); ves = np.isin(lab, 1 + np.nonzero(sz >= 30)[0])

# 2. Centerlines and segments between end points and branch points.
sk = skeletonize(ves).astype(bool); P = np.argwhere(sk); ids = -np.ones(ct.shape, np.int64); ids[tuple(P.T)] = np.arange(len(P))
off = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])
nb = [[] for _ in P]; pad = np.pad(ids, 1, constant_values=-1)
for o in off:
    j = pad[tuple((P + 1 + o).T)]
    for i in np.nonzero(j >= 0)[0]: nb[i].append(int(j[i]))
deg = np.array([len(n) for n in nb]); segs, seen = [], set()
for s in np.nonzero(deg != 2)[0]:
    for n in nb[s]:
        if (s, n) in seen: continue
        path = [s, n]; seen.add((s, n))
        while deg[path[-1]] == 2:
            a, b = nb[path[-1]]; path.append(a if a != path[-2] else b)
        seen.add((path[-1], path[-2])); segs.append(path)
rad = ndi.distance_transform_edt(ves, sampling=SP)


def poly(path, step=4):
    k = sorted(set(list(range(0, len(path), step)) + [len(path) - 1])); q = P[np.array(path)[k]]
    return np.c_[q * SP, np.maximum(rad[tuple(q.T)], 0.75)]


tubes = []
for p in segs:
    T = poly(p); L = np.linalg.norm(np.diff(T[:, :3], axis=0), axis=1).sum()
    if L < 4 and (deg[p[0]] == 1 or deg[p[-1]] == 1): continue            # drop short spurs
    tubes.append(T)
length = sum(np.linalg.norm(np.diff(T[:, :3], axis=0), axis=1).sum() for T in tubes)

# 3. The program: one line per vessel segment.
lines = ["# Lung vessel tree. tube([[z, y, x, radius], ...]) in mm on the 1.5 x 1.5 x 2 mm grid."] + [f"tube({np.round(T, 1).tolist()})" for T in tubes]
open(out + ".py", "w").write("\n".join(lines) + "\n")

# 4. Render the program back to voxels and score it against the vessel mask.
S = []
for T in tubes:
    for i in range(len(T) - 1):
        n = max(2, int(np.linalg.norm(T[i + 1, :3] - T[i, :3]) / 0.75)); t = np.linspace(0, 1, n)[:, None]; S.append(T[i] + t * (T[i + 1] - T[i]))
S = np.concatenate(S); g = np.argwhere(ndi.binary_dilation(ves, iterations=2)); d, j = cKDTree(S[:, :3]).query(g * SP)
rec = np.zeros(ct.shape, bool); rec[tuple(g[d <= S[j, 3]].T)] = True
dv = cKDTree(S[:, :3]).query(np.argwhere(ves) * SP)[0]; dr = ndi.distance_transform_edt(~ves, sampling=SP)[rec]
res = dict(lung_volume_L=round(lung.sum() * SP.prod() / 1e6, 2), vessel_voxels=int(ves.sum()), vessel_pct_of_lung=round(100 * ves.sum() / lung.sum(), 2),
           segments=len(tubes), parameters=int(sum(T.size for T in tubes)), program_bytes=os.path.getsize(out + ".py"),
           dice=round(float(2 * (rec & ves).sum() / (rec.sum() + ves.sum())), 3), mask_voxels_within_radius_pct=round(100 * float((rec & ves).sum() / ves.sum()), 1),
           mask_to_centerline_mm_median=round(float(np.median(dv)), 2), mask_to_centerline_mm_p95=round(float(np.quantile(dv, .95)), 2),
           rendered_outside_mask_mm_p95=round(float(np.quantile(dr, .95)), 2), total_length_m=round(length / 1000, 2),
           radius_mm_median=round(float(np.median(S[:, 3])), 2), seconds=round(time.time() - t0, 1))
json.dump(res, open(out + ".json", "w"), indent=1); print(json.dumps(res, indent=1))
