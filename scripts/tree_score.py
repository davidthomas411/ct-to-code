"""Score a vessel tree program against its own CT. Usage: python scripts/tree_score.py cache.npz program.py out.json
Reports only measurable quantities: HU on the tree centerline against all lung voxels, and the share of strong tube-filter voxels (V > 40, pieces >= 60 voxels)
that lie within 2 mm of a centerline sample. The tube filter is the same one that produced the tree, so this is a consistency check, not independent validation."""
import sys, ast, json, numpy as np, scipy.ndimage as ndi
from scipy.spatial import cKDTree
cache, prog, out = sys.argv[1:4]; d = np.load(cache); V, ct, lung, vox, org = d["V"], d["ct"], d["lung"], float(d["vox"]), np.array(d["origin_mm"])
P = []
for l in open(prog):
    if l.startswith("branch("):
        a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); T = np.array(a[3]); T[:, :3] -= org
        for p, q in zip(T[:-1], T[1:]):
            for t in np.linspace(0, 1, max(2, int(np.linalg.norm(q[:3] - p[:3]) / vox)) + 1): P.append((p + t * (q - p))[:3])
P = np.array(P); idx = np.clip(np.round(P / vox).astype(int), 0, np.array(ct.shape) - 1); hu = ct[tuple(idx.T)]
strong = V > 40; lab, k = ndi.label(strong, np.ones((3, 3, 3))); sz = np.bincount(lab.ravel()); strong = np.isin(lab, np.nonzero(sz >= 60)[0][1:]) & (lung > 0)
S = np.argwhere(strong) * vox; dist, _ = cKDTree(P).query(S)
r = dict(centerline_samples=int(len(P)), centerline_HU_median=float(np.median(hu)), centerline_HU_p10=float(np.percentile(hu, 10)), lung_HU_median=float(np.median(ct[lung > 0])),
         share_centerline_above_minus700HU=round(float((hu > -700).mean()), 3), strong_voxels=int(strong.sum()), strong_within_2mm_of_tree=round(float((dist <= 2.0).mean()), 3))
print(json.dumps(r, indent=1)); json.dump(r, open(out, "w"), indent=1)
