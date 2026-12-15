"""Native CT (lung only, slab maximum) against the vessel tree program drawn from its code, plus overlay and a whole-lung projection.

Usage: python scripts/tree_vs_ct.py cache.npz program.py out.png
Tubes are drawn as discs of their radius (mm) on the slab, colored by branch generation (steps from the root). Real data only.
"""
import sys, ast, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
cache, prog, out = sys.argv[1:4]
d = np.load(cache); ct, lung, vox, org = d["ct"], d["lung"], float(d["vox"]), np.array(d["origin_mm"])
B = []
for l in open(prog):
    if l.startswith("branch("): a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); B.append(dict(lung=a[0], id=a[1], parent=a[2], pts=np.array(a[3])))
gen = {}
for b in B:   # generation = steps from the root, per lung
    k = (b["lung"], b["id"]); g, j = 0, b["parent"]
    while j >= 0: g += 1; j = [x for x in B if x["lung"] == b["lung"] and x["id"] == j][0]["parent"] if g < 200 else -1
    b["gen"] = g
samples = []   # (z, y, x voxel coords, r voxels, gen)
for b in B:
    T = b["pts"].copy(); T[:, :3] = (T[:, :3] - org) / vox; T[:, 3] /= vox
    for a, c in zip(T[:-1], T[1:]):
        n = max(2, int(np.linalg.norm(c[:3] - a[:3]) / 0.7)) + 1
        for t in np.linspace(0, 1, n): p = a + t * (c - a); samples.append((*p, p[3] * vox))
S = np.array(samples); print("tube samples", len(S), "branches", len(B), "max generation", int(S[:, 4].max()))
disp = np.where(lung > 0, ct, -1000)
def draw(shape, pts, ax1, ax2, cm):   # pts: rows (z,y,x,r,gen); paint discs into 2D image of gens (nan = empty), thick first
    img = np.full(shape, np.nan, np.float32)
    for p in pts[np.argsort(-pts[:, 3])]:
        c1, c2, r = p[ax1], p[ax2], max(p[3], 0.6); i0, i1 = int(max(c1 - r, 0)), int(min(c1 + r + 1, shape[0])); j0, j1 = int(max(c2 - r, 0)), int(min(c2 + r + 1, shape[1]))
        if i1 <= i0 or j1 <= j0: continue
        ii, jj = np.mgrid[i0:i1, j0:j1]; m = (ii - c1) ** 2 + (jj - c2) ** 2 <= r * r; sub = img[i0:i1, j0:j1]; sub[m] = p[4]
    return img
cen = np.argwhere(lung > 0).mean(0); h = int(5 / vox)
fig, ax = plt.subplots(2, 3, figsize=(16, 11.5)); cm = plt.get_cmap("viridis"); gmax = 8.0
for r, (name, axis) in enumerate([("Axial", 0), ("Coronal", 1)]):
    c = int(cen[axis]); sl = [slice(None)] * 3; sl[axis] = slice(c - h, c + h + 1); sl = tuple(sl)
    img = disp[sl].max(axis=axis); sel = S[np.abs(S[:, axis] - c) <= h + 0.0]
    ax1, ax2 = [a for a in (0, 1, 2) if a != axis]; dr = draw(img.shape, sel, ax1, ax2, cm)
    if axis == 1: img = img[::-1]; dr = dr[::-1]
    for j in range(3): ax[r, j].imshow(img, cmap="gray", vmin=-1000, vmax=-200) if j != 1 else ax[r, j].imshow(np.zeros_like(img), cmap="gray", vmin=0, vmax=1)
    ax[r, 1].imshow(np.ma.masked_invalid(dr), cmap=cm, vmin=0.5, vmax=gmax); ax[r, 2].imshow(np.ma.masked_invalid(dr), cmap=cm, vmin=0.5, vmax=gmax, alpha=0.65)
    ax[r, 0].set_title(f"{name}: native CT, lung only, 10 mm slab (max)"); ax[r, 1].set_title(f"{name}: tree program, same slab, color = radius, mm 0.5 to 8"); ax[r, 2].set_title(f"{name}: program over CT")
for a in ax.ravel(): a.axis("off")
fig.suptitle("COPDgene case 1, expiration, native in-plane resolution 0.625 mm"); fig.tight_layout(); fig.savefig(out, dpi=80); print("wrote", out)
