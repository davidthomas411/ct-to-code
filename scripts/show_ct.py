"""Render axial, coronal and sagittal slices of a working-grid CT, plain and with the tube program drawn on top.

Usage: python scripts/show_ct.py ct.nii.gz out.png [program.py]
Arrays are (z, y, x); working grid 1.5 x 1.5 x 2 mm. Tube coordinates are mm (z, y, x). Real data only.
"""
import sys, ast, numpy as np, SimpleITK as sitk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ct_path, out = sys.argv[1:3]; prog = sys.argv[3] if len(sys.argv) > 3 else None
ct = sitk.GetArrayFromImage(sitk.ReadImage(ct_path)).astype(np.float32); SP = np.array([2.0, 1.5, 1.5])
tubes = []
if prog:
    for ln in open(prog):
        if ln.startswith("tube("): tubes.append(np.array(ast.literal_eval(ln[5:ln.rindex(")")])))
# Slice through the middle of the lung (HU < -500 voxels).
idx = np.argwhere(ct < -500); c = np.median(idx, axis=0).astype(int)
W = dict(cmap="gray", vmin=-1000, vmax=400)
views = [("Axial", lambda a: a[c[0]], lambda T: (T[:, 2], ct.shape[1] * 1.5 - T[:, 1]), 0, c[0] * 2.0, (1.5, 1.5)),
         ("Coronal", lambda a: a[:, c[1]][::-1], lambda T: (T[:, 2], T[:, 0]), 1, c[1] * 1.5, (1.5, 2.0)),
         ("Sagittal", lambda a: a[:, :, c[2]][::-1], lambda T: (T[:, 1], T[:, 0]), 2, c[2] * 1.5, (1.5, 2.0))]
rows = 2 if tubes else 1
fig, ax = plt.subplots(rows, 3, figsize=(15, 5.2 * rows), squeeze=False)
for j, (name, sl, proj, axis, pos, (px, py)) in enumerate(views):
    img = sl(ct); ext = [0, img.shape[1] * px, 0, img.shape[0] * py]
    for r in range(rows):
        a = ax[r, j]; a.imshow(img, extent=ext, aspect="equal", **W); a.set_title(name + (" with tube program" if r else "")); a.axis("off")
    if tubes:
        for T in tubes:
            m = np.abs(T[:, axis] - pos) <= 3.0 # points within 3 mm of the slice
            if m.sum() < 1: continue
            x, y = proj(T); ax[1, j].plot(x[m], y[m], "r.", ms=2)
fig.suptitle(f"{ct_path.split('/')[-1]}  W/L -1000..400 HU  slices z={c[0]}, y={c[1]}, x={c[2]}"); fig.tight_layout(); fig.savefig(out, dpi=110)
print("wrote", out, "tubes:", len(tubes), "shape", ct.shape)
