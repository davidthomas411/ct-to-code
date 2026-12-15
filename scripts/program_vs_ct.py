"""Side by side: real CT (lung only) against the tube program rendered from code, same slab, plus an overlay.

Usage: python scripts/program_vs_ct.py ct.nii.gz totalsegmentator_dir program.py out.png
Slab = 10 mm thick maximum intensity projection of the CT inside the lung, and the program tubes (radius in mm) rasterized on the same grid.
Arrays (z, y, x); grid 1.5 x 1.5 x 2 mm; tube coordinates mm (z, y, x). Real data only.
"""
import sys, ast, numpy as np, SimpleITK as sitk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ct_path, seg, prog, out = sys.argv[1:5]; SP = np.array([2.0, 1.5, 1.5])
ct = sitk.GetArrayFromImage(sitk.ReadImage(ct_path)).astype(np.float32)
lung = np.zeros(ct.shape, bool)
for l in ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]:
    lung |= sitk.GetArrayFromImage(sitk.ReadImage(f"{seg}/{l}.nii.gz")) > 0
tubes = [np.array(ast.literal_eval(l[5:l.rindex(")")])) for l in open(prog) if l.startswith("tube(")]
# Rasterize: a ball of the local radius at points every 0.5 mm along each polyline.
R = np.zeros(ct.shape, bool); zz, yy, xx = np.indices((13, 13, 13)) - 6
for T in tubes:
    for a, b in zip(T[:-1], T[1:]):
        n = max(2, int(np.linalg.norm(b[:3] - a[:3]) / 0.5)) + 1
        for t in np.linspace(0, 1, n):
            p = a + t * (b - a); c = np.round(p[:3] / SP).astype(int); r = p[3]
            d2 = (zz * SP[0]) ** 2 + (yy * SP[1]) ** 2 + (xx * SP[2]) ** 2
            m = d2 <= r * r; m[6, 6, 6] = True
            lo = np.maximum(c - 6, 0); hi = np.minimum(c + 7, ct.shape); sl = tuple(slice(l, h) for l, h in zip(lo, hi))
            sub = m[tuple(slice(l - (ci - 6), h - (ci - 6)) for l, h, ci in zip(lo, hi, c))]
            R[sl] |= sub
print("rasterized voxels", int(R.sum()), "lung voxels", int(lung.sum()))
disp = np.where(lung, ct, -1000)
mid = np.argwhere(lung).mean(0).astype(int); h = 2   # slab half-thickness: 2 slices in z (4 mm each side), 3 in y/x
def slab(vol, axis, c, f):
    hw = h if axis == 0 else 3; s = [slice(None)] * 3; s[axis] = slice(max(c - hw, 0), c + hw + 1); return f(vol[tuple(s)], axis=axis)
def orient(a, axis):  # image, extent
    if axis == 0: return a[::1], [0, a.shape[1] * 1.5, 0, a.shape[0] * 1.5], "upper"
    return a[::-1], [0, a.shape[1] * 1.5, 0, a.shape[0] * 2.0], "upper"
fig, ax = plt.subplots(2, 3, figsize=(15, 10.5))
for r, (name, axis) in enumerate([("Axial", 0), ("Coronal", 1)]):
    c = mid[axis]; img = slab(disp, axis, c, np.max); pr = slab(R, axis, c, np.max).astype(float)
    im, ext, _ = orient(img, axis); pm, _, _ = orient(pr, axis)
    ax[r, 0].imshow(im, extent=ext, cmap="gray", vmin=-1000, vmax=0); ax[r, 0].set_title(f"{name}: real CT, lung only, 10 mm slab (max)")
    ax[r, 1].imshow(pm, extent=ext, cmap="gray", vmin=0, vmax=1); ax[r, 1].set_title(f"{name}: tube program rendered, same slab")
    ax[r, 2].imshow(im, extent=ext, cmap="gray", vmin=-1000, vmax=0); ax[r, 2].imshow(np.ma.masked_where(pm == 0, pm), extent=ext, cmap="autumn", alpha=0.6, vmin=0, vmax=1); ax[r, 2].set_title(f"{name}: program (red) over CT")
    for a in ax[r]: a.axis("off")
fig.suptitle("COPDgene case 1, expiration. Left: data. Middle: the program. Right: overlay."); fig.tight_layout(); fig.savefig(out, dpi=110); print("wrote", out)
