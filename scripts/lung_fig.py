"""Lung surface programs against the TotalSegmentator lung masks, exhale and inhale. Usage: python scripts/lung_fig.py CASE out.png"""
import sys, os, numpy as np, SimpleITK as sitk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); from native import DIBH, LOBES
case, out = int(sys.argv[1]), sys.argv[2]; z = np.load(f"results/copd_{case:02d}_lungsurface_L12.npz"); fig, ax = plt.subplots(2, 4, figsize=(18, 9))
for r, ph in enumerate(("exp", "insp")):
    c = f"copd_{case:02d}_{ph}"; ct = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/{c}.nii.gz")).astype(np.float32)
    ms = np.zeros(ct.shape, bool)
    for l in LOBES: ms |= sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/seg_copd/{c}/{l}.nii.gz")) > 0
    P = z[f"{ph}_lung_left"] | z[f"{ph}_lung_right"]; zc = int(np.argwhere(ms)[:, 0].mean()); yc = int(np.argwhere(ms)[:, 1].mean())
    for k, (name, sl, ext) in enumerate([("Axial", (zc, slice(None), slice(None)), [0, ct.shape[2] * 1.5, ct.shape[1] * 1.5, 0]), ("Coronal", (slice(None), yc, slice(None)), [0, ct.shape[2] * 1.5, 0, ct.shape[0] * 2.0])]):
        for j in range(2):
            a = ax[r, 2 * k + j]; img = ct[sl] if k == 0 else ct[sl][::-1]; a.imshow(img, extent=ext, cmap="gray", vmin=-1000, vmax=400)
            m1 = ms[sl] if k == 0 else ms[sl][::-1]; p1 = P[sl] if k == 0 else P[sl][::-1]; xs = np.arange(m1.shape[1]) * 1.5; ys = (np.arange(m1.shape[0]) * (1.5 if k == 0 else 2.0)) if k == 0 else (ct.shape[0] * 2.0 - np.arange(m1.shape[0]) * 2.0)
            a.contour(xs, ys, m1, [0.5], colors="#00a0ff", linewidths=0.9)
            if j == 1: a.contour(xs, ys, p1, [0.5], colors="#ff3b30", linewidths=0.9)
            a.set_title(f"{ph}, {name}" + (": mask (blue), surface program (red)" if j else ": mask (blue)")); a.axis("off")
fig.suptitle("Lung surface programs (degree 12, 172 numbers per lung) against TotalSegmentator lung masks"); fig.tight_layout(); fig.savefig(out, dpi=70); print("wrote", out)
