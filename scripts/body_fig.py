"""Axial slices of the CT with the body contour program drawn on top (two settings). Usage: python scripts/body_fig.py CASE PHASE out.png"""
import sys, os, numpy as np, SimpleITK as sitk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); from native import DIBH; from bodymodel import body_mask, fit, render
case, phase, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
ct = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/copd_{case:02d}_{phase}.nii.gz")).astype(np.float32); body = body_mask(ct)
A = render(*fit(body, 20.0, 10), ct.shape); B = render(*fit(body, 10.0, 16), ct.shape)
zs = [30, 75, 120]; fig, ax = plt.subplots(1, 3, figsize=(15, 5.4)); ext = [0, ct.shape[2] * 1.5, ct.shape[1] * 1.5, 0]
for a, z in zip(ax, zs):
    a.imshow(ct[z], extent=ext, cmap="gray", vmin=-1000, vmax=400); a.contour(np.arange(ct.shape[2]) * 1.5, np.arange(ct.shape[1]) * 1.5, body[z], [0.5], colors="#00a0ff", linewidths=0.8)
    a.contour(np.arange(ct.shape[2]) * 1.5, np.arange(ct.shape[1]) * 1.5, A[z], [0.5], colors="#ff3b30", linewidths=0.8); a.contour(np.arange(ct.shape[2]) * 1.5, np.arange(ct.shape[1]) * 1.5, B[z], [0.5], colors="#ffd60a", linewidths=0.8)
    a.set_title(f"Axial slice {z}"); a.axis("off")
fig.suptitle("CT body mask (blue), contour program with 345 numbers (red), with 1,050 numbers (yellow)"); fig.tight_layout(); fig.savefig(out, dpi=75); print("wrote", out)
