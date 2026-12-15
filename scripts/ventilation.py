"""Lung tissue expansion exhale -> inhale from the registration field and from CT density, and a consistency check between the two.

Usage: python scripts/ventilation.py CASE out_prefix
Inputs (dibh-itv): working-grid CT of both phases, TotalSegmentator lobes of both phases, GPU registration field exp -> insp (mm, components x, y, z, on the exp grid).
J_jac   = det(I + grad u), local volume ratio insp/exp from the field.
J_HU    = rho_exp / rho_insp(x + u) with rho = (1000 + HU) / 1000 g/cm3 (mass of tissue plus blood in a voxel is taken as conserved; a stated assumption).
Ventilation (fractional volume change) = J - 1; from HU it equals (HU_exp - HU_insp) / (1000 + HU_insp) at corresponding points.
Parenchyma = lung eroded by 2 voxels with HU_exp < -500 (vessels and airway walls excluded). Densities are Gaussian smoothed (sigma 2 voxels, mask weighted) before the ratio.
Writes <out>.json and <out>.png.
"""
import sys, os, json, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); from native import DIBH, LOBES
case, out = int(sys.argv[1]), sys.argv[2]; SP = np.array([2.0, 1.5, 1.5]); c = f"copd_{case:02d}"
rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(p)).astype(np.float32)
ct_e, ct_i = rd(f"{DIBH}/data/copd_ds/{c}_exp.nii.gz"), rd(f"{DIBH}/data/copd_ds/{c}_insp.nii.gz")
u = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/{c}_dvf_ca3.npy").astype(np.float32)          # (z, y, x, [dx, dy, dz]) mm
lobe = lambda ph: {l: rd(f"{DIBH}/seg_copd/{c}_{ph}/{l}.nii.gz") > 0 for l in LOBES}
Le, Li = lobe("exp"), lobe("insp"); lung_e = np.any(list(Le.values()), 0); lung_i = np.any(list(Li.values()), 0)
us = np.stack([ndi.gaussian_filter(u[..., k], 1.0) for k in range(3)], -1)                                          # light smoothing: the field is stored as float16
comp = {0: 2, 1: 1, 2: 0}                                                                                           # field component -> array axis (x -> axis 2, y -> 1, z -> 0 is index map below)
ax_of = {0: 2, 1: 1, 2: 0}                                                                                          # component k (x, y, z) varies along this array axis
Fm = np.zeros(u.shape[:3] + (3, 3), np.float32)
for i in range(3):
    for j in range(3):                                                                                              # d u_i / d x_j with x_j the physical coordinate along component j
        Fm[..., i, j] = np.gradient(us[..., i], SP[ax_of[j]], axis=ax_of[j]) + (1.0 if i == j else 0.0)
J = np.linalg.det(Fm)
zz, yy, xx = np.mgrid[0:u.shape[0], 0:u.shape[1], 0:u.shape[2]].astype(np.float32)
pts = [zz + u[..., 2] / SP[0], yy + u[..., 1] / SP[1], xx + u[..., 0] / SP[2]]
ct_w = ndi.map_coordinates(ct_i, pts, order=1, mode="nearest")                                                      # insp CT warped to the exp grid
par = ndi.binary_erosion(lung_e, iterations=2) & (ct_e < -500) & (ct_w < -300)
w = par.astype(np.float32); g = lambda a: ndi.gaussian_filter(a * w, 2.0) / np.maximum(ndi.gaussian_filter(w, 2.0), 1e-3)
rho_e, rho_w = g((1000 + ct_e) / 1000), g((1000 + ct_w) / 1000); Jh = rho_e / np.maximum(rho_w, 1e-3); Js = g(J)
sel = par & (ndi.gaussian_filter(w, 2.0) > 0.5)
r = np.corrcoef(Js[sel], Jh[sel])[0, 1]
vol = lambda m: float(m.sum() * np.prod(SP) / 1e6)
res = dict(case=case, lung_volume_exp_L=round(vol(lung_e), 3), lung_volume_insp_L=round(vol(lung_i), 3), volume_ratio_masks=round(vol(lung_i) / vol(lung_e), 3),
           volume_ratio_from_field=round(float(J[lung_e].mean()), 3), mean_J_parenchyma_field=round(float(J[sel].mean()), 3), mean_J_parenchyma_HU=round(float(Jh[sel].mean()), 3),
           median_J_field=round(float(np.median(J[sel])), 3), median_J_HU=round(float(np.median(Jh[sel])), 3), corr_J_field_vs_HU_smoothed=round(float(r), 3),
           voxels_J_le_0_in_lung=int((J[lung_e] <= 0).sum()), parenchyma_voxels=int(sel.sum()),
           mean_HU_exp_parenchyma=round(float(ct_e[par].mean()), 1), mean_HU_insp_warped_parenchyma=round(float(ct_w[par].mean()), 1),
           mass_ratio_lung_insp_over_exp=round(float(((1000 + ct_i[lung_i]) / 1000).sum() / ((1000 + ct_e[lung_e]) / 1000).sum()), 3), lobes={})
for l in LOBES:
    m = Le[l] & sel
    if m.sum() > 100: res["lobes"][l] = dict(voxels=int(m.sum()), J_field=round(float(J[m].mean()), 3), J_HU=round(float(Jh[m].mean()), 3), vent_field_pct=round(100 * float(J[m].mean() - 1), 1))
zi = np.nonzero(sel.any((1, 2)))[0]; edges = np.linspace(zi.min(), zi.max() + 1, 4); thirds = []
for a, b in zip(edges[:-1], edges[1:]):
    m = sel.copy(); m[:int(a)] = False; m[int(b):] = False; thirds.append(dict(z_slices=[int(a), int(b)], J_field=round(float(J[m].mean()), 3), J_HU=round(float(Jh[m].mean()), 3)))
res["z_thirds_inferior_to_superior"] = thirds
lobe_id = np.zeros(ct_e.shape, np.int8)
for k_, l_ in enumerate(LOBES): lobe_id[Le[l_]] = k_ + 1
ii = np.argwhere(sel)[::4]; np.savez_compressed(out + "_samples.npz", rho_e=rho_e[tuple(ii.T)], rho_w=rho_w[tuple(ii.T)], J=Js[tuple(ii.T)], Jh=Jh[tuple(ii.T)], z=ii[:, 0], lobe=lobe_id[tuple(ii.T)])
print(json.dumps({k: v for k, v in res.items() if k not in ("lobes",)}, indent=1)); print(json.dumps(res["lobes"], indent=1)); json.dump(res, open(out + ".json", "w"), indent=1)
zc = int(np.nonzero(sel.any((1, 2)))[0].mean()); yc = int(np.argwhere(sel)[:, 1].mean()); fig, ax = plt.subplots(2, 3, figsize=(16, 10.5))
for r_, (name, sl) in enumerate([("Coronal", (slice(None), yc, slice(None))), ("Axial", (zc, slice(None), slice(None)))]):
    ext = [0, ct_e.shape[2] * 1.5, 0, ct_e.shape[0] * 2.0] if r_ == 0 else [0, ct_e.shape[2] * 1.5, 0, ct_e.shape[1] * 1.5]
    flip = (lambda a: a) if r_ == 0 else (lambda a: a)
    bg = np.where(lung_e[sl], ct_e[sl], np.nan)
    for k, (title, A, vmin, vmax, cmap) in enumerate([("CT, exhale (HU)", ct_e, -1000, -300, "gray"), ("J from the registration field", np.where(sel, Js, np.nan), 0.9, 1.6, "viridis"), ("J from CT density", np.where(sel, Jh, np.nan), 0.9, 1.6, "viridis")]):
        a = ax[r_, k]; img = A[sl]; img = np.where(lung_e[sl], img, np.nan) if k == 0 else img
        a.imshow(img if r_ else img[::-1], extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper"); a.set_title(f"{name}: {title}"); a.axis("off")
fig.suptitle(f"COPDgene case {case}: local volume ratio inhale / exhale (J), parenchyma only"); fig.tight_layout(); fig.savefig(out + ".png", dpi=75)
fig2, a = plt.subplots(1, 2, figsize=(11, 4.5)); idx = np.random.RandomState(0).choice(np.nonzero(sel.ravel())[0], 40000, replace=False)
a[0].hexbin(Js.ravel()[idx], Jh.ravel()[idx], gridsize=60, extent=(0.8, 2.2, 0.8, 2.2), bins="log", cmap="gray_r"); a[0].plot([0.8, 2.2], [0.8, 2.2], "r-", lw=1); a[0].set_xlabel("J from registration field"); a[0].set_ylabel("J from CT density"); a[0].set_title(f"Smoothed voxels, r = {r:.2f}")
names = list(res["lobes"]); a[1].bar(np.arange(len(names)) - 0.2, [res["lobes"][n]["J_field"] for n in names], 0.4, label="field"); a[1].bar(np.arange(len(names)) + 0.2, [res["lobes"][n]["J_HU"] for n in names], 0.4, label="CT density")
a[1].set_xticks(range(len(names))); a[1].set_xticklabels([n.replace("lung_", "").replace("_lobe", "") for n in names], rotation=20, fontsize=8); a[1].set_ylim(1, None); a[1].set_ylabel("mean J"); a[1].legend(); a[1].set_title("Mean J per lobe")
fig2.tight_layout(); fig2.savefig(out + "_check.png", dpi=75); print("wrote", out)
