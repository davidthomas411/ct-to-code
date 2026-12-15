"""Where the HU variation inside organs comes from (case 1): mean, SD, smooth spatial trend, residual texture and noise, edge effect, and change between phases.

Usage: python scripts/organ_hu.py CASE out_prefix
Per structure (TotalSegmentator mask eroded by 2 voxels unless noted):
  SD            total SD of HU
  trend R2      share of the variance explained by a quadratic polynomial in (z, y, x) (10 numbers per organ)
  residual SD   SD after removing the polynomial; of this,
  high-pass SD  SD of (CT - 3D Gaussian smoothed CT, sigma 2 voxels): noise plus fine texture
  edge          mean HU in the first voxel inside the boundary minus the mean at depth of 4 voxels or more (partial volume)
  phase         mean HU at inhale minus exhale
Writes <out>.json and <out>.png.
"""
import sys, os, json, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); from native import DIBH
case, out = int(sys.argv[1]), sys.argv[2]; c = f"copd_{case:02d}"; SP = np.array([2.0, 1.5, 1.5]); rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(p))
ct = {ph: rd(f"{DIBH}/data/copd_ds/{c}_{ph}.nii.gz").astype(np.float32) for ph in ("exp", "insp")}
names = ["liver", "spleen", "kidney_left", "kidney_right", "heart", "aorta", "autochthon_left", "autochthon_right", "stomach", "pancreas"]; res = []
def design(p):
    z, y, x = (p[:, 0] - 150) / 150, (p[:, 1] - 160) / 160, (p[:, 2] - 160) / 160; return np.stack([np.ones_like(z), z, y, x, z * z, y * y, x * x, z * y, z * x, y * x], 1)
for n in names:
    f = f"{DIBH}/seg_copd/{c}_exp/{n}.nii.gz"
    if not os.path.exists(f): continue
    m = rd(f) > 0; core = ndi.binary_erosion(m, iterations=2)
    if core.sum() < 500: continue
    v = ct["exp"][core]; idx = np.argwhere(core) * SP; co = np.linalg.lstsq(design(idx), v, rcond=None)[0]; fitv = design(idx) @ co; r2 = 1 - ((v - fitv) ** 2).sum() / ((v - v.mean()) ** 2).sum()
    hp = ct["exp"] - ndi.gaussian_filter(ct["exp"], 2.0); depth = ndi.distance_transform_edt(m); first = m & (depth <= 1.5); deep = m & (depth >= 4.5)
    mi = rd(f"{DIBH}/seg_copd/{c}_insp/{n}.nii.gz") > 0; ci = ndi.binary_erosion(mi, iterations=2)
    res.append(dict(name=n, voxels=int(core.sum()), mean_HU=round(float(v.mean()), 1), SD=round(float(v.std()), 1), trend_R2=round(float(r2), 3), residual_SD=round(float((v - fitv).std()), 1), highpass_SD=round(float(hp[core].std()), 1),
                    edge_first_voxel_minus_deep_HU=round(float(ct["exp"][first].mean() - ct["exp"][deep].mean()), 1) if deep.sum() > 50 else None, phase_insp_minus_exp_HU=round(float(ct["insp"][ci].mean() - v.mean()), 1) if ci.sum() > 500 else None))
    print(res[-1], flush=True)
json.dump(res, open(out + ".json", "w"), indent=1)
fig, ax = plt.subplots(1, 3, figsize=(17, 5)); x = np.arange(len(res)); nm = [r["name"].replace("_", " ") for r in res]
ax[0].bar(x - 0.2, [r["SD"] for r in res], 0.4, label="total SD"); ax[0].bar(x + 0.2, [r["residual_SD"] for r in res], 0.4, label="after the 10-term polynomial"); ax[0].plot(x, [r["highpass_SD"] for r in res], "k^", label="high-pass SD (noise + texture)"); ax[0].set_xticks(x); ax[0].set_xticklabels(nm, rotation=40, ha="right", fontsize=8); ax[0].set_ylabel("HU"); ax[0].legend(fontsize=8); ax[0].set_title("Variation inside each organ")
ax[1].bar(x, [r["trend_R2"] for r in res]); ax[1].set_xticks(x); ax[1].set_xticklabels(nm, rotation=40, ha="right", fontsize=8); ax[1].set_ylabel("R2"); ax[1].set_title("Share of variance explained by the polynomial trend")
ax[2].bar(x - 0.2, [r["edge_first_voxel_minus_deep_HU"] or 0 for r in res], 0.4, label="edge: first voxel minus deep"); ax[2].bar(x + 0.2, [r["phase_insp_minus_exp_HU"] or 0 for r in res], 0.4, label="inhale minus exhale (mean)"); ax[2].set_xticks(x); ax[2].set_xticklabels(nm, rotation=40, ha="right", fontsize=8); ax[2].set_ylabel("HU"); ax[2].legend(fontsize=8); ax[2].set_title("Edge effect and phase change")
fig.tight_layout(); fig.savefig(out + ".png", dpi=70); print("wrote", out)
