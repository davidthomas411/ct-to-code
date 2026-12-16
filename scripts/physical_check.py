"""Physical consistency of the per-lobe elastic sliding field against the GPU registration field, all 10 COPDgene cases.

Usage: python scripts/physical_check.py        reads results/lm_copd_NN_fem_per_lobe.npz (fem_base.py) and the registration field; writes results/physical_check.json
Fields are exhale -> inhale displacements in mm on the working grid (1.5 x 1.5 x 2 mm). The elastic field is on a 3x coarser grid and is interpolated linearly. Both fields get the same light smoothing (sigma 1 voxel) before J.
J = det(I + grad u). Lung = TotalSegmentator lung mask of the exhale scan, eroded by 2 voxels (the elastic field is filled by the nearest value outside the lobes).
Reported per field: percent of lung voxels with J <= 0 (folded), J percentiles, mean J over the lung against the measured lung volume ratio (inhale / exhale mask volume).
Density test: parenchyma = lung eroded by 2 voxels, HU_exp < -500 and registration-warped HU_insp < -300. Target = inhale HU at the registration-corresponding point. Predictions of that target from the exhale scan:
  no change: HU_exp;  mass conservation with J of a field: HU = (1000 + HU_exp) / J - 1000.  Median absolute error in HU after Gaussian smoothing (sigma 2 voxels, mask weighted), as in ventilation.py.
A control uses one J for the whole lung (the measured volume ratio). The target comes from the registration field, so the registration J is favored; the question is how close the elastic J gets. Positions are not compared here.
"""
import sys, os, json, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__)); from native import DIBH, LOBES
SP = np.array([2.0, 1.5, 1.5]); R = "results"
rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(p)).astype(np.float32)


def jac(u):
    """u (z, y, x, [dz, dy, dx]) mm -> det(I + grad u), gradients by central differences in mm."""
    us = np.stack([ndi.gaussian_filter(u[..., k], 1.0) for k in range(3)], -1); F = np.zeros(u.shape[:3] + (3, 3), np.float32)
    for i in range(3):
        for j in range(3): F[..., i, j] = np.gradient(us[..., i], SP[j], axis=j) + (1.0 if i == j else 0.0)
    return np.linalg.det(F)


def warp(ct, u):
    zz, yy, xx = np.mgrid[0:u.shape[0], 0:u.shape[1], 0:u.shape[2]].astype(np.float32)
    return ndi.map_coordinates(ct, [zz + u[..., 0] / SP[0], yy + u[..., 1] / SP[1], xx + u[..., 2] / SP[2]], order=1, mode="nearest")


TAG = os.environ.get("TAG", ""); res = dict(per_case={}); Rn = lambda v, k=3: round(float(v), k)
for case in range(1, 11):
    c = f"copd_{case:02d}"; ct_e, ct_i = rd(f"{DIBH}/data/copd_ds/{c}_exp.nii.gz"), rd(f"{DIBH}/data/copd_ds/{c}_insp.nii.gz")
    ug = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/{c}_dvf_ca3.npy").astype(np.float32)[..., [2, 1, 0]]      # (z, y, x, [dz, dy, dx])
    zf = np.load(f"{R}/lm_{c}_fem_per_lobe{TAG}.npz"); uc = zf["u"].astype(np.float32); sh = ug.shape[:3]
    zz, yy, xx = np.mgrid[0:sh[0], 0:sh[1], 0:sh[2]].astype(np.float32); uf = np.stack([ndi.map_coordinates(uc[..., k], [zz / 3, yy / 3, xx / 3], order=1, mode="nearest") for k in range(3)], -1)
    lung = lambda ph: np.any([rd(f"{DIBH}/seg_copd/{c}_{ph}/{l}.nii.gz") > 0 for l in LOBES], 0)
    le, li = lung("exp"), lung("insp"); core = ndi.binary_erosion(le, iterations=2); vr = float(li.sum() / le.sum())
    fields = dict(registration=ug, elastic=uf); J = {k: jac(v) for k, v in fields.items()}; out = {}
    for k in fields:
        j = J[k][core]; out[k] = dict(percent_J_le_0=Rn(100 * (j <= 0).mean(), 4), J_p1=Rn(np.percentile(j, 1)), J_median=Rn(np.median(j)), J_p99=Rn(np.percentile(j, 99)), mean_J_lung=Rn(j.mean()), volume_ratio_masks=Rn(vr), disp_mean_mm=Rn(np.linalg.norm(fields[k][core], axis=1).mean(), 2))
    ct_w = warp(ct_i, ug); par = core & (ct_e < -500) & (ct_w < -300); w = par.astype(np.float32); den = np.maximum(ndi.gaussian_filter(w, 2.0), 1e-3)
    g = lambda a: ndi.gaussian_filter(a * w, 2.0) / den; sel = par & (den > 0.5); tgt = g(ct_w)
    preds = {"no_change": g(ct_e)}
    for k in fields: preds["mass_conservation_J_" + k] = g((1000 + ct_e) / np.maximum(J[k], 0.3) - 1000)
    preds["mass_conservation_uniform_J_volume_ratio"] = g((1000 + ct_e) / vr - 1000)      # control: one J for the whole lung, the measured volume ratio
    out["density_median_abs_error_HU"] = {k: Rn(np.median(np.abs(v[sel] - tgt[sel])), 1) for k, v in preds.items()}
    out["corr_of_ventilation_J_registration_vs_elastic"] = Rn(np.corrcoef(ndi.gaussian_filter(J["registration"], 2.0)[sel], ndi.gaussian_filter(J["elastic"], 2.0)[sel])[0, 1])
    out["corr_of_u_components_registration_vs_elastic"] = [Rn(np.corrcoef(ug[core][:, k], uf[core][:, k])[0, 1]) for k in range(3)]
    res["per_case"][case] = out; print(case, json.dumps(out), flush=True)
pc = res["per_case"]; med = lambda f: Rn(np.median([f(v) for v in pc.values()]), 3)
res["median_over_cases"] = {k: dict(percent_J_le_0=med(lambda v: v[k]["percent_J_le_0"]), J_p1=med(lambda v: v[k]["J_p1"]), J_p99=med(lambda v: v[k]["J_p99"]), abs_error_mean_J_minus_volume_ratio=med(lambda v: abs(v[k]["mean_J_lung"] - v[k]["volume_ratio_masks"]))) for k in ("registration", "elastic")}
res["median_over_cases"]["density_median_abs_error_HU"] = {k: med(lambda v: v["density_median_abs_error_HU"][k]) for k in pc[1]["density_median_abs_error_HU"]}
res["median_over_cases"]["corr_of_ventilation_J"] = med(lambda v: v["corr_of_ventilation_J_registration_vs_elastic"])
json.dump(res, open(f"{R}/physical_check{TAG}.json", "w"), indent=1); print(json.dumps(res["median_over_cases"], indent=1))
