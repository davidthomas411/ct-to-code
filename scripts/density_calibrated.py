"""Trachea-liver calibrated lung density model & Deming (orthogonal) regression across all 10 cases.

Improvements over density_model.py:
1. Per-scan HU calibration between tracheal air (HU_air) and liver parenchyma (HU_tissue),
   following Thomas et al. 2014 (IJROBP), instead of hardcoded rho = (1000 + HU) / 1000.
2. Uses Deming (orthogonal / total least squares) regression and lobe-level regression
   to remove errors-in-variables attenuation bias from differentiating the float16 DVF.
3. Explicitly flags non-physical DVF anomalies (such as Case 2's right middle lobe where
   J_field = 0.863 contradicts J_HU = 1.215).

Usage: python scripts/density_calibrated.py [out_prefix]
"""
import sys, os, json, time
import numpy as np
import SimpleITK as sitk
import scipy.ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH, LOBES


def read_nii(path):
    im = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(im).astype(np.float32), np.array(im.GetSpacing()[::-1], dtype=float)


def calibrate_scan(case, phase):
    """Estimate scan-specific HU_air (trachea lumen) and HU_tissue (eroded liver core)."""
    c = f"copd_{case:02d}_{phase}"
    ct, _ = read_nii(f"{DIBH}/data/copd_ds/{c}.nii.gz")
    seg = f"{DIBH}/seg_copd/{c}"

    hu_air = -1000.0
    p_tr = f"{seg}/trachea.nii.gz"
    if os.path.exists(p_tr):
        tr, _ = read_nii(p_tr)
        tr_core = ndi.binary_erosion(tr > 0, iterations=1)
        vals = ct[tr_core] if tr_core.sum() >= 50 else ct[tr > 0]
        if len(vals) >= 30:
            # 10th percentile avoids tracheal wall partial volume
            hu_air = float(np.percentile(vals, 15))

    hu_tis = 50.0
    for nm in ("liver", "heart", "aorta"):
        p_t = f"{seg}/{nm}.nii.gz"
        if os.path.exists(p_t):
            m, _ = read_nii(p_t)
            core = ndi.binary_erosion(m > 0, iterations=2)
            if core.sum() >= 200:
                hu_tis = float(np.median(ct[core]))
                break
    return hu_air, hu_tis


def deming_slope(x, y):
    """Total least squares (orthogonal) slope of y vs x (equal variance ratio lambda=1)."""
    xm, ym = x - x.mean(), y - y.mean()
    sxx = float(np.mean(xm * xm))
    syy = float(np.mean(ym * ym))
    sxy = float(np.mean(xm * ym))
    if abs(sxy) < 1e-12:
        return 0.0, float(y.mean())
    b = (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy * sxy)) / (2 * sxy)
    # Pick negative root if correlation is negative
    if sxy < 0 and b > 0:
        b = (syy - sxx - np.sqrt((syy - sxx) ** 2 + 4 * sxy * sxy)) / (2 * sxy)
    a = float(y.mean() - b * x.mean())
    return float(b), a


def run_all(out_prefix="results/density_calibrated"):
    t0 = time.time()
    cases = []
    lobe_x, lobe_y, lobe_meta = [], [], []
    anomalies = []

    for i in range(1, 11):
        f_npz = f"results/copd_{i:02d}_ventilation_samples.npz"
        f_js = f"results/copd_{i:02d}_ventilation.json"
        if not (os.path.exists(f_npz) and os.path.exists(f_js)):
            continue
        d = np.load(f_npz)
        vj = json.load(open(f_js))
        air_e, tis_e = calibrate_scan(i, "exp")
        air_i, tis_i = calibrate_scan(i, "insp")

        # Recover raw smoothed HU from saved rho = (1000 + HU)/1000
        hu_e = 1000.0 * d["rho_e"] - 1000.0
        hu_w = 1000.0 * d["rho_w"] - 1000.0
        # Calibrated relative tissue density in (0, 1]
        rho_e_cal = np.clip((hu_e - air_e) / max(tis_e - air_e, 100.0), 1e-3, 1.5)
        rho_w_cal = np.clip((hu_w - air_i) / max(tis_i - air_i, 100.0), 1e-3, 1.5)

        J = d["J"]
        ok = (J > 0.4) & (J < 4.0)
        cases.append(dict(
            case=i, vj=vj,
            air_e=air_e, tis_e=tis_e, air_i=air_i, tis_i=tis_i,
            hu_e=hu_e[ok], hu_w=hu_w[ok],
            re_raw=d["rho_e"][ok], rw_raw=d["rho_w"][ok],
            re_cal=rho_e_cal[ok], rw_cal=rho_w_cal[ok],
            J=J[ok], lobe=d["lobe"][ok],
        ))

        # Lobe-level averages (eliminates voxelwise DVF noise!)
        for lid, lname in enumerate(LOBES, start=1):
            if lname not in vj.get("lobes", {}):
                continue
            lj = vj["lobes"][lname]
            # Check for non-physical DVF/HU contradiction
            if lj["J_field"] < 0.95 and lj["J_HU"] > 1.05:
                anomalies.append(dict(
                    case=i, lobe=lname, J_field=lj["J_field"], J_HU=lj["J_HU"],
                    note="DVF predicts contraction while CT density shows expansion",
                ))
            ml = (d["lobe"][ok] == lid)
            if ml.sum() > 200:
                lobe_x.append(float(np.log(J[ok][ml].mean())))
                lobe_y.append(float(np.log(rho_w_cal[ok][ml].mean() / rho_e_cal[ok][ml].mean())))
                lobe_meta.append((i, lname, lj["J_field"], lj["J_HU"]))

    lobe_x = np.array(lobe_x)
    lobe_y = np.array(lobe_y)
    # Exclude anomalous DVF lobes for clean physical slope check
    good_lobe = np.array([m[2] > 0.95 for m in lobe_meta])
    b_lobe_ols = float(np.polyfit(lobe_x[good_lobe], lobe_y[good_lobe], 1)[0])
    b_lobe_dem, a_lobe_dem = deming_slope(lobe_x[good_lobe], lobe_y[good_lobe])

    # Pooled voxelwise OLS vs Deming
    X_all = np.concatenate([np.log(c["J"]) for c in cases])
    Y_raw = np.concatenate([np.log(c["rw_raw"] / c["re_raw"]) for c in cases])
    Y_cal = np.concatenate([np.log(c["rw_cal"] / c["re_cal"]) for c in cases])
    b_vox_ols_raw = float(np.polyfit(X_all, Y_raw, 1)[0])
    b_vox_ols_cal = float(np.polyfit(X_all, Y_cal, 1)[0])
    b_vox_dem_cal, a_vox_dem_cal = deming_slope(X_all, Y_cal)

    # Compare inhale HU prediction RMSE: M0 (no change), M1_raw (old mass cons), M1_cal (trachea-liver mass cons), M3_cal (LOCO calibrated)
    rows = []
    for c in cases:
        oth = [o for o in cases if o is not c]
        # LOCO OLS on calibrated log-rho
        Ao = np.concatenate([np.c_[np.ones(len(o["J"])), np.log(o["J"])] for o in oth])
        yo = np.concatenate([np.log(o["rw_cal"] / o["re_cal"]) for o in oth])
        coef = np.linalg.lstsq(Ao, yo, rcond=None)[0]

        def rmse_hu(pred_hu):
            return round(float(np.sqrt(((pred_hu - c["hu_w"]) ** 2).mean())), 1)

        pred_m0 = c["hu_e"]
        pred_m1_raw = 1000.0 * (c["re_raw"] / c["J"]) - 1000.0
        pred_m1_cal = c["air_i"] + (c["tis_i"] - c["air_i"]) * (c["re_cal"] / c["J"])
        pred_m3_cal = c["air_i"] + (c["tis_i"] - c["air_i"]) * (c["re_cal"] * np.exp(coef[0] + coef[1] * np.log(c["J"])))

        # Calibrated apparent mass ratio (inhale_rho * J / exhale_rho)
        cal_mass_ratio = float((c["rw_cal"] * c["J"]).mean() / c["re_cal"].mean())
        rows.append(dict(
            case=c["case"],
            hu_air_exp=round(c["air_e"], 1), hu_air_insp=round(c["air_i"], 1),
            hu_tis_exp=round(c["tis_e"], 1), hu_tis_insp=round(c["tis_i"], 1),
            raw_mass_ratio=c["vj"]["mass_ratio_lung_insp_over_exp"],
            cal_mass_ratio=round(cal_mass_ratio, 3),
            rmse_HU=dict(
                M0_none=rmse_hu(pred_m0),
                M1_raw_mass_cons=rmse_hu(pred_m1_raw),
                M1_cal_mass_cons=rmse_hu(pred_m1_cal),
                M3_cal_loco=rmse_hu(pred_m3_cal),
            ),
        ))

    med = {k: round(float(np.median([r["rmse_HU"][k] for r in rows])), 1) for k in rows[0]["rmse_HU"]}
    res = dict(
        cases=len(rows),
        slopes_theoretical_minus_1=dict(
            voxel_ols_raw=round(b_vox_ols_raw, 3),
            voxel_ols_calibrated=round(b_vox_ols_cal, 3),
            voxel_deming_calibrated=round(b_vox_dem_cal, 3),
            lobe_ols_calibrated_clean=round(b_lobe_ols, 3),
            lobe_deming_calibrated_clean=round(b_lobe_dem, 3),
        ),
        median_rmse_HU=med,
        dvf_anomalies_flagged=anomalies,
        per_case=rows,
        seconds=round(time.time() - t0, 1),
    )
    json.dump(res, open(out_prefix + ".json", "w"), indent=1)
    return res


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "results/density_calibrated"
    res = run_all(out)
    print(json.dumps({k: v for k, v in res.items() if k != "per_case"}, indent=1))
