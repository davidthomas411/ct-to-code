"""Does the skin move as a function of lung volume and breathing type? Test on the DIR-Lab 4DCT (10 cases x 10 phases), after Tsoli, Mahmood and Black (2014).

Usage: python scripts/skin_volume_extract.py        (once; per-phase skin and volume measurements)
       python scripts/skin_volume_test.py           writes results/skin_volume.json and results/skin_volume.png
Reference phase T50 (end expiration); k = 0..9 is phase T00..T90; k = 1..4 is the exhaling branch, k = 6..9 the inhaling branch. dV = lung volume (CT-native segmentation) minus its value at T50 (mL).
Skin: the anterior skin surface seen from the front, y (mm), on the (z, x) grid inside a band of +-W mm around the lung centroid (the 256 x 256 cases are cut by the field of view at the sides, so only the front is used).
  dy(z, x; k) = y(T50) - y(k): outward (anterior) skin motion in mm. dVa(k) = integral of dy over the band (mL), the volume swept by the front skin.
Tests (per case unless stated):
  T1  proxy: dVa against dV, slope through the origin and R2 over the 9 non-reference phases; single slope for all cases, leave one case out: error of dV from dVa.
      Where the field of view covers the whole body (cases 6 to 10): the change of the whole body mask against dV.
  T2  shape: dy = a(z, x) dV per pixel, a fitted on 8 phases and used on the 9th (leave one phase out); R2 over pixels and phases, against a uniform shift per phase (in sample), against a mean map of the other patients.
  T3  type: lower fraction of dVa (below 50 mm above the lowest lung point of T50) and the height of the skin volume change, against the diaphragm fraction of dV (volume swept by the lung base, columns near the diaphragm) from the CT;
      mL of lower skin volume change per mL of diaphragm volume.
"""
import sys, os, json, numpy as np
R = os.environ.get("SV_DIR", "results/skin_volume"); W = 80.0; LOW = 50.0; CASES = os.environ["SV_IDS"].split(",") if os.environ.get("SV_IDS") else list(range(1, 11)); SV_OUT = os.environ.get("SV_OUT", "results/skin_volume"); EXH, INH = [1, 2, 3, 4], [6, 7, 8, 9]; K9 = [k for k in range(10) if k != 5]
rng = np.random.default_rng(0)


def load_case(c):
    F = [np.load(f"{R}/feat_{c}_{k}.npz") for k in range(10)]; sp = F[0]["sp"]; V = np.array([float(f["vol_lung_L"] + f["vol_lung_R"]) for f in F])
    ref = int(np.argmin(V)) if os.environ.get("SV_REF") == "argmin" else 5; shift = 5 - ref; F = [F[(i - shift) % 10] for i in range(10)]      # phases rolled so that the reference (end expiration) is index 5
    V = np.array([float(f["vol_lung_L"] + f["vol_lung_R"]) for f in F]); body = np.array([float(f["vol_body"]) for f in F]); ph = [float(f["phase_percent"]) if "phase_percent" in f.files else None for f in F]      # phase label of each rolled index (4D-Lung files only)
    ya = np.stack([f["hy_ant"] for f in F]).astype(float); yp = np.stack([f["hy_post"] for f in F]).astype(float); zb = np.stack([f["zb"] for f in F]).astype(float); rl = np.stack([f["run_len"] for f in F]).astype(float)
    dz, dy_, dx = sp; nz, nx = ya.shape[1:]; xmm = np.arange(nx) * dx; xc = float(np.mean([f["lung_centroid"][2] for f in F])); sel = np.abs(xmm - xc) <= W
    zmm = np.arange(nz) * dz; zlows = [float(np.nanpercentile(zb[k][rl[k] >= 50.0], 99)) for k in range(10)]; zlow = zlows[5]; v = zlow - zmm                                   # height above the lowest lung point at T50 (mm)
    A = ya[:, :, sel]; valid = np.isfinite(A).all(0); dyv = np.where(valid[None], A[5][None] - A, np.nan); Pp = yp[:, :, sel]; validp = np.isfinite(Pp).all(0); dyp = np.where(validp[None], Pp - Pp[5][None], np.nan)
    return dict(c=c, ref=ref, sp=sp, bodyx=[float(np.mean([f["body_x"][0] for f in F])), float(np.mean([f["body_x"][1] for f in F]))], nx=nx, V=V, dV=V - V[5], body=body, dBody=body - body[5], dy=dyv, dyp=dyp, valid=valid, validp=validp, xrel=(xmm - xc)[sel], zmm=zmm, v=v, zb=zb, zlow=zlow, dx=dx, dz=dz, dyy=dy_, rl=rl, zlows=zlows, phase_pct=ph)


def vol(dy, d, region=None):
    """mL swept by a (k, z, x) displacement map (mm), optionally restricted to a boolean over z."""
    m = np.nan_to_num(dy);
    if region is not None: m = m * region[None, :, None]
    return m.sum((1, 2)) * d["dx"] * d["dz"] / 1000.0


def through_origin(x, y):
    s = float((x * y).sum() / (x * x).sum()); r2 = 1 - float(((y - s * x) ** 2).sum() / (y ** 2).sum()); return s, r2


def diaphragm(d):
    """Volume swept by the lung base between T50 and phase k (mL): columns whose lung run is at least 50 mm long and whose T50 base lies within 100 mm of the lowest base, base shift at most 30 mm (larger shifts are segmentation errors)."""
    z5 = d["zb"][5]; near = (z5 >= d["zlow"] - 100.0) & (d["rl"][5] >= 50.0); out = np.zeros(10); dzm = np.full(10, np.nan)
    for k in range(10):
        dz_ = d["zb"][k] - z5; m = near & np.isfinite(dz_) & (d["rl"][k] >= 50.0) & (np.abs(dz_) <= 30.0); out[k] = float(np.sum(dz_[m]) * d["dx"] * d["dyy"] / 1000.0)
        if m.any(): dzm[k] = float(np.mean(dz_[m]))                                                                          # mean shift of the lung base over the columns used (mm, inferior positive), per phase
    m0 = near & np.isfinite(d["zb"][0] - z5) & (d["rl"][0] >= 50.0) & (np.abs(d["zb"][0] - z5) <= 30.0)
    return out, float(np.mean((d["zb"][0] - z5)[m0])), dzm


def corr(a, b):
    a, b = np.asarray(a), np.asarray(b); r = float(np.corrcoef(a, b)[0, 1]); ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); rho = float(np.corrcoef(ra, rb)[0, 1])
    perm = np.array([abs(np.corrcoef(a, rng.permutation(b))[0, 1]) for _ in range(10000)]); p = float((perm >= abs(r)).mean())
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(a), len(a))
        if a[i].std() > 0 and b[i].std() > 0: bs.append(np.corrcoef(a[i], b[i])[0, 1])
    return dict(pearson=round(r, 3), spearman=round(rho, 3), perm_p=round(p, 4), boot95=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)])


D = {c: load_case(c) for c in CASES}; res = dict(settings=dict(band_half_width_mm=W, lower_region_mm_above_lowest_lung_point=LOW), per_case={})
# ---------------------------------------------------------------- per case measures
for c, d in D.items():
    dV = d["dV"]; dVa = vol(d["dy"], d); dVp = vol(d["dyp"], d); lower = (d["v"] <= LOW); dVa_lo = vol(d["dy"], d, lower); dVa_up = vol(d["dy"], d, ~lower)
    dVa_ab = vol(d["dy"], d, d["v"] < 0.0); dia, dia_amp, dia_dz = diaphragm(d); d.update(dVa_ab=dVa_ab, dVa=dVa, dVa_lo=dVa_lo, dVa_up=dVa_up, dVp=dVp, dia=dia, dia_dz=dia_dz)
    nz_ = d["zmm"].size; margin = float((nz_ - 1) * d["dz"] - max(d["zlows"])); d["base_margin"] = margin; d["dia_valid"] = margin >= 5.0
    s_a, r2_a = through_origin(dV[K9], dVa[K9]); s_b, r2_b = through_origin(dV[K9], d["dBody"][K9]); s_p, r2_p = through_origin(dV[K9], dVp[K9])
    f_dia, r2_dia = through_origin(dV[K9], dia[K9]); s_lo, _ = through_origin(dVa[K9], dVa_lo[K9])
    # height of the skin volume change: volume weighted mean height of the (positive) slope map in the common range
    yy = d["dy"][K9]; a = np.nansum(yy * dV[K9][:, None, None], 0) / np.sum(dV[K9] ** 2); vv = np.broadcast_to(d["v"][:, None], a.shape); ok = np.isfinite(a) & (vv >= -20) & (vv <= 200); ap = np.where(a > 0, a, 0.0); h = float((ap[ok] * vv[ok]).sum() / ap[ok].sum())
    d.update(type_lo=s_lo, f_dia=f_dia, h_mean=h, slope_a=s_a)
    res["per_case"][c] = dict(lung_volume_T50_mL=round(float(d["V"][5])), lung_volume_range_mL=round(float(d["V"].max() - d["V"].min())), dV_T00_mL=round(float(dV[0]), 1), dVa_T00_mL=round(float(dVa[0]), 1), slope_dVa_per_dV=round(s_a, 3), r2_dVa=round(r2_a, 3),
                              slope_dBody_per_dV=round(s_b, 3), r2_dBody=round(r2_b, 3), slope_dVposterior_per_dV=round(s_p, 3), diaphragm_fraction=round(f_dia, 3), r2_diaphragm=round(r2_dia, 3), diaphragm_dz_T00_mm=round(dia_amp, 2),
                              lower_fraction_of_front_skin_volume=round(s_lo, 3), abdomen_fraction_of_front_skin_volume=round(through_origin(dVa[K9], dVa_ab[K9])[0], 3), front_skin_volume_below_lowest_lung_point_mL_T00=round(float(dVa_ab[0]), 1), height_of_skin_volume_change_mm=round(h, 1), lung_base_margin_to_scan_end_mm=round(margin, 1), diaphragm_measure_valid=bool(d["dia_valid"]), front_valid_pixels=int(d["valid"].sum()), full_field_of_view=bool(d["bodyx"][0] > 2 * d["dx"] and d["bodyx"][1] < (d["nx"] - 3) * d["dx"]), reference_phase_index_in_file=d["ref"],
                              phase_percent_by_index=d["phase_pct"], lung_volume_by_phase_mL=[round(float(x), 1) for x in d["V"]], front_skin_swept_volume_by_phase_mL=[round(float(x), 1) for x in dVa], front_skin_swept_volume_below_lowest_lung_point_by_phase_mL=[round(float(x), 1) for x in dVa_ab],
                              mean_front_skin_motion_by_phase_mm=[round(float(np.nanmean(d["dy"][k])), 3) for k in range(10)], diaphragm_swept_volume_by_phase_mL=[round(float(x), 1) for x in dia], diaphragm_mean_base_shift_by_phase_mm=[None if np.isnan(x) else round(float(x), 2) for x in dia_dz], lowest_lung_point_z_mm=round(float(d["zlow"]), 1))
    print(c, {k: v for k, v in res["per_case"][c].items() if not isinstance(v, list)}, flush=True)
# ---------------------------------------------------------------- T1 proxy
sl = np.array([res["per_case"][c]["slope_dVa_per_dV"] for c in CASES]); pred_err = []; rng_dV = []
for c in CASES:
    others = [o for o in CASES if o != c]; s = float(np.mean([res["per_case"][o]["slope_dVa_per_dV"] for o in others])); d = D[c]
    est = d["dVa"][K9] / s; pred_err.append(float(np.sqrt(np.mean((est - d["dV"][K9]) ** 2)))); rng_dV.append(float(d["dV"].max() - d["dV"].min()))
res["T1_proxy"] = dict(slope_median=round(float(np.median(sl)), 3), slope_min=round(float(sl.min()), 3), slope_max=round(float(sl.max()), 3), slope_cv=round(float(sl.std() / sl.mean()), 3), r2_median=round(float(np.median([res["per_case"][c]["r2_dVa"] for c in CASES])), 3),
                       loo_rmse_dV_from_front_skin_mL=[round(e, 1) for e in pred_err], loo_rmse_median_mL=round(float(np.median(pred_err)), 1), dV_range_median_mL=round(float(np.median(rng_dV)), 1),
                       loo_rmse_as_percent_of_range_median=round(float(np.median(np.array(pred_err) / np.array(rng_dV)) * 100), 1),
                       whole_body_mask_slope_cases_with_full_field_of_view={str(c): res["per_case"][c]["slope_dBody_per_dV"] for c in CASES if res["per_case"][c]["full_field_of_view"]}, whole_body_mask_slope_other_cases={str(c): res["per_case"][c]["slope_dBody_per_dV"] for c in CASES if not res["per_case"][c]["full_field_of_view"]})
cal = []
for c in CASES:
    d = D[c]; x = d["dVa"][K9]; y = d["dV"][K9]; e = []
    for i in range(9):
        tr = [j for j in range(9) if j != i]; sl_ = (x[tr] * y[tr]).sum() / (x[tr] ** 2).sum(); e.append(sl_ * x[i] - y[i])
    cal.append(float(np.sqrt(np.mean(np.square(e)))))
res["T1_proxy"]["within_patient_calibrated_rmse_dV_mL"] = [round(e, 1) for e in cal]; res["T1_proxy"]["within_patient_calibrated_rmse_median_mL"] = round(float(np.median(cal)), 1)
res["T1_proxy"]["within_patient_calibrated_rmse_as_percent_of_range_median"] = round(float(np.median(np.array(cal) / np.array(rng_dV)) * 100), 1)
# ---------------------------------------------------------------- T2 shape
def lopo(d, dV):
    """Leave one phase out: per pixel slope fitted on 8 phases, used on the 9th. Returns SSE, SST over pixels and phases, plus SSE of a uniform shift per phase (in sample)."""
    Y = d["dy"][K9]; m = d["valid"]; x = dV[K9]; sse = sst = 0.0; sse_u = 0.0
    for i in range(9):
        tr = [j for j in range(9) if j != i]; a = np.nansum(Y[tr] * x[tr][:, None, None], 0) / np.sum(x[tr] ** 2); pred = a * x[i]; e = (Y[i] - pred)[m]; sse += float((e ** 2).sum()); sst += float((Y[i][m] ** 2).sum())
        u = np.nanmean(Y[i][m]); sse_u += float(((Y[i][m] - u) ** 2).sum())
    return sse, sst, sse_u


T2 = {}
for c in CASES:
    d = D[c]; sse, sst, sse_u = lopo(d, d["dV"]); d["r2_lopo"] = 1 - sse / sst; d["r2_uniform"] = 1 - sse_u / sst
    # curvature and hysteresis: residual of the through-origin volume model, by branch (mean over valid pixels, mm) and its size against the largest skin motion
    Y = d["dy"]; a = np.nansum(Y[K9] * d["dV"][K9][:, None, None], 0) / np.sum(d["dV"][K9] ** 2); resid = np.array([np.nanmean(Y[k] - a * d["dV"][k]) for k in range(10)]); peak = float(np.nanmean(Y[0]))
    d["hyst_mm"] = float(np.mean(resid[EXH]) - np.mean(resid[INH])); d["peak_mm"] = peak
    T2[c] = dict(r2_leave_one_phase_out=round(d["r2_lopo"], 3), r2_uniform_shift_per_phase=round(d["r2_uniform"], 3), mean_skin_motion_T00_mm=round(peak, 2), exhale_minus_inhale_branch_residual_mm=round(d["hyst_mm"], 2))
res["T2_shape"] = dict(per_case=T2, r2_lopo_median=round(float(np.median([D[c]["r2_lopo"] for c in CASES])), 3), r2_uniform_median=round(float(np.median([D[c]["r2_uniform"] for c in CASES])), 3))
# population map: common bins (10 mm in x, 10 mm in height above the lowest lung point)
ub = np.arange(-W, W + 1e-6, 10.0); vb = np.arange(-120, 201, 10.0); nb = (len(ub) - 1, len(vb) - 1)


def bin_map(d, arr):
    """Mean of a (z, x) map in the common bins; NaN where fewer than 3 valid pixels."""
    out = np.full(nb, np.nan); X, V_ = np.meshgrid(d["xrel"], d["v"]); ok = np.isfinite(arr)
    iu = np.digitize(X, ub) - 1; iv = np.digitize(V_, vb) - 1
    for i in range(nb[0]):
        for j in range(nb[1]):
            m = ok & (iu == i) & (iv == j)
            if m.sum() >= 3: out[i, j] = arr[m].mean()
    return out


MAPS = {}; BIN_DY = {}
for c in CASES:
    d = D[c]; a = np.nansum(d["dy"][K9] * d["dV"][K9][:, None, None], 0) / np.sum(d["dV"][K9] ** 2); a[~d["valid"]] = np.nan; MAPS[c] = bin_map(d, a) * 1000.0         # mm per litre
    BIN_DY[c] = np.stack([bin_map(d, d["dy"][k]) for k in range(10)])
sse = sst = sse_o = 0.0; per = {}
for c in CASES:
    d = D[c]; M = np.nanmean(np.stack([MAPS[o] for o in CASES if o != c]), 0); ok = np.isfinite(M) & np.isfinite(MAPS[c]); e = e_o = t = 0.0
    for k in K9:
        y = BIN_DY[c][k][ok]; e += float(((y - M[ok] * d["dV"][k] / 1000.0) ** 2).sum()); e_o += float(((y - MAPS[c][ok] * d["dV"][k] / 1000.0) ** 2).sum()); t += float((y ** 2).sum())
    per[c] = dict(r2_other_patients_mean_map=round(1 - e / t, 3), r2_own_map=round(1 - e_o / t, 3)); sse += e; sst += t; sse_o += e_o
res["T2_shape"]["bin_level"] = dict(note="R2 on 10 mm bins (pixel noise averaged out); other patients' mean map x own lung volume change, against own map (in sample)", per_case=per,
                                     r2_other_patients_median=round(float(np.median([per[c]["r2_other_patients_mean_map"] for c in CASES])), 3), r2_own_map_median=round(float(np.median([per[c]["r2_own_map"] for c in CASES])), 3))
# ---------------------------------------------------------------- T3 type
f_dia = np.array([D[c]["f_dia"] for c in CASES]); t_lo = np.array([D[c]["type_lo"] for c in CASES]); hm = np.array([D[c]["h_mean"] for c in CASES]); vm = np.array([D[c]["dia_valid"] for c in CASES]); slopes = np.array([D[c]["slope_a"] for c in CASES]); ab = np.array([res["per_case"][c]["abdomen_fraction_of_front_skin_volume"] for c in CASES])
res["T3_type"] = dict(diaphragm_fraction=[round(float(x), 3) for x in f_dia], lower_fraction_front_skin=[round(float(x), 3) for x in t_lo], height_of_skin_change_mm=[round(float(x), 1) for x in hm],
                      valid_cases_for_diaphragm=[c for c, v in zip(CASES, vm) if v], n_valid=int(vm.sum()), corr_lower_fraction_vs_diaphragm_fraction=corr(t_lo[vm], f_dia[vm]), corr_height_vs_diaphragm_fraction=corr(hm[vm], f_dia[vm]),
                      corr_front_skin_slope_vs_diaphragm_fraction=corr(slopes[vm], f_dia[vm]), abdomen_fraction_of_front_skin=[round(float(x), 3) for x in ab], corr_abdomen_fraction_vs_diaphragm_fraction=corr(ab[vm], f_dia[vm]), corr_front_skin_slope_vs_lower_fraction=corr(slopes, t_lo))
sl_lo = [];
for c in CASES:
    d = D[c]; s, r2 = through_origin(d["dia"][K9], d["dVa_lo"][K9]); sl_lo.append(round(s, 3))
res["T3_type"]["lower_front_skin_mL_per_mL_diaphragm_by_case"] = sl_lo; res["T3_type"]["lower_front_skin_mL_per_mL_diaphragm_median"] = round(float(np.median([x for x in sl_lo if x is not None])), 3)
up = [through_origin((D[c]["dV"] - D[c]["dia"])[K9], D[c]["dVa_up"][K9])[0] if D[c]["dia_valid"] else None for c in CASES]; res["T3_type"]["upper_front_skin_mL_per_mL_rib_cage_volume_by_case"] = [None if x is None else round(float(x), 3) for x in up]; res["T3_type"]["upper_front_skin_mL_per_mL_rib_cage_median"] = round(float(np.median([x for x in up if x is not None])), 3)
sens = {}
for lo in (30.0, 80.0):
    tt = []
    for c in CASES:
        d = D[c]; reg = d["v"] <= lo; tt.append(through_origin(d["dVa"][K9], vol(d["dy"], d, reg)[K9])[0])
    sens[f"lower_fraction_split_{int(lo)}_mm"] = [round(float(x), 3) for x in tt]; sens[f"corr_vs_diaphragm_fraction_{int(lo)}_mm"] = corr(np.array(tt)[vm], f_dia[vm])
res["T3_type"]["split_height_sensitivity"] = sens
abm = [through_origin(D[c]["dia"][K9], D[c]["dVa_ab"][K9])[0] if D[c]["dia_valid"] else None for c in CASES]; res["T3_type"]["abdomen_front_skin_mL_per_mL_diaphragm_by_case"] = [None if x is None else round(float(x), 3) for x in abm]; res["T3_type"]["abdomen_front_skin_mL_per_mL_diaphragm_median"] = round(float(np.median([x for x in abm if x is not None])), 3)

# T3b: type from tracked landmarks (DIR-Lab only; independent of the lung-base segmentation): SI motion of the quarter of the 300 landmarks that lie lowest at T50 (inferior positive), per litre of lung volume change; AP motion of the quarter that lies most anterior, per litre
try:
    import dirlab4d_native as DN
    LMK = {}
    for c in CASES:
        p0, p5, _, _ = DN.load_landmarks_300(int(c)); d = D[c]; z5 = p5[:, 0]; low = z5 >= np.percentile(z5, 75); ant = p5[:, 1] <= np.percentile(p5[:, 1], 25)
        si = float(np.mean(p0[low, 0] - p5[low, 0])); ap = float(np.mean(p5[ant, 1] - p0[ant, 1])); LMK[c] = dict(si_lower_mm=round(si, 2), ap_front_mm=round(ap, 2), si_per_L=round(si / (d["dV"][0] / 1000.0), 2), ap_per_L=round(ap / (d["dV"][0] / 1000.0), 2))
        res["per_case"][c].update({"landmark_" + k: v for k, v in LMK[c].items()})
    sil = np.array([LMK[c]["si_per_L"] for c in CASES]); apl = np.array([LMK[c]["ap_per_L"] for c in CASES])
    res["T3_type"]["landmark_type"] = dict(per_case=LMK, corr_si_per_L_vs_front_skin_slope=corr(sil, slopes), corr_si_per_L_vs_lower_fraction=corr(sil, t_lo), corr_si_per_L_vs_skin_height=corr(sil, hm), corr_ap_per_L_vs_front_skin_slope=corr(apl, slopes), corr_ap_per_L_vs_lower_fraction=corr(apl, t_lo),
                                           corr_si_per_L_vs_diaphragm_fraction_valid_cases=corr(sil[vm], f_dia[vm]))
except Exception as e:
    print("landmark type skipped:", e)
# type set to a number: does it organize the maps? leading mode of the 10 population maps
Mst = np.stack([MAPS[c] for c in CASES]); full = np.isfinite(Mst).all(0); Mf = Mst[:, full]; X = Mf - Mf.mean(0); U_, S_, Vt_ = np.linalg.svd(X, full_matrices=False); sc = U_[:, 0] * S_[0]
res["T3_type"]["map_pca_variance_share"] = [round(float(x), 3) for x in (S_ ** 2 / (S_ ** 2).sum())[:4]]; res["T3_type"]["corr_pc1_score_vs_diaphragm_fraction"] = corr(sc[vm], f_dia[vm]); res["T3_type"]["corr_pc1_score_vs_lower_fraction"] = corr(sc, t_lo); res["T3_type"]["corr_pc1_score_vs_front_skin_slope"] = corr(sc, slopes)
# volume of lung explained by the type: does dVa split (lower, upper) track (diaphragm, rib cage) per phase, pooled over cases
VC = [c for c in CASES if D[c]["dia_valid"]]; pool_lo = np.concatenate([D[c]["dVa_lo"][K9] for c in VC]); pool_dia = np.concatenate([D[c]["dia"][K9] for c in VC]); pool_up = np.concatenate([D[c]["dVa_up"][K9] for c in VC]); pool_rc = np.concatenate([(D[c]["dV"] - D[c]["dia"])[K9] for c in VC])
res["T3_type"]["pooled_phase_level"] = dict(corr_lower_front_skin_vs_diaphragm=round(float(np.corrcoef(pool_lo, pool_dia)[0, 1]), 3), corr_upper_front_skin_vs_rib_cage=round(float(np.corrcoef(pool_up, pool_rc)[0, 1]), 3))
json.dump(res, open(SV_OUT + ".json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "per_case"}, indent=1)[:6000])
# ---------------------------------------------------------------- figure of measured numbers
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); cm = plt.get_cmap("tab10")
for c in CASES:
    d = D[c]; ax[0].plot(d["dV"][K9], d["dVa"][K9], "o", ms=3, color=cm(CASES.index(c) % 10), label=f"case {c}")
ax[0].set_xlabel("lung volume change from T50 (mL)"); ax[0].set_ylabel("volume swept by the front skin (mL)"); ax[0].legend(fontsize=5, ncol=3); ax[0].set_title("front skin volume vs lung volume")
cols = [cm(CASES.index(c) % 10) for c in CASES]; vm_ = np.asarray(vm, bool)
for flag, kw in ((True, {}), (False, {"facecolors": "none"})):          # open circles: lung base within 5 mm of the scan end, diaphragm measure not valid, left out of the correlations
    ii = np.nonzero(vm_ == flag)[0]
    if len(ii): ax[1].scatter(f_dia[ii], t_lo[ii], **({"c": [cols[i] for i in ii]} if flag else {"edgecolors": [cols[i] for i in ii], **kw}))
[ax[1].annotate(str(c), (f_dia[i], t_lo[i]), fontsize=7) for i, c in enumerate(CASES)]; ax[1].set_xlabel("diaphragm fraction of lung volume change (CT)"); ax[1].set_ylabel("lower fraction of front skin volume change"); ax[1].set_title("type: skin against diaphragm (open: not valid)")
ax[2].bar([str(c) for c in CASES], [D[c]["r2_lopo"] for c in CASES], color=[cm(CASES.index(c) % 10) for c in CASES]); ax[2].set_ylabel("R2, leave one phase out"); ax[2].set_xlabel("case"); ax[2].set_title("skin shape from lung volume")
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(SV_OUT + ".png", dpi=110)
