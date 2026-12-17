"""Do skin and lung-volume measures taken from the 4DCT track the tumor range? TCIA 4D-Lung baseline sessions, 19 patients with usable tumor contours.

Usage: python scripts/tumor_range_vs_skin_lung.py BASELINE_DIR        writes results/tumor_range_4dlung.json and results/tumor_range_4dlung.png
BASELINE_DIR holds <patient>_<id>/<study>/CT_<series>/*.dcm (only the slice positions of one series per patient are read).
Inputs: results/skin_volume_4dlung.json (scripts/skin_volume_test.py, per-phase fields), results/fourdlung_summary.json and results/fourdlung/*.json (scripts/fourdlung_batch.py: tumor and lung contours of the clinic's baseline session),
results/skin_volume_4dlung/feat_<patient>_<k>.npz (scripts/skin_volume_extract_4dlung.py).

Plan, written before any predictor was compared with the tumor range. The range table alone had been read earlier (SI median 4.5 mm); patient 112 is left out because its tumor contours are copies of each other (range 0.0).
Outcome y: peak-to-peak range of the tumor centroid along z (SI) over the 10 phases, mm. Secondary outcome: largest distance between two phase centroids (3D, mm).
Patients: S19 = the 19 with usable contours. S16 = S19 without 106, 117 and 118, whose lung base lies within 5 mm of the scan end (diaphragm measure and lowest lung point not valid).
Predictors, each the peak-to-peak (max minus min) over the 10 phases of a per-phase series measured on the 4DCT (reference phase = smallest lung volume):
  A  lung volume (mL), segmentation of this repository
  B  volume swept by the front skin (mL): band +-80 mm around the lung centroid, whole front down to the scan end
  C  mean shift of the lung base over the columns near the diaphragm (mm; S16)
  E  mean outward motion of the front skin (mm), mean over the valid pixels
  Sensitivity: B2 = B above the lowest lung point only (less dependence on how far the scan reaches into the abdomen); A as a percent of the lung volume at the reference phase.
  Location D: lowest lung point at the reference phase minus the mean z of the tumor centroid, mm (tumor above the base is positive; S16).
  Exploratory: tumor volume (mean of the smallest and largest phase volume, mL).
Primary comparisons, 3: Spearman correlation of y with A (S19), B (S19) and C (S16). All other correlations are exploratory; no correction for multiplicity; the number of correlations computed is in the output.
Prediction, leave one patient out: M0 = mean of the other patients (the median of the others is also reported); linear fits (intercept and slope) on D; A; B; C; E; and each driver together with D. Predictions are floored at 0.
Score: mean absolute error (mm) and the paired difference of absolute errors against M0 (negative = better than M0) with a bootstrap interval over patients. Models with C or D use S16; A, B, E, M0 are scored on S19 and on S16.
Permutation p: 10,000 permutations, |statistic|, (count + 1) / (N + 1). Bootstrap: 2,000 resamples of patients, percentile interval. Seed 0.
"""
import sys, os, re, glob, json, numpy as np, pydicom
from scipy.stats import rankdata

ROOT = sys.argv[1]; F4 = "results/skin_volume_4dlung"; SV = json.load(open(F4 + ".json"))["per_case"]
SUM = {r["patient"].split("_")[0]: r for r in json.load(open("results/fourdlung_summary.json"))}
rng = np.random.default_rng(0); NCORR = [0]
ALL = sorted(SV); S19 = [c for c in ALL if c != "112"]; S16 = [c for c in S19 if SV[c]["diaphragm_measure_valid"]]


def ptp(x):
    x = np.array([np.nan if v is None else v for v in x], float); return float(np.nanmax(x) - np.nanmin(x))


def z_top(pid, ref_k):
    """Patient z (mm) of the most superior slice of the reference phase series, from the DICOM headers; the slice count and spacing are checked against the feature file."""
    f = np.load(f"{F4}/feat_{pid}_{ref_k}.npz"); nz = int(f["shape"][0]); dz = float(f["sp"][0])
    for sd in glob.glob(os.path.join(ROOT, f"{pid}_*", "*", "CT_*")):
        fs = sorted(glob.glob(os.path.join(sd, "*.dcm")))
        m = re.search(r"([0-9.]+)%", str(pydicom.dcmread(fs[0], stop_before_pixels=True).get("SeriesDescription", "")))
        if not m or abs(float(m.group(1)) - 10.0 * ref_k) > 1e-6: continue
        H = [pydicom.dcmread(x, stop_before_pixels=True).ImagePositionPatient for x in fs]; z = np.sort([float(h[2]) for h in H])
        assert len(z) == nz and np.allclose(np.diff(z), dz, atol=0.05), (pid, len(z), nz, np.unique(np.round(np.diff(z), 3)), dz)
        return float(z[-1]), float(H[0][0]), f                                                                                         # top slice z, x of the first array column (LPS, identity direction cosines as asserted in the extraction)
    raise FileNotFoundError(pid)


def corr(a, b, nperm=10000, nboot=2000):
    """Pearson and Spearman with permutation p and bootstrap interval."""
    a, b = np.asarray(a, float), np.asarray(b, float); n = len(a); NCORR[0] += 1; ra, rb = rankdata(a), rankdata(b); r = float(np.corrcoef(a, b)[0, 1]); rho = float(np.corrcoef(ra, rb)[0, 1]); cr = crho = 0
    for _ in range(nperm):
        p = rng.permutation(n); cr += abs(np.corrcoef(a, b[p])[0, 1]) >= abs(r) - 1e-12; crho += abs(np.corrcoef(ra, rb[p])[0, 1]) >= abs(rho) - 1e-12
    br, brho = [], []
    for _ in range(nboot):
        i = rng.integers(0, n, n)
        if a[i].std() > 0 and b[i].std() > 0: br.append(np.corrcoef(a[i], b[i])[0, 1]); brho.append(np.corrcoef(rankdata(a[i]), rankdata(b[i]))[0, 1])
    q = lambda v: [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]
    return dict(n=n, spearman=round(rho, 3), spearman_perm_p=round((crho + 1) / (nperm + 1), 4), spearman_boot95=q(brho), pearson=round(r, 3), pearson_perm_p=round((cr + 1) / (nperm + 1), 4), pearson_boot95=q(br))


def loo(X, y, kind):
    n = len(y); pred = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i
        if kind == "mean": pred[i] = y[tr].mean()
        elif kind == "median": pred[i] = np.median(y[tr])
        else: b = np.linalg.lstsq(np.c_[np.ones(tr.sum()), X[tr]], y[tr], rcond=None)[0]; pred[i] = max(0.0, float(np.r_[1.0, X[i]] @ b))
    return pred


def score(pred, y, base_err):
    e = np.abs(pred - y); d = e - base_err; n = len(y); bs = [d[rng.integers(0, n, n)].mean() for _ in range(2000)]
    return dict(mae_mm=round(float(e.mean()), 3), mean_difference_to_M0_mm=round(float(d.mean()), 3), difference_boot95=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)], patients_better_than_M0=int((d < 0).sum()), n=n)


# ---------------------------------------------------------------- per-patient table
T = {}
for c in ALL:
    s = SV[c]; ref = s["reference_phase_index_in_file"]; top, x0, f = z_top(c, ref); sess = json.load(open(glob.glob(f"results/fourdlung/{c}_*.json")[0])); tum = sess["Tumor"]
    zt = float(np.mean([v[2] for v in tum["centroid_by_phase"].values()])); z_arr = top - zt; zlow = s["lowest_lung_point_z_mm"]; front = np.array(s["front_skin_swept_volume_by_phase_mL"]); ab = np.array(s["front_skin_swept_volume_below_lowest_lung_point_by_phase_mL"]); V = s["lung_volume_by_phase_mL"]
    T[c] = dict(y_si_mm=SUM[c]["tumor_range_xyz"][2], y_3d_mm=SUM[c]["tumor_max_pair_mm"], y_ap_mm=SUM[c]["tumor_range_xyz"][1], A_lung_volume_range_mL=ptp(V), A_percent_of_reference=100.0 * ptp(V) / float(min(V)), B_front_skin_swept_volume_range_mL=ptp(front), B2_above_lowest_lung_point_mL=ptp(front - ab),
                C_diaphragm_shift_range_mm=ptp(s["diaphragm_mean_base_shift_by_phase_mm"]), E_front_skin_motion_range_mm=ptp(s["mean_front_skin_motion_by_phase_mm"]), D_tumor_above_lowest_lung_point_mm=zlow - z_arr, tumor_volume_mL=float(np.mean(SUM[c]["tumor_vol_ml"])),
                z_top_patient_mm=top, x0_patient_mm=x0, tumor_x_patient_mm=float(np.mean([v[0] for v in tum["centroid_by_phase"].values()])), tumor_z_patient_mm=zt, lowest_lung_point_z_mm=zlow, lung_base_margin_to_scan_end_mm=s["lung_base_margin_to_scan_end_mm"], in_S16=c in S16)
    print(c, {k: round(v, 2) if isinstance(v, float) else v for k, v in T[c].items()}, flush=True)

# ---------------------------------------------------------------- checks of the inputs (not tests)
chk = {}
for c in ALL:       # z mapping: lung centroid z of the reference phase, own segmentation against the clinic's lung contours (patients whose lung contours exist on all 10 phases)
    sess = json.load(open(glob.glob(f"results/fourdlung/{c}_*.json")[0]))
    if "RLung" in sess and "LLung" in sess and sess["RLung"]["phases_present"] == 10 and sess["LLung"]["phases_present"] == 10:
        ref = SV[c]["reference_phase_index_in_file"]; ph = str(int(10 * ref)); r_, l_ = sess["RLung"], sess["LLung"]; vr, vl = r_["volume_by_phase"][ph], l_["volume_by_phase"][ph]
        zc = (vr * r_["centroid_by_phase"][ph][2] + vl * l_["centroid_by_phase"][ph][2]) / (vr + vl); cen = float(np.load(f"{F4}/feat_{c}_{ref}.npz")["lung_centroid"][0]); own = T[c]["z_top_patient_mm"] - cen
        xcc = (vr * r_["centroid_by_phase"][ph][0] + vl * l_["centroid_by_phase"][ph][0]) / (vr + vl) - T[c]["x0_patient_mm"]; xown = float(np.load(f"{F4}/feat_{c}_{ref}.npz")["lung_centroid"][2])         # x of the lung centroid, in array mm
        chk[c] = dict(lung_centroid_z_contours_mm=round(zc, 1), lung_centroid_z_own_segmentation_mm=round(own, 1), difference_mm=round(own - zc, 1), lung_centroid_x_contours_mm=round(xcc, 1), lung_centroid_x_own_segmentation_mm=round(xown, 1), x_difference_mm=round(xown - xcc, 1),
                      lung_volume_swing_contours_mL=SUM[c]["lung_vol_swing_ml"], lung_volume_range_own_mL=round(T[c]["A_lung_volume_range_mL"], 0))
print("input checks", json.dumps(chk, indent=1))

# ---------------------------------------------------------------- correlations
def col(cs, k): return np.array([T[c][k] for c in cs], float)


res = dict(plan="see the docstring of scripts/tumor_range_vs_skin_lung.py", S19=S19, S16=S16, per_patient=T, input_checks=chk, correlations={})
y19, y16 = col(S19, "y_si_mm"), col(S16, "y_si_mm"); CR = res["correlations"]
for name, cs, tag in (("A_lung_volume_range_mL", S19, "primary"), ("B_front_skin_swept_volume_range_mL", S19, "primary"), ("C_diaphragm_shift_range_mm", S16, "primary")):
    CR[f"{name}__vs_y_si__{'S19' if cs is S19 else 'S16'}"] = dict(kind=tag, **corr(col(cs, name), col(cs, "y_si_mm")))
for name in ("A_lung_volume_range_mL", "B_front_skin_swept_volume_range_mL"):
    CR[f"{name}__vs_y_si__S16"] = dict(kind="exploratory", **corr(col(S16, name), y16))
for name in ("A_percent_of_reference", "B2_above_lowest_lung_point_mL", "E_front_skin_motion_range_mm", "tumor_volume_mL"):
    CR[f"{name}__vs_y_si__S19"] = dict(kind="exploratory", **corr(col(S19, name), y19))
for name in ("E_front_skin_motion_range_mm", "D_tumor_above_lowest_lung_point_mm", "B2_above_lowest_lung_point_mL"):
    CR[f"{name}__vs_y_si__S16"] = dict(kind="exploratory", **corr(col(S16, name), y16))
for name, cs in (("A_lung_volume_range_mL", S19), ("B_front_skin_swept_volume_range_mL", S19), ("C_diaphragm_shift_range_mm", S16)):
    CR[f"{name}__vs_y_3d__{'S19' if cs is S19 else 'S16'}"] = dict(kind="exploratory", **corr(col(cs, name), col(cs, "y_3d_mm")))
CR["B_front_skin_swept_volume_range_mL__vs_A_lung_volume_range_mL__S19"] = dict(kind="relation of predictors", **corr(col(S19, "B_front_skin_swept_volume_range_mL"), col(S19, "A_lung_volume_range_mL")))
CR["C_diaphragm_shift_range_mm__vs_A_lung_volume_range_mL__S16"] = dict(kind="relation of predictors", **corr(col(S16, "C_diaphragm_shift_range_mm"), col(S16, "A_lung_volume_range_mL")))
CR["D_tumor_above_lowest_lung_point_mm__vs_C_diaphragm_shift_range_mm__S16"] = dict(kind="relation of predictors", **corr(col(S16, "D_tumor_above_lowest_lung_point_mm"), col(S16, "C_diaphragm_shift_range_mm")))
res["number_of_correlations_computed"] = NCORR[0]
for k, v in CR.items(): print(k, {a: b for a, b in v.items() if a != "kind"}, flush=True)

# ---------------------------------------------------------------- leave-one-patient-out prediction
def X_of(cs, names): return np.stack([col(cs, n) for n in names], 1)


MODELS = {"A": ["A_lung_volume_range_mL"], "B": ["B_front_skin_swept_volume_range_mL"], "E": ["E_front_skin_motion_range_mm"], "C": ["C_diaphragm_shift_range_mm"], "D": ["D_tumor_above_lowest_lung_point_mm"], "A+D": ["A_lung_volume_range_mL", "D_tumor_above_lowest_lung_point_mm"],
          "B+D": ["B_front_skin_swept_volume_range_mL", "D_tumor_above_lowest_lung_point_mm"], "E+D": ["E_front_skin_motion_range_mm", "D_tumor_above_lowest_lung_point_mm"], "C+D": ["C_diaphragm_shift_range_mm", "D_tumor_above_lowest_lung_point_mm"]}
LOO = {}
for tag, cs in (("S19", S19), ("S16", S16)):
    y = col(cs, "y_si_mm"); p0 = loo(None, y, "mean"); e0 = np.abs(p0 - y); pm = loo(None, y, "median"); out = dict(n=len(y), y_mean_mm=round(float(y.mean()), 2), y_median_mm=round(float(np.median(y)), 2), M0_mean_of_others=dict(mae_mm=round(float(e0.mean()), 3)), median_of_others=score(pm, y, e0))
    for m, names in MODELS.items():
        if tag == "S19" and ("C" in m or "D" in m): continue
        out[m] = score(loo(X_of(cs, names), y, "ols"), y, e0)
    LOO[tag] = out
res["leave_one_patient_out"] = LOO
for tag in LOO:
    print(tag, "n", LOO[tag]["n"], "mean y", LOO[tag]["y_mean_mm"], "median y", LOO[tag]["y_median_mm"], "M0 MAE", LOO[tag]["M0_mean_of_others"]["mae_mm"], flush=True)
    for m in ("median_of_others", "A", "B", "E", "C", "D", "A+D", "B+D", "E+D", "C+D"):
        if m in LOO[tag]: print("  ", m, LOO[tag][m], flush=True)
ratio = col(S16, "y_si_mm") / col(S16, "C_diaphragm_shift_range_mm"); res["tumor_range_over_diaphragm_shift_S16"] = dict(median=round(float(np.median(ratio)), 2), q25=round(float(np.percentile(ratio, 25)), 2), q75=round(float(np.percentile(ratio, 75)), 2), min=round(float(ratio.min()), 2), max=round(float(ratio.max()), 2))
print("tumor SI range / diaphragm shift range, S16:", res["tumor_range_over_diaphragm_shift_S16"])
from scipy.stats import norm
res["approximate_power_of_a_two_sided_0.05_test_when_the_true_correlation_is_0.5_fisher_z"] = {str(n): round(float(norm.cdf(np.arctanh(0.5) * np.sqrt(n - 3) - 1.96) + norm.cdf(-np.arctanh(0.5) * np.sqrt(n - 3) - 1.96)), 2) for n in (16, 19)}      # normal approximation, not a simulation
print(res["approximate_power_of_a_two_sided_0.05_test_when_the_true_correlation_is_0.5_fisher_z"])
res["outcome_distribution_S19_mm"] = dict(median=round(float(np.median(y19)), 2), q25=round(float(np.percentile(y19, 25)), 2), q75=round(float(np.percentile(y19, 75)), 2), min=round(float(y19.min()), 2), max=round(float(y19.max()), 2), n_at_or_above_5=int((y19 >= 5).sum()), n_at_or_above_10=int((y19 >= 10).sum()))

# ---------------------------------------------------------------- exploratory, added after the results above were seen (not in the plan in the docstring); appended after all earlier random draws so that those results do not change
EX = dict(note="added after the planned results were seen; exploratory")


def drop_one(a, b, cs):
    """Spearman correlation with each single patient left out: smallest and largest value and the patient responsible."""
    a, b = np.asarray(a, float), np.asarray(b, float); v = []
    for i in range(len(cs)): k = np.arange(len(cs)) != i; v.append(float(np.corrcoef(rankdata(a[k]), rankdata(b[k]))[0, 1]))
    return dict(min=round(min(v), 3), patient_at_min=cs[int(np.argmin(v))], max=round(max(v), 3), patient_at_max=cs[int(np.argmax(v))])


EX["spearman_with_one_patient_left_out"] = {"A__S19": drop_one(col(S19, "A_lung_volume_range_mL"), y19, S19), "B__S19": drop_one(col(S19, "B_front_skin_swept_volume_range_mL"), y19, S19), "C__S16": drop_one(col(S16, "C_diaphragm_shift_range_mm"), y16, S16)}


def base_shift(c, side):
    """Peak-to-peak over the 10 phases of the mean shift (mm) of the lung base over the columns used by skin_volume_test.diaphragm(), restricted to one side of the lung midline ('left' = higher x, 'right', or 'both')."""
    s = SV[c]; ref = s["reference_phase_index_in_file"]; fs = [np.load(f"{F4}/feat_{c}_{k}.npz") for k in range(10)]; dx = float(fs[0]["sp"][2]); zb = np.stack([f["zb"] for f in fs]).astype(float); rl = np.stack([f["run_len"] for f in fs]).astype(float)
    assert zb.shape[1:] == tuple(fs[0]["shape"][1:]); xc = float(np.mean([f["lung_centroid"][2] for f in fs])); xmm = np.arange(zb.shape[2]) * dx; z5 = zb[ref]; near = (z5 >= s["lowest_lung_point_z_mm"] - 100.0) & (rl[ref] >= 50.0)
    sel = np.ones_like(near) if side == "both" else ((xmm[None, :] > xc) if side == "left" else (xmm[None, :] < xc)); out = []
    for j in range(10):
        dz_ = zb[j] - z5; m = near & sel & np.isfinite(dz_) & (rl[j] >= 50.0) & (np.abs(dz_) <= 30.0); out.append(float(np.mean(dz_[m])) if m.any() else np.nan)
    return ptp(out), xc


side_rows = {}; maxdiff = 0.0
for c in S16:
    Cb, xc = base_shift(c, "both"); Cl, _ = base_shift(c, "left"); Cr, _ = base_shift(c, "right"); maxdiff = max(maxdiff, abs(Cb - T[c]["C_diaphragm_shift_range_mm"]))
    xt = T[c]["tumor_x_patient_mm"] - T[c]["x0_patient_mm"]; left = xt > xc; side_rows[c] = dict(tumor_side="left" if left else "right", tumor_offset_from_lung_midline_mm=round(xt - xc, 1), C_ipsilateral_mm=Cl if left else Cr, C_contralateral_mm=Cr if left else Cl, C_both_recomputed_mm=Cb)
    T[c].update(side_rows[c])
EX["reproduction_of_C_max_abs_difference_mm"] = round(maxdiff, 3)
EX["ipsilateral"] = dict(per_patient=side_rows, tumors_within_30_mm_of_the_lung_midline=[c for c in S16 if abs(side_rows[c]["tumor_offset_from_lung_midline_mm"]) < 30.0],
                         C_ipsilateral__vs_y_si__S16=corr(col(S16, "C_ipsilateral_mm"), y16), C_contralateral__vs_y_si__S16=corr(col(S16, "C_contralateral_mm"), y16))
y = y16; e0 = np.abs(loo(None, y, "mean") - y); XI = X_of(S16, ["C_ipsilateral_mm"]); XID = X_of(S16, ["C_ipsilateral_mm", "D_tumor_above_lowest_lung_point_mm"])
EX["ipsilateral"]["loo_C_ipsilateral"] = score(loo(XI, y, "ols"), y, e0); EX["ipsilateral"]["loo_C_ipsilateral+D"] = score(loo(XID, y, "ols"), y, e0)
EX["tumor_range_over_ipsilateral_shift"] = dict(median=round(float(np.median(y / col(S16, "C_ipsilateral_mm"))), 2))
EX["spearman_with_one_patient_left_out"]["C_ipsilateral__S16"] = drop_one(col(S16, "C_ipsilateral_mm"), y16, S16)
res["exploratory"] = EX; res["number_of_correlations_added_by_the_exploratory_block"] = NCORR[0] - res["number_of_correlations_computed"]
print("EXPLORATORY", json.dumps(EX, indent=1)[:6000], flush=True)
json.dump(res, open("results/tumor_range_4dlung.json", "w"), indent=1)

# ---------------------------------------------------------------- figure of measured numbers
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 4, figsize=(19, 8.6)); ax = ax.ravel()
for a, (name, xl, key) in zip(ax[:5], (("A_lung_volume_range_mL", "lung volume range (mL)", "A"), ("B_front_skin_swept_volume_range_mL", "front skin swept volume range (mL)", "B"), ("C_diaphragm_shift_range_mm", "lung base shift range (mm)", "C"),
                                       ("E_front_skin_motion_range_mm", "mean front skin motion range (mm)", "E"), ("D_tumor_above_lowest_lung_point_mm", "tumor above the lowest lung point (mm)", "D"))):
    for c in S19:
        x = T[c][name]; yv = T[c]["y_si_mm"]
        if name.startswith(("C_", "D_")) and c not in S16: continue
        a.scatter([x], [yv], s=26, facecolors="#333" if T[c]["in_S16"] else "none", edgecolors="#333", linewidths=0.9); a.annotate(c, (x, yv), fontsize=7, xytext=(3, 2), textcoords="offset points")
    cs = S19 if not name.startswith(("C_", "D_")) else S16; k_ = f"{name}__vs_y_si__{'S19' if cs is S19 else 'S16'}"; r_ = CR.get(k_)
    a.set_xlabel(xl); a.set_ylabel("tumor SI range (mm)"); a.set_title(f"{key}: Spearman {r_['spearman']:+.2f} (n={r_['n']})" if r_ else key, fontsize=10)
a = ax[5]                                                                                                                       # exploratory panel: base shift on the tumor's own side
for c in S16: a.scatter([T[c]["C_ipsilateral_mm"]], [T[c]["y_si_mm"]], s=26, color="#333"); a.annotate(c, (T[c]["C_ipsilateral_mm"], T[c]["y_si_mm"]), fontsize=7, xytext=(3, 2), textcoords="offset points")
ri = EX["ipsilateral"]["C_ipsilateral__vs_y_si__S16"]; a.set_xlabel("lung base shift range, tumor side (mm)"); a.set_ylabel("tumor SI range (mm)"); a.set_title(f"exploratory: Spearman {ri['spearman']:+.2f} (n={ri['n']})", fontsize=10)
order = ["median_of_others", "A", "B", "E", "C", "D", "A+D", "B+D", "E+D", "C+D"]; vals = [LOO["S16"][m]["mae_mm"] for m in order]; a = ax[6]
a.bar(range(len(order)), vals, color="#888"); a.axhline(LOO["S16"]["M0_mean_of_others"]["mae_mm"], color="#333", lw=0.8, label=f"predict the mean of the other patients ({LOO['S16']['M0_mean_of_others']['mae_mm']:.2f} mm)"); a.set_ylim(0, 3.3); a.legend(frameon=False, fontsize=8, loc="upper left")
a.set_xticks(range(len(order))); a.set_xticklabels(["median" if m == "median_of_others" else m for m in order], fontsize=8); a.set_ylabel("leave-one-patient-out mean absolute error (mm)"); a.set_title(f"prediction of the SI range, {LOO['S16']['n']} patients", fontsize=10)
ax[7].axis("off")
for a in ax[:7]: a.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.005, "Open circles: 106, 117, 118 (lung base within 5 mm of the scan end), left out of C and D and of the prediction models that use them. Patient 112 is not shown (tumor contours are copies of each other).", fontsize=7)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig("results/tumor_range_4dlung.png", dpi=110)
