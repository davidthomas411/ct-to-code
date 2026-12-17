"""Does the tumor motion that the image tracker finds depend on the method? Checks of scripts/tumor_track_4dlung.py against a second method, against its own settings, against the gold markers and against the lung volume curve.

Usage: python -I scripts/tumor_track_check_4dlung.py        writes results/tumor_track_check_4dlung.json and results/tumor_track_check_4dlung.png
Inputs: results/tumor_roi_4dlung/*.json (clinic contour centroids by phase), results/tumor_track_4dlung (T1, translation tracker), results/tumor_track_variants_4dlung/{tight,loose,ref0} (T1 with the template margins halved and doubled, and with phase 0 as the reference phase), results/tumor_track2_ref0_4dlung (T2a0, T2a with phase 0 as the reference phase),
results/tumor_track2_4dlung and results/tumor_track2b_4dlung (T2a and T2b, B-spline deformable registration in two settings), results/fourdlung (marker contours), results/skin_volume_4dlung[_repeat].json (lung volume by phase), results/rtstruct_provenance_4dlung.json.
T2b exists for 17 sessions and T2a0 for 30 (the runs were stopped); every comparison with them uses those sessions only.

Plan, written after the second tracker had been run on the baseline sessions of patients 109 and 110 to get the code working (T1 range / T2a range SI: 109 11.5 / 12.1 mm, 110 7.9 / 8.4 mm; the settings of T2a were fixed after that and were not changed), before any other result of
T2a or T2b or of the template variants was read:
Question: does the tumor motion that the first tracker finds depend on the method?
Methods: contour (the clinic's tumor centroid by phase; sessions with contours on all 10 phases), T1, T1 tight, T1 loose, T2a, T2b. Reference phase: the one of the first tracker; displacements and positions are relative to it.
1. Agreement of the SI range (peak-to-peak over the 10 phases) between methods, over the sessions where both have a result: Spearman and Pearson correlation, median, 90th percentile and largest absolute difference, number of sessions with a difference above 1, 2 and 3 mm.
   Pairs: T1 with T2a (the one that matters), T1 with tight, T1 with loose, T2a with T2b, T1 with T2b, contour with T1. The spread between settings of one method (T1 variants, T2a against T2b) is the scale against which the T1-T2a difference is read.
2. Sessions where T1 and T2a differ by more than 2 mm in the SI range are listed and are viewed in the images (scripts/tumor_track_view_4dlung.py).
3. Gold markers, the 7 baseline patients that have them: SI position by phase relative to the reference phase, mean over the markers contoured on all 10 phases; for each method the RMS difference of the tumor SI trajectory to it, over the 10 phases after subtracting each trajectory's mean (a first version of this line took the 9 phases other than the reference and no mean; it
   was changed before any result with phase 0 as the reference was used, because trajectories with different reference phases cannot be compared that way), and the difference of the SI range. The tumor and the markers are not the same object (the markers are in or near the tumor and the node).
4. The sessions whose contours are copies (largest centroid range below 0.1 mm on all axes) against the other sessions: range by method.
5. Lung volume: Pearson r between the tracked SI trajectory and the lung volume curve of the session over the 10 phases (lung volume from the skin test, available for every session), per method; a tumor moves down as the lungs fill, so r is expected to be negative.
6. T2 registration quality: share of registrations whose smallest Jacobian determinant is at or below 0 inside the tumor and inside the metric mask.
7. (added before any aggregated result was read) Trajectory agreement: RMS difference of the SI trajectories of two methods over the 10 phases after subtracting each one's mean (so that a different reference phase does not matter); and smoothness: RMS residual of the SI
   trajectory from a fit of the mean and the first two harmonics of the breathing cycle (5 parameters for 10 phases), per method; a tracker that adds phase-to-phase noise has a larger residual if the real motion is smooth.
Amendment, made after scripts/rtstruct_provenance_4dlung.py had shown that in the copy sessions the tumor contour of phase 0 differs from the one shared by phases 10 to 90 (the contour was drawn on phase 0 and copied to the other nine), and before any result with phase 0
as the reference was read: the first tracker takes 50 percent as the reference phase in the 74 of 80 sessions whose lungs are not contoured on all phases, so in a copy session its template and metric mask come from a contour that is right on phase 0 and not on phase 50.
T1_ref0 and T2a0 are the two trackers with phase 0 as the reference phase (the drawn phase in every copy session). Items 1 to 6 are repeated for them, and the agreement of T1 with T1_ref0 and of T2a with T2a0 shows what the reference phase changes.
8. (added before any aggregated result was read) Setting dependence: sessions where the SI range of the translation tracker differs by more than 2 mm between its four settings (T1, T1_tight, T1_loose, T1_ref0) are listed with all values; and the mean absolute final
   correlation per session for the translation tracker with the reference phase as before and with phase 0 (a template taken from a contour that is right on the reference phase should register better).
9. (added after the aggregated agreement tables were read) The spread (largest minus smallest) of the SI range over the five variants that exist for every session (T1, T1_tight, T1_loose, T1_ref0, T2a).
No threshold of success is set; the numbers are reported. The earlier analysis is repeated with T2a in place of T1 by scripts/repeat_prediction_4dlung.py with TRACK_DIR; what changes there is read there.
"""
import os, glob, json, numpy as np
from scipy.stats import rankdata

ROI = "results/tumor_roi_4dlung"; DIRS = dict(T1="results/tumor_track_4dlung", T1_tight="results/tumor_track_variants_4dlung/tight", T1_loose="results/tumor_track_variants_4dlung/loose", T1_ref0="results/tumor_track_variants_4dlung/ref0", T2a="results/tumor_track2_4dlung", T2a0="results/tumor_track2_ref0_4dlung", T2b="results/tumor_track2b_4dlung")
METHODS = ("contour", "T1", "T1_tight", "T1_loose", "T1_ref0", "T2a", "T2a0", "T2b")
SVB = json.load(open("results/skin_volume_4dlung.json"))["per_case"]; SVR = json.load(open("results/skin_volume_4dlung_repeat.json"))["per_case"]; PROV = json.load(open("results/rtstruct_provenance_4dlung.json")) if os.path.exists("results/rtstruct_provenance_4dlung.json") else {}
SUMB = {r["patient"].split("_")[0]: r for r in json.load(open("results/fourdlung_summary.json"))}


def traj(path_dir, b, ph):
    f = f"{path_dir}/{b}.json"
    if not os.path.exists(f): return None
    j = json.load(open(f))
    if j.get("error") is not None or len(j.get("phases", {})) != 10: return None
    return np.array([j["phases"][str(p)]["displacement_mm"] for p in ph], float), j


def agree(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = np.abs(a - b)
    return dict(n=len(a), spearman=round(float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]), 3), pearson=round(float(np.corrcoef(a, b)[0, 1]), 3), median_abs_diff=round(float(np.median(d)), 2), p90_abs_diff=round(float(np.percentile(d, 90)), 2), max_abs_diff=round(float(d.max()), 2),
                sessions_above_1mm=int((d > 1).sum()), sessions_above_2mm=int((d > 2).sum()), sessions_above_3mm=int((d > 3).sum()), mean_signed_diff_first_minus_second=round(float((a - b).mean()), 2))


S = {}; metas = sorted(glob.glob(f"{ROI}/*.json"))
for f in metas:
    meta = json.load(open(f)); b = os.path.basename(f)[:-5]
    if meta.get("error") is not None: continue
    pid = b.split("_")[0]; s8 = b.split("_")[-1]; ph = meta["phases"]; ref = meta["reference_phase"]; cl = meta["clinic_tumor_centroid_by_phase"]; role = (PROV.get(f"{pid}_{s8}") or {}).get("role", "repeat")      # the session_dir of the crop files is the staging folder, so the role comes from the provenance file
    C = np.array([cl[str(p)] for p in ph], float) if all(cl.get(str(p)) for p in ph) else None; copy = bool(C is not None and np.ptp(C, axis=0).max() < 0.1)
    r = dict(pid=pid, s8=s8, role=role, phases=ph, ref=ref, copy=copy, tr={}, jac={})
    if C is not None: r["tr"]["contour"] = C - C[ph.index(ref)]
    for name, d in DIRS.items():
        x = traj(d, b, ph)
        if x is not None:
            r["tr"][name] = x[0]
            if name.startswith("T2"): r["jac"][name] = [(v["jacobian_min_in_tumor"], v["jacobian_min_in_metric_mask"], abs(v["correlation"])) for pp, v in x[1]["phases"].items() if v.get("correlation") is not None]
            r.setdefault("corr", {})[name] = [abs(v["correlation"]) for v in x[1]["phases"].values() if v.get("correlation") is not None]
            if name == "T1": r["corr_T1"] = r["corr"]["T1"]
    sv = SVB.get(pid) if role == "baseline" else SVR.get(f"{pid}_{s8}")
    if sv is not None: V = dict(zip([int(round(p)) for p in sv["phase_percent_by_index"]], sv["lung_volume_by_phase_mL"])); r["V"] = np.array([V[p] for p in ph], float) if all(p in V for p in ph) else None
    pr = PROV.get(f"{pid}_{s8}")
    if pr: r["prov"] = dict(identical=pr["tumor_contour_identical_on_all_phases"], distinct=pr["tumor_distinct_contours"], n_structures=len(pr["structures_present_in_any_file"]))
    S[b] = r
RES = dict(sessions=len(S), copy_sessions=int(sum(r["copy"] for r in S.values())))
si = lambda r, m: float(np.ptp(r["tr"][m][:, 2])); both = lambda m1, m2: [b for b, r in S.items() if m1 in r["tr"] and m2 in r["tr"]]
# 1. agreement of the SI range
RES["agreement_si_range"] = {}
for m1, m2 in (("T1", "T2a"), ("T1", "T1_tight"), ("T1", "T1_loose"), ("T2a", "T2b"), ("T1", "T2b"), ("contour", "T1"), ("contour", "T2a"), ("T1", "T1_ref0"), ("T2a", "T2a0"), ("T1_ref0", "T2a0"), ("contour", "T1_ref0")):
    bs = both(m1, m2)
    if len(bs) >= 5: RES["agreement_si_range"][f"{m1}_vs_{m2}"] = agree([si(S[b], m1) for b in bs], [si(S[b], m2) for b in bs])
RES["agreement_si_range_copy_sessions_only"] = {}
for m1, m2 in (("T1", "T1_ref0"), ("T2a", "T2a0"), ("T1", "T2a"), ("T1_ref0", "T2a0")):
    bs = [b for b in both(m1, m2) if S[b]["copy"]]
    if len(bs) >= 5: RES["agreement_si_range_copy_sessions_only"][f"{m1}_vs_{m2}"] = agree([si(S[b], m1) for b in bs], [si(S[b], m2) for b in bs])
RES["agreement_si_range_moving_contours_only"] = {}
for m1, m2 in (("contour", "T1"), ("contour", "T2a"), ("T1", "T2a"), ("T1", "T1_ref0"), ("T2a", "T2a0")):
    bs = [b for b in both(m1, m2) if not S[b]["copy"]]
    if len(bs) >= 5: RES["agreement_si_range_moving_contours_only"][f"{m1}_vs_{m2}"] = agree([si(S[b], m1) for b in bs], [si(S[b], m2) for b in bs])
# 7. trajectory agreement and smoothness (SI)
def cen(z): return z - z.mean()


def traj_rms(m1, m2, sel=None):
    bs = [b for b in both(m1, m2) if sel is None or sel(S[b])]
    if len(bs) < 5: return None
    d = np.array([float(np.sqrt(np.mean((cen(S[b]["tr"][m1][:, 2]) - cen(S[b]["tr"][m2][:, 2])) ** 2))) for b in bs]); return dict(n=len(bs), median_rms_mm=round(float(np.median(d)), 2), p90_rms_mm=round(float(np.percentile(d, 90)), 2), max_rms_mm=round(float(d.max()), 2))


RES["si_trajectory_rms_difference"] = {f"{m1}_vs_{m2}": traj_rms(m1, m2) for m1, m2 in (("T1", "T2a"), ("T1", "T1_tight"), ("T1", "T1_loose"), ("T2a", "T2b"), ("T1", "T1_ref0"), ("T2a", "T2a0"), ("T1_ref0", "T2a0"), ("contour", "T1"), ("contour", "T2a"))}
RES["si_trajectory_rms_difference_copy_sessions"] = {f"{m1}_vs_{m2}": traj_rms(m1, m2, lambda r: r["copy"]) for m1, m2 in (("T1", "T2a"), ("T1", "T1_ref0"), ("T2a", "T2a0"), ("T1_ref0", "T2a0"))}


def harmonic_residual(r, m):
    th = 2 * np.pi * np.array(r["phases"], float) / 100.0; X = np.c_[np.ones(10), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)]; y = r["tr"][m][:, 2]; res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.sqrt(np.mean(res ** 2)))


RES["si_trajectory_residual_from_two_harmonics"] = {}
for m in METHODS:
    v = [harmonic_residual(r, m) for r in S.values() if m in r["tr"] and (m != "contour" or not r["copy"])]
    if v: RES["si_trajectory_residual_from_two_harmonics"][m] = dict(n=len(v), median_rms_mm=round(float(np.median(v)), 3), p90_rms_mm=round(float(np.percentile(v, 90)), 3))
# 8. setting dependence of the translation tracker and template quality
sets = ("T1", "T1_tight", "T1_loose", "T1_ref0"); RES["translation_tracker_setting_dependent_sessions"] = []
for b, r in S.items():
    if all(m in r["tr"] for m in sets):
        v = {m: round(si(r, m), 2) for m in sets}
        if max(v.values()) - min(v.values()) > 2: RES["translation_tracker_setting_dependent_sessions"].append(dict(session=b, copy=r["copy"], **v, T2a=(round(si(r, "T2a"), 2) if "T2a" in r["tr"] else None), mean_abs_corr_T1=round(float(np.mean(r["corr"]["T1"])), 2), mean_abs_corr_T1_ref0=round(float(np.mean(r["corr"]["T1_ref0"])), 2)))
RES["translation_tracker_mean_abs_correlation_by_reference_phase"] = {}
for tag, sel in (("copy_sessions", lambda r: r["copy"]), ("other_sessions", lambda r: not r["copy"])):
    bs = [b for b, r in S.items() if sel(r) and "T1" in r["corr"] and "T1_ref0" in r["corr"]]
    if bs: RES["translation_tracker_mean_abs_correlation_by_reference_phase"][tag] = dict(n=len(bs), median_T1=round(float(np.median([np.mean(S[b]["corr"]["T1"]) for b in bs])), 3), median_T1_ref0=round(float(np.median([np.mean(S[b]["corr"]["T1_ref0"]) for b in bs])), 3),
                                                                                        sessions_ref0_higher=int(sum(np.mean(S[b]["corr"]["T1_ref0"]) > np.mean(S[b]["corr"]["T1"]) for b in bs)))
# 9. (added after the aggregated agreement tables were read) spread of the SI range over the five variants that exist for every session: T1, T1_tight, T1_loose, T1_ref0, T2a
VAR5 = ("T1", "T1_tight", "T1_loose", "T1_ref0", "T2a"); sp5 = {b: (max(si(r, m) for m in VAR5) - min(si(r, m) for m in VAR5), float(np.median([si(r, m) for m in VAR5]))) for b, r in S.items() if all(m in r["tr"] for m in VAR5)}
RES["si_range_spread_over_five_variants"] = dict(n=len(sp5), median_spread_mm=round(float(np.median([v[0] for v in sp5.values()])), 2), p90_spread_mm=round(float(np.percentile([v[0] for v in sp5.values()], 90)), 2), sessions_with_spread_above_1mm=int(sum(v[0] > 1 for v in sp5.values())), sessions_with_spread_above_2mm=int(sum(v[0] > 2 for v in sp5.values())),
                                                 sessions_with_spread_above_2mm_list=[dict(session=b, spread_mm=round(v[0], 2), median_mm=round(v[1], 2)) for b, v in sp5.items() if v[0] > 2],
                                                 copy_sessions=dict(n=int(sum(S[b]["copy"] for b in sp5)), median_spread_mm=round(float(np.median([sp5[b][0] for b in sp5 if S[b]["copy"]])), 2), max_spread_mm=round(float(max(sp5[b][0] for b in sp5 if S[b]["copy"])), 2)),
                                                 median_spread_as_share_of_median_range=round(float(np.median([v[0] / max(v[1], 1e-9) for v in sp5.values() if v[1] >= 2])), 3))
# 2. sessions where T1 and T2a differ by more than 2 mm
RES["T1_T2a_differ_more_than_2mm"] = [dict(session=b, role=S[b]["role"], copy=S[b]["copy"], contour=(round(si(S[b], "contour"), 2) if "contour" in S[b]["tr"] else None), T1=round(si(S[b], "T1"), 2), T2a=round(si(S[b], "T2a"), 2), T2b=(round(si(S[b], "T2b"), 2) if "T2b" in S[b]["tr"] else None),
                                       T1_tight=round(si(S[b], "T1_tight"), 2) if "T1_tight" in S[b]["tr"] else None, T1_loose=round(si(S[b], "T1_loose"), 2) if "T1_loose" in S[b]["tr"] else None) for b in both("T1", "T2a") if abs(si(S[b], "T1") - si(S[b], "T2a")) > 2]
# 3. gold markers
MK = {}
for b, r in S.items():
    if r["role"] != "baseline" or r["pid"] not in SUMB or not SUMB[r["pid"]].get("markers_si_range"): continue
    j = json.load(open(glob.glob(f"results/fourdlung/{r['pid']}_*_{r['s8']}.json")[0])); ms = []
    for n in ("MarkerA", "MarkerB", "MarkerC", "MarkerD"):
        m = j.get(n)
        if m and m["phases_present"] == 10: z = np.array([m["centroid_by_phase"][str(p)][2] for p in r["phases"]], float); ms.append(z - z[r["phases"].index(r["ref"])])
    if not ms: continue
    mz = np.mean(ms, 0); row = dict(markers_used=len(ms), marker_si_range=round(float(np.ptp(mz)), 2))
    for m in METHODS:
        if m in r["tr"]:
            z = r["tr"][m][:, 2]; row[m] = dict(si_range=round(float(np.ptp(z)), 2), rms_to_marker_trajectory=round(float(np.sqrt(np.mean((cen(z) - cen(mz)) ** 2))), 2), range_error=round(float(np.ptp(z) - np.ptp(mz)), 2))
    MK[r["pid"]] = row
RES["gold_markers_baseline"] = MK
if MK:
    RES["gold_markers_summary"] = {m: dict(patients=len([k for k in MK if m in MK[k]]), mean_rms_to_marker_trajectory=round(float(np.mean([MK[k][m]["rms_to_marker_trajectory"] for k in MK if m in MK[k]])), 2), mean_abs_range_error=round(float(np.mean([abs(MK[k][m]["range_error"]) for k in MK if m in MK[k]])), 2))
                                   for m in METHODS if any(m in MK[k] for k in MK)}
# 4. copy sessions against the others
RES["by_contour_type"] = {}
for tag, sel in (("copy_sessions", [b for b, r in S.items() if r["copy"]]), ("moving_contour_sessions", [b for b, r in S.items() if not r["copy"] and "contour" in r["tr"]])):
    RES["by_contour_type"][tag] = dict(n=len(sel), median_si_range_mm={m: round(float(np.median([si(S[b], m) for b in sel if m in S[b]["tr"]])), 2) for m in METHODS if any(m in S[b]["tr"] for b in sel)})
RES["copy_sessions_table"] = [dict(session=b, T1=round(si(r, "T1"), 2), T1_ref0=round(si(r, "T1_ref0"), 2) if "T1_ref0" in r["tr"] else None, T2a=round(si(r, "T2a"), 2) if "T2a" in r["tr"] else None, T2a0=round(si(r, "T2a0"), 2) if "T2a0" in r["tr"] else None, identical_contour_data=(r.get("prov") or {}).get("identical"), structures_in_file=(r.get("prov") or {}).get("n_structures")) for b, r in S.items() if r["copy"] and "T1" in r["tr"]]
# 5. lung volume
RES["correlation_with_lung_volume_curve"] = {}
for m in METHODS:
    rr = []
    for b, r in S.items():
        if m in r["tr"] and r.get("V") is not None and (m != "contour" or not r["copy"]) and np.ptp(r["tr"][m][:, 2]) > 1e-6 and np.ptp(r["V"]) > 0: rr.append(float(np.corrcoef(r["tr"][m][:, 2], r["V"])[0, 1]))
    if rr: RES["correlation_with_lung_volume_curve"][m] = dict(n=len(rr), median_r=round(float(np.median(rr)), 3), q25=round(float(np.percentile(rr, 25)), 3), q75=round(float(np.percentile(rr, 75)), 3), sessions_with_r_above_minus_0_5=int(sum(v > -0.5 for v in rr)), sessions_with_r_above_0=int(sum(v > 0 for v in rr)))
    rr2 = [float(np.corrcoef(r["tr"][m][:, 2], r["V"])[0, 1]) for b, r in S.items() if m in r["tr"] and r.get("V") is not None and (m != "contour" or not r["copy"]) and np.ptp(r["tr"][m][:, 2]) >= 2.0 and np.ptp(r["V"]) > 0]      # added after a partial look: only sessions whose SI range is at least 2 mm (for a tumor that hardly moves r is noise)
    if rr2: RES["correlation_with_lung_volume_curve_si_range_at_least_2mm"] = RES.get("correlation_with_lung_volume_curve_si_range_at_least_2mm", {}); RES["correlation_with_lung_volume_curve_si_range_at_least_2mm"][m] = dict(n=len(rr2), median_r=round(float(np.median(rr2)), 3), q25=round(float(np.percentile(rr2, 25)), 3), q75=round(float(np.percentile(rr2, 75)), 3), sessions_with_r_above_minus_0_5=int(sum(v > -0.5 for v in rr2)), sessions_with_r_above_0=int(sum(v > 0 for v in rr2)))
# 6. T2 registration quality
RES["t2_registration_quality"] = {}
for m in ("T2a", "T2a0", "T2b"):
    J = [x for r in S.values() for x in r["jac"].get(m, [])]
    if J: RES["t2_registration_quality"][m] = dict(registrations=len(J), jacobian_min_in_tumor_at_or_below_0=int(sum(x[0] <= 0 for x in J)), jacobian_min_in_metric_mask_at_or_below_0=int(sum(x[1] <= 0 for x in J)), median_correlation_in_tumor_mask_plus_4mm=round(float(np.median([x[2] for x in J])), 3), lowest_correlation=round(float(min(x[2] for x in J)), 3))
c1 = [x for r in S.values() for x in r.get("corr_T1", [])]; RES["t1_registration_quality"] = dict(registrations=len(c1), median_correlation=round(float(np.median(c1)), 3), lowest_correlation=round(float(min(c1)), 3))
json.dump(RES, open("results/tumor_track_check_4dlung.json", "w"), indent=1)
for k, v in RES.items(): print(k, json.dumps(v, default=str)[:2500], flush=True)

# figure (measured numbers only)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 3, figsize=(17, 10.4)); ax = ax.ravel()


def scat(a, m1, m2, xl, yl, title):
    bs = both(m1, m2)
    for tag, c in ((False, "#333"), (True, "#c33")):
        s_ = [b for b in bs if S[b]["copy"] == tag]; a.scatter([si(S[b], m1) for b in s_], [si(S[b], m2) for b in s_], s=22, color=c, label=("sessions with copied contours" if tag else "other sessions") + f" ({len(s_)})")
    lim = max([si(S[b], m1) for b in bs] + [si(S[b], m2) for b in bs] + [1]) * 1.05; a.plot([0, lim], [0, lim], color="#999", lw=0.8); a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(title, fontsize=10); a.legend(frameon=False, fontsize=8, loc="upper left")
    for b in bs:
        if abs(si(S[b], m1) - si(S[b], m2)) > 2: a.annotate(S[b]["pid"], (si(S[b], m1), si(S[b], m2)), fontsize=7, xytext=(3, 2), textcoords="offset points")


if both("T1", "T2a"): scat(ax[0], "T1", "T2a", "tumor SI range, translation tracker T1 (mm)", "tumor SI range, deformable tracker T2a (mm)", "two methods, reference phase as before")
if both("T1_ref0", "T2a0"): scat(ax[1], "T1_ref0", "T2a0", "tumor SI range, translation tracker, reference phase 0% (mm)", "tumor SI range, deformable tracker, reference phase 0% (mm)", "two methods, reference phase 0%")
if both("T1", "T1_ref0"): scat(ax[2], "T1", "T1_ref0", "translation tracker, reference phase as before (mm)", "translation tracker, reference phase 0% (mm)", "what the reference phase changes (translation tracker)")
a = ax[3]; pairs = [p_ for p_ in (("T1", "T2a"), ("T1", "T1_tight"), ("T1", "T1_loose"), ("T2a", "T2b"), ("T1", "T1_ref0"), ("T2a", "T2a0"), ("T1_ref0", "T2a0")) if both(*p_)]; data = [[si(S[b], m1) - si(S[b], m2) for b in both(m1, m2)] for m1, m2 in pairs]
if pairs:
    a.boxplot(data, tick_labels=[f"{m1}\n- {m2}\nn {len(d_)}" for (m1, m2), d_ in zip(pairs, data)], showfliers=True, flierprops=dict(markersize=3), medianprops=dict(color="#333")); a.axhline(0, color="#999", lw=0.8); a.set_ylim(-3, 3)
    for i_, d_ in enumerate(data):
        k_ = int(sum(abs(v) > 3 for v in d_))
        if k_: a.annotate(f"{k_} off scale", (i_ + 1, 2.7), ha="center", fontsize=6.5)
    a.set_ylabel("difference of SI range (mm); points beyond 3 mm are off scale"); a.tick_params(axis="x", labelsize=7); a.set_title("differences between methods and between settings", fontsize=10)
a = ax[4]
if MK:
    ms_ = [m for m in ("contour", "T1", "T1_ref0", "T2a", "T2a0") if any(m in MK[p] for p in MK)]; ps = sorted(MK); xs = np.arange(len(ps)); w = 0.8 / len(ms_); cols = dict(contour="#bbb", T1="#333", T1_ref0="#777", T2a="#3a6fff", T2a0="#9db8ff")
    for i, m in enumerate(ms_): a.bar(xs + (i - (len(ms_) - 1) / 2) * w, [MK[p][m]["rms_to_marker_trajectory"] if m in MK[p] else np.nan for p in ps], w, color=cols[m], label=m)
    a.set_xticks(xs); a.set_xticklabels(ps); a.set_ylabel("RMS difference to the marker SI trajectory (mm)"); a.set_xlabel("baseline patient"); a.legend(frameon=False, fontsize=8); a.set_title("against the gold markers (SI position by phase)", fontsize=10)
a = ax[5]; cv = RES["correlation_with_lung_volume_curve"]; ms_ = [m for m in ("contour", "T1", "T1_ref0", "T2a", "T2a0") if m in cv]
if ms_:
    dat = []
    for m in ms_:
        rr = [float(np.corrcoef(r["tr"][m][:, 2], r["V"])[0, 1]) for r in S.values() if m in r["tr"] and r.get("V") is not None and (m != "contour" or not r["copy"]) and np.ptp(r["tr"][m][:, 2]) > 1e-6 and np.ptp(r["V"]) > 0]; dat.append(rr)
    a.boxplot(dat, tick_labels=[f"{m}\nn {len(d_)}" for m, d_ in zip(ms_, dat)], showfliers=True, flierprops=dict(markersize=3), medianprops=dict(color="#333")); a.axhline(0, color="#999", lw=0.8); a.set_ylabel("r of tumor SI position with lung volume, over the 10 phases"); a.set_title("tracked SI trajectory against the lung volume curve", fontsize=10)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("results/tumor_track_check_4dlung.png", dpi=110); print("wrote results/tumor_track_check_4dlung.json and .png")
