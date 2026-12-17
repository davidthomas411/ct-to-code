"""Does the 4DCT of one session predict the 4DCT of a later session of the same patient? TCIA 4D-Lung, patients with more than one 4DCT session.

Usage: python -I scripts/repeat_prediction_4dlung.py BASELINE_DIR REPEAT_DIR [TRACK_DIR] [TAG]        writes results/repeat_prediction_4dlung.json and results/repeat_prediction_4dlung.png
TRACK_DIR: folder of the image tracker's per-session files (default results/tumor_track_4dlung; results/tumor_track2_4dlung holds the deformable tracker's); TAG: suffix of the output file names (default none), so that a run with another tracker does not overwrite the first.
BASELINE_DIR and REPEAT_DIR hold <patient>_<id>/<study>/CT_<series>/*.dcm (only headers are read: study date and time, slice positions).
Inputs: results/skin_volume_4dlung.json and results/skin_volume_4dlung_repeat.json (scripts/skin_volume_test.py), results/skin_volume_4dlung[_repeat]/feat_*.npz (skin_volume_extract_4dlung[_sessions].py),
results/fourdlung/*.json (scripts/fourdlung_batch.py: tumor contours of every session).

Plan, written before any repeat-session tumor or skin result was read (only the download log, the series count of each session and an extraction check on one baseline session had been seen).
Question: how much of a later session's 4DCT does an earlier session of the same patient predict, compared with what the other patients predict, and which part of the information carries it: the breathing amplitude of the
session (the driver) or the response of the tumor to that amplitude.
Sessions: every 4DCT session of the patients that have more than one (the baseline session of results/skin_volume_4dlung.json and the repeat sessions), in order of study date and time. Patients with one session enter only the population
mean. Valid sessions: tumor quantities need contours on all 10 phases and a non-zero range (amended below); lung base quantities (C, Ci, D) need the lung base at least 5 mm from the scan end (diaphragm_measure_valid). The initial session of a patient for a model
is its first session valid for every quantity the model uses; the targets are its later valid sessions.
Quantities per session (peak-to-peak over the 10 phases, as in scripts/tumor_range_vs_skin_lung.py; reference phase = smallest lung volume): y tumor SI range (mm); y3 largest distance between two phase centroids (mm); A lung volume (mL);
B front skin swept volume (mL); B2 the part above the lowest lung point; E mean front skin motion (mm); C mean lung base shift, both lungs (mm); Ci the same on the tumor's side (side from the tumor x against the lung midline);
Cc the other side; D tumor height above the lowest lung point (mm, mean tumor z over the phases); tumor volume (mean of smallest and largest phase volume, mL).
Models for a target session j of patient p (errors in the units of the quantity; predictions of y are floored at 0; every model is scored on its own targets and M0 on the same targets):
  M0  mean over the other patients of each patient's mean over its valid sessions
  M1  the value in the initial session
  M2  mean over all earlier sessions (targets that have at least two earlier sessions)
  M3(g)  y_initial / g_initial x g_target: the response of the initial session with the driver measured in the target session (g_initial floored at 10 percent of the median of g)
  M4(g)  r_pop x g_target, r_pop = median over the other patients of their median y / g
  M5(g)  least squares line of y on g over the sessions of the other patients, evaluated at g_target
  g in {Ci (primary), C, A, B, E}
Score: patient-level mean absolute error over the patient's targets, then the mean over patients; paired difference of the patient-level errors to M0 (negative = better) with a 95 percent bootstrap interval (2,000 resamples of
patients, percentile, a fixed seed per analysis); number of patients better than M0; the pooled mean absolute error over all targets is also given.
Trajectory: u_i = tumor centroid at rolled phase i minus its mean over the 10 phases (x, y, z, mm); phases rolled so that i = 5 is the phase of smallest lung volume. Predictions of the target's u: zero (the tumor does not move),
the mean of the other patients' mean u, the initial session's u, and the initial session's u scaled by y3_target / y3_initial (amplitude of the target known). Error = mean over the 10 phases of the 3D norm of (u_target - prediction);
the SI component alone is also given.
Curves (lung volume change from the reference phase in mL; mean lung base shift of both lungs in mm): the same four predictions, RMS error over the 9 non-reference phases, the scale taken from the peak-to-peak of the curves.
Reproducibility: ICC(1,1) (one-way random effects) and within-patient SD of each quantity over all valid sessions of the patients that have at least 2; interval by resampling patients.
Within-patient association: pooled correlation of y with each driver after subtracting each patient's mean from both; permutation p (10,000, y permuted within patient, |r|) and an interval from resampling patients.
Primary comparisons, 3: P1 M1 against M0 for y; P2 M3(Ci) against M0 for y; P3 trajectory error of the initial session against the zero prediction. Everything else is exploratory and uncorrected; the number of comparisons and correlations is reported.
Amendment of December 17, 2026, made after the repeat-session contours were read and before any prediction was computed: 14 of the first 24 repeat sessions read have a tumor centroid range below 0.1 mm on all three axes (exactly
0.0 in 12 of them), that is the same contour on all 10 phases, which carries no motion information. The validity rule above ("a non-zero range") is replaced by "the largest of the three ranges is at least 0.1 mm" (a session that fails it is
called a copy and is not valid for tumor quantities). Everything else in the plan is unchanged.
Added after the planned results were seen (exploratory, labeled as such in the output): linear fits of y on the static quantities of the later session (tumor height D, tumor volume); the tumor motion tracked in the images by
scripts/tumor_track_4dlung.py (outcomes yi, yi3, trajectories; sessions with a mean absolute final correlation of at least 0.4), with the same models and scores as for y, a comparison with the clinic contours and with the gold markers of the
7 baseline patients that have them, and the between-patient comparisons of the baseline analysis repeated with yi.
Stated before the run: the sessions of one patient are not independent patients, so nothing here replicates a between-patient finding. Contours of each session were drawn on one phase and copied to the other phases by rigid registration with
manual edits, so similarity between sessions may be partly due to the contouring; how the contours of the repeat sessions were made is not checked.
"""
import sys, os, re, glob, json, numpy as np, pydicom
from scipy.stats import rankdata

BASE, REP = sys.argv[1], sys.argv[2]; FB = "results/skin_volume_4dlung"; FR = "results/skin_volume_4dlung_repeat"
TRACK_DIR = sys.argv[3] if len(sys.argv) > 3 else "results/tumor_track_4dlung"; TAG = sys.argv[4] if len(sys.argv) > 4 else ""      # the image tracker whose files are read, and a suffix for the output files (the planned and the contour-based results do not depend on either)
SVB = json.load(open(FB + ".json"))["per_case"]; SVR = json.load(open(FR + ".json"))["per_case"]; CNT = dict(comparisons=0, correlations=0)
NONREF = [i for i in range(10) if i != 5]; TRACK_QC = 0.4      # image-tracked sessions are used when the mean absolute final correlation over the 9 registrations is at least this (chosen after the correlations of two test sessions, 110 and 114 of the baseline, had been seen: 0.47 to 0.91 per phase; before the analysis read any tracked result)


def ptp(x):
    x = np.array([np.nan if v is None else v for v in x], float)
    return None if np.isnan(x).all() else float(np.nanmax(x) - np.nanmin(x))


def header_info(sdir, ref_k, prefix):
    """Top slice z (mm), x of the first array column (mm, LPS), study date and time and scan length (mm) of the reference-phase series; slice count and spacing are checked against the feature file."""
    f = np.load(f"{prefix}{ref_k}.npz"); nz = int(f["shape"][0]); dz = float(f["sp"][0])
    for sd in glob.glob(os.path.join(sdir, "CT_*")):
        fs = sorted(glob.glob(os.path.join(sd, "*.dcm"))); h0 = pydicom.dcmread(fs[0], stop_before_pixels=True); m = re.search(r"([0-9.]+)%", str(h0.get("SeriesDescription", "")))
        if not m or abs(float(m.group(1)) - 10.0 * ref_k) > 1e-6: continue
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(16) as tp_: H = list(tp_.map(lambda x: pydicom.dcmread(x, stop_before_pixels=True).ImagePositionPatient, fs))      # threads: the reads wait for the disk
        z = np.sort([float(h[2]) for h in H])
        assert len(z) == nz and np.allclose(np.diff(z), dz, atol=0.05), (sdir, len(z), nz, np.unique(np.round(np.diff(z), 3)), dz)
        return float(z[-1]), float(H[0][0]), str(h0.get("StudyDate", "")), str(h0.get("AcquisitionTime", h0.get("SeriesTime", ""))), (nz - 1) * dz
    raise FileNotFoundError(sdir)


def base_curves(prefix, sv):
    """Mean shift of the lung base (mm) per phase over the columns used by skin_volume_test.diaphragm(), for both lungs, the left (higher x) and the right side, in rolled phase order (index 5 = reference); and the lung centroid x (array mm)."""
    ref = sv["reference_phase_index_in_file"]; fs = [np.load(f"{prefix}{k}.npz") for k in range(10)]; dx = float(fs[0]["sp"][2]); zb = np.stack([f["zb"] for f in fs]).astype(float); rl = np.stack([f["run_len"] for f in fs]).astype(float)
    xc = float(np.mean([f["lung_centroid"][2] for f in fs])); xmm = np.arange(zb.shape[2]) * dx; z5 = zb[ref]; near = (z5 >= sv["lowest_lung_point_z_mm"] - 100.0) & (rl[ref] >= 50.0); out = {}
    for side in ("both", "left", "right"):
        sel = np.ones_like(near) if side == "both" else ((xmm[None, :] > xc) if side == "left" else (xmm[None, :] < xc)); cur = np.full(10, np.nan)
        for j in range(10):
            d = zb[j] - z5; m = near & sel & np.isfinite(d) & (rl[j] >= 50.0) & (np.abs(d) <= 30.0)
            if m.any(): cur[j] = float(np.mean(d[m]))
        out[side] = np.array([cur[(i + ref - 5) % 10] for i in range(10)])
    return out, xc


# ---------------------------------------------------------------- table of sessions
R = {}; SKIPPED = []; CACHE_F = "results/repeat_prediction_4dlung_header_cache.json"; HC = json.load(open(CACHE_F)) if os.path.exists(CACHE_F) else {}
for root, role in ((BASE, "baseline"), (REP, "repeat")):
    for sdir in sorted(glob.glob(os.path.join(root, "*", "*"))):
        if not os.path.isdir(sdir): continue
        pid = os.path.basename(os.path.dirname(sdir)).split("_")[0]; study = os.path.basename(sdir); sid = f"{pid}_{study[-8:]}"; sv = SVB.get(pid) if role == "baseline" else SVR.get(sid)
        if sv is None: SKIPPED.append(sid); continue
        prefix = f"{FB}/feat_{pid}_" if role == "baseline" else f"{FR}/feat_{sid}_"; ref = sv["reference_phase_index_in_file"]
        try:
            if f"{sid}_{ref}" in HC: top, x0, date, tm, scan_len = HC[f"{sid}_{ref}"]
            else: top, x0, date, tm, scan_len = header_info(sdir, ref, prefix); HC[f"{sid}_{ref}"] = [top, x0, date, tm, scan_len]      # the headers of one series are slow to read from the external disk; cached
        except Exception as e: SKIPPED.append(f"{sid}: {type(e).__name__}: {str(e)[:120]}"); continue
        tj = glob.glob(f"results/fourdlung/{pid}_*_{study[-8:]}.json"); tum = json.load(open(tj[0])).get("Tumor") if tj else None; pp = sv["phase_percent_by_index"]
        V = np.array(sv["lung_volume_by_phase_mL"], float); dVa = np.array(sv["front_skin_swept_volume_by_phase_mL"], float); ab = np.array(sv["front_skin_swept_volume_below_lowest_lung_point_by_phase_mL"], float)
        dia = bool(sv["diaphragm_measure_valid"]); cur, xc = base_curves(prefix, sv); tp = bool(tum) and tum["phases_present"] == 10; tv = tp and max(tum["range_xyz_mm"]) >= 0.1      # tp: contours on all 10 phases (the position is usable); tv: and they move
        T_all = np.array([tum["centroid_by_phase"][str(int(round(p)))] for p in pp], float) if tp else None; T = T_all if tv else None
        r = dict(pid=pid, sid=sid, role=role, date=date, time=tm, scan_length_mm=round(scan_len, 1), reference_phase_percent=pp[5], lung_volume_reference_mL=float(V[5]), A=ptp(V), B=ptp(dVa), B2=ptp(dVa - ab), E=ptp(sv["mean_front_skin_motion_by_phase_mm"]),
                 C=ptp(sv["diaphragm_mean_base_shift_by_phase_mm"]) if dia else None, Cb=cur["both"] if dia else None, dV=V - V[5], T=T, y=tum["range_xyz_mm"][2] if tv else None, y3=tum["max_pair_distance_mm"] if tv else None,
                 tvol=float(np.mean([tum["volume_ml_min"], tum["volume_ml_max"]])) if tp else None, Ci=None, Cc=None, D=None, side=None, offset_mm=None, Ci_curve=None, diaphragm_valid=dia, tumor_valid=tv, tumor_copy=bool(tum) and tum["phases_present"] == 10 and max(tum["range_xyz_mm"]) < 0.1, tumor_phases=tum["phases_present"] if tum else 0)
        if tp and dia:                                           # tumor side and height need only the position, which a contour that does not move still gives
            xt = float(np.mean(T_all[:, 0])) - x0; left = xt > xc; r.update(side="left" if left else "right", offset_mm=xt - xc, Ci=ptp(cur["left" if left else "right"]), Cc=ptp(cur["right" if left else "left"]), D=sv["lowest_lung_point_z_mm"] - (top - float(np.mean(T_all[:, 2]))), Ci_curve=cur["left" if left else "right"])
        tf = glob.glob(f"{TRACK_DIR}/{pid}_*_{study[-8:]}.json"); tr = json.load(open(tf[0])) if tf else None; r.update(yi=None, yi3=None, Ti=None, track_quality=None, track_min_phase_correlation=None, yi_s=None, Ti_s=None)       # tumor tracked in the images (scripts/tumor_track_4dlung.py)
        if tr and tr.get("error") is None:
            Dd = np.array([tr["phases"][str(int(round(p)))]["displacement_mm"] for p in pp], float); qc = float(np.mean([abs(tr["phases"][str(int(round(p)))]["correlation"]) for p in pp if tr["phases"][str(int(round(p)))]["correlation"] is not None]))
            qmin = float(min(abs(tr["phases"][str(int(round(p)))]["correlation"]) for p in pp if tr["phases"][str(int(round(p)))]["correlation"] is not None)); r.update(track_quality=qc, track_min_phase_correlation=qmin, yi_s=None, Ti_s=None)
            if qc >= TRACK_QC: r.update(yi=float(np.ptp(Dd[:, 2])), yi3=float(max(np.linalg.norm(a_ - b_) for a_ in Dd for b_ in Dd)), Ti=Dd)
            if qc >= TRACK_QC and qmin >= 0.3: r.update(yi_s=float(np.ptp(Dd[:, 2])), Ti_s=Dd)      # sensitivity set: also no single registration with a final correlation below 0.3 (chosen after one such session, 118 of 20001204, had been seen)
        R[sid] = r
json.dump(HC, open(CACHE_F, "w"))
BYP = {}
for s in sorted(R, key=lambda s: (R[s]["date"], R[s]["time"], s)): BYP.setdefault(R[s]["pid"], []).append(s)
FIELDS = ("y", "y3", "A", "B", "B2", "E", "C", "Ci", "Cc", "D", "tvol", "yi", "yi3", "yi_s")
print(len(R), "sessions of", len(BYP), "patients;", sum(len(v) > 1 for v in BYP.values()), "patients with more than one; skipped:", SKIPPED, flush=True)
for p, S in BYP.items():
    for s in S: print(p, s, R[s]["role"], R[s]["date"], {k: (None if R[s][k] is None else round(R[s][k], 2)) for k in ("y", "A", "B", "C", "Ci", "D", "tvol")}, R[s]["side"], f"phases {R[s]['tumor_phases']}", flush=True)

# ---------------------------------------------------------------- checks of the table (not tests): baseline sessions against results/tumor_range_4dlung.json
OLD = json.load(open("results/tumor_range_4dlung.json")); chk = {}; MAP = dict(y="y_si_mm", y3="y_3d_mm", A="A_lung_volume_range_mL", B="B_front_skin_swept_volume_range_mL", B2="B2_above_lowest_lung_point_mL", E="E_front_skin_motion_range_mm", C="C_diaphragm_shift_range_mm", Ci="C_ipsilateral_mm", D="D_tumor_above_lowest_lung_point_mm", tvol="tumor_volume_mL")
for pid, o in OLD["per_patient"].items():
    s = [x for x in BYP.get(pid, []) if R[x]["role"] == "baseline"]
    if not s: continue
    for k, ok in MAP.items():
        if ok in o and R[s[0]][k] is not None: chk.setdefault(k, []).append(abs(R[s[0]][k] - o[ok]))
CHECK = {k: dict(n=len(v), max_abs_difference=round(float(max(v)), 4)) for k, v in chk.items()}; print("baseline sessions against the earlier table:", CHECK, flush=True)


# ---------------------------------------------------------------- statistics
def boot_mean(d, seed, n=2000):
    d = np.asarray(d, float); g = np.random.default_rng(seed); b = [d[g.integers(0, len(d), len(d))].mean() for _ in range(n)]; return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def icc1(groups):
    g = [np.asarray(v, float) for v in groups if len(v) >= 2]; a = len(g); N = sum(len(v) for v in g)
    if a < 2 or N <= a: return None, None
    grand = np.concatenate(g).mean(); msb = sum(len(v) * (v.mean() - grand) ** 2 for v in g) / (a - 1); msw = sum(((v - v.mean()) ** 2).sum() for v in g) / (N - a); k0 = (N - sum(len(v) ** 2 for v in g) / N) / (a - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw)), float(np.sqrt(msw))


def valid(s, *f): return all(R[s][k] is not None for k in f)


def pmeans(field): return {p: float(np.mean([R[s][field] for s in S if R[s][field] is not None])) for p, S in BYP.items() if any(R[s][field] is not None for s in S)}


PM = {f: pmeans(f) for f in FIELDS}


def M0(field, p): return float(np.mean([m for q, m in PM[field].items() if q != p]))


def score(recs, seed):
    CNT["comparisons"] += 1; P = sorted({r["patient"] for r in recs}); e = np.array([np.mean([abs(r["pred"] - r["y"]) for r in recs if r["patient"] == p]) for p in P]); e0 = np.array([np.mean([abs(r["m0"] - r["y"]) for r in recs if r["patient"] == p]) for p in P]); d = e - e0
    return dict(patients=len(P), targets=len(recs), mae=round(float(e.mean()), 3), mae_M0=round(float(e0.mean()), 3), difference_to_M0=round(float(d.mean()), 3), difference_boot95=boot_mean(d, seed), patients_better_than_M0=int((d < 0).sum()),
                pooled_mae=round(float(np.mean([abs(r["pred"] - r["y"]) for r in recs])), 3), pooled_mae_M0=round(float(np.mean([abs(r["m0"] - r["y"]) for r in recs])), 3), per_patient={p: [round(float(a), 3), round(float(b), 3)] for p, a, b in zip(P, e, e0)})


def recs_persist(field, kind="M1"):
    out = []
    for p, S in BYP.items():
        v = [s for s in S if R[s][field] is not None]
        for j in range(1, len(v)):
            if kind == "M2" and j < 2: continue
            pred = R[v[0]][field] if kind == "M1" else float(np.mean([R[s][field] for s in v[:j]])); out.append(dict(patient=p, session=v[j], initial=R[v[0]][field], y=R[v[j]][field], pred=pred if field == "D" else max(0.0, pred), m0=M0(field, p)))
    return out


def recs_driver(g, kind, yf="y"):
    gall = [R[s][g] for s in R if R[s][g] is not None]; gf = 0.1 * float(np.median(gall)); out = []
    for p, S in BYP.items():
        v = [s for s in S if valid(s, yf, g)]
        if len(v) < 2: continue
        others = {q: [s for s in Sq if valid(s, yf, g)] for q, Sq in BYP.items() if q != p}; others = {q: x for q, x in others.items() if x}
        if kind == "M4": rpop = float(np.median([np.median([R[s][yf] / max(R[s][g], gf) for s in x]) for x in others.values()]))
        if kind == "M5": X = np.array([R[s][g] for x in others.values() for s in x]); Y = np.array([R[s][yf] for x in others.values() for s in x]); b = np.linalg.lstsq(np.c_[np.ones(len(X)), X], Y, rcond=None)[0]
        for t in v[1:]:
            pred = R[v[0]][yf] / max(R[v[0]][g], gf) * R[t][g] if kind == "M3" else (rpop * R[t][g] if kind == "M4" else float(b[0] + b[1] * R[t][g]))
            out.append(dict(patient=p, session=t, initial=R[v[0]][yf], y=R[t][yf], pred=max(0.0, float(pred)), m0=M0(yf, p)))
    return out


RES = dict(plan="see the docstring of scripts/repeat_prediction_4dlung.py", sessions={s: {k: (None if v is None else (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)) for k, v in R[s].items() if k not in ("T", "Cb", "dV", "Ci_curve", "Ti")} for s in R},
           patients_with_repeats={p: S for p, S in BYP.items() if len(S) > 1}, skipped=SKIPPED, check_baseline_against_earlier_table=CHECK)
# ---------------------------------------------------------------- primary comparisons
PRI = {}; recs1 = recs_persist("y", "M1"); PRI["P1_y_M1_against_M0"] = score(recs1, 11); recs2 = recs_driver("Ci", "M3"); PRI["P2_y_M3_Ci_against_M0"] = score(recs2, 12)
def centered(field): return {s: R[s][field] - R[s][field].mean(0) for s in R if R[s][field] is not None}


def traj_eval(seed, UD, y3f):
    """UD: session -> centered trajectory (10 x 3, mm); y3f: field with the largest distance between two phases (used by the scaled prediction)."""
    PU = {}
    for p, S in BYP.items():
        v = [s for s in S if s in UD]
        if v: PU[p] = np.mean([UD[s] for s in v], 0)
    rows = []
    for p, S in BYP.items():
        v = [s for s in S if s in UD]
        if len(v) < 2: continue
        pop = np.mean([PU[q] for q in PU if q != p], 0); u0 = UD[v[0]]
        for t in v[1:]:
            u = UD[t]; k = R[t][y3f] / max(R[v[0]][y3f], 1e-9); pr = dict(zero=np.zeros_like(u), population=pop, initial=u0, initial_scaled=u0 * k)
            rows.append((p, {n: float(np.mean(np.linalg.norm(u - q, axis=1))) for n, q in pr.items()}, {n: float(np.mean(np.abs(u[:, 2] - q[:, 2]))) for n, q in pr.items()}))
    P = sorted({r[0] for r in rows}); out = dict(patients=len(P), targets=len(rows), per_patient={})
    for tag, ix in (("3d_error_mm", 1), ("si_error_mm", 2)):
        m = {n: np.array([np.mean([r[ix][n] for r in rows if r[0] == p]) for p in P]) for n in rows[0][ix]}; out[tag] = {n: round(float(v.mean()), 3) for n, v in m.items()}
        out[tag + "_difference_to_zero_prediction"] = {n: dict(mean=round(float((m[n] - m["zero"]).mean()), 3), boot95=boot_mean(m[n] - m["zero"], seed + 1 + ix), patients_better=int((m[n] < m["zero"]).sum())) for n in m if n != "zero"}
        out["per_patient"][tag] = {p: {n: round(float(m[n][i]), 3) for n in m} for i, p in enumerate(P)}
    CNT["comparisons"] += 3; return out


U = centered("T")
PRI["P3_trajectory"] = traj_eval(13, U, "y3"); RES["primary"] = PRI
for k, v in PRI.items(): print(k, {a: b for a, b in v.items() if a not in ("per_patient",)}, flush=True)

# ---------------------------------------------------------------- exploratory (after the primary results above; each analysis has its own seed, so adding analyses does not change the ones above)
EXP = {}
EXP["persistence_other_quantities"] = {f: score(recs_persist(f, "M1"), 20 + i) for i, f in enumerate(("y3", "A", "B", "B2", "E", "C", "Ci", "D", "tvol")) if recs_persist(f, "M1")}
r2 = recs_persist("y", "M2"); r1_same = [r for r in recs_persist("y", "M1") if r["session"] in {x["session"] for x in r2}]
EXP["y_M2_mean_of_earlier_sessions_targets_with_two_or_more_earlier_sessions"] = dict(M2=score(r2, 40) if r2 else None, M1_same_targets=score(r1_same, 41) if r2 else None)
for i, g in enumerate(("Ci", "C", "A", "B", "E")):
    for j, kind in enumerate(("M3", "M4", "M5")):
        if (g, kind) == ("Ci", "M3"): continue
        recs = recs_driver(g, kind)
        if recs: EXP[f"y_{kind}_{g}"] = score(recs, 50 + 3 * i + j)
for i, g in enumerate(("D", "tvol")):                       # added after the planned results were seen: static quantities of the target session (one CT, no driver), line fitted on the sessions of the other patients
    recs = recs_driver(g, "M5")
    if recs: EXP[f"y_M5_{g}"] = score(recs, 400 + i)
EXP["sessions_with_Ci_below_the_10_percent_floor_of_M3"] = int(sum(1 for s in R if R[s]["Ci"] is not None and R[s]["Ci"] < 0.1 * float(np.median([R[x]["Ci"] for x in R if R[x]["Ci"] is not None]))))
EXP["driver_persistence"] = {g: score(recs_persist(g, "M1"), 70 + i) for i, g in enumerate(("Ci", "C", "A", "B", "E")) if recs_persist(g, "M1")}


def curve_eval(get, seed):
    good = lambda s: get(s) is not None and bool(np.isfinite(get(s)[NONREF]).all())
    pm = {p: np.mean([get(s) for s in S if good(s)], 0) for p, S in BYP.items() if any(good(s) for s in S)}; rows = []
    for p, S in BYP.items():
        v = [s for s in S if good(s)]
        if len(v) < 2: continue
        pop = np.mean([m for q, m in pm.items() if q != p], 0); c0 = get(v[0])
        for t in v[1:]:
            c = get(t); k = np.ptp(c) / max(np.ptp(c0), 1e-9); pr = dict(zero=np.zeros(10), population=pop, initial=c0, initial_scaled=c0 * k); rows.append((p, {n: float(np.sqrt(np.mean((c[NONREF] - q[NONREF]) ** 2))) for n, q in pr.items()}))
    P = sorted({r[0] for r in rows}); m = {n: np.array([np.mean([r[1][n] for r in rows if r[0] == p]) for p in P]) for n in rows[0][1]}; CNT["comparisons"] += 3
    return dict(patients=len(P), targets=len(rows), rms_error=({n: round(float(x.mean()), 3) for n, x in m.items()}), difference_to_zero_prediction={n: dict(mean=round(float((m[n] - m["zero"]).mean()), 3), boot95=boot_mean(m[n] - m["zero"], seed + i), patients_better=int((m[n] < m["zero"]).sum())) for i, n in enumerate(m) if n != "zero"})


EXP["curves"] = dict(lung_volume_change_mL=curve_eval(lambda s: R[s]["dV"], 90), lung_base_shift_both_mm=curve_eval(lambda s: R[s]["Cb"], 100), tumor_SI_mm=curve_eval(lambda s: U[s][:, 2] if s in U else None, 110),
                     tumor_side_lung_base_shift_mm=curve_eval(lambda s: R[s]["Ci_curve"], 120))
REPRO = {}
for f in FIELDS:
    G = [[R[s][f] for s in S if R[s][f] is not None] for S in BYP.values()]; G = [g for g in G if len(g) >= 2]; icc, sdw = icc1(G)
    if icc is None: continue
    gb = np.random.default_rng(130 + FIELDS.index(f)); bs = []
    for _ in range(2000):
        ii = gb.integers(0, len(G), len(G)); v, _s = icc1([G[i] for i in ii])
        if v is not None: bs.append(v)
    allv = np.concatenate([np.asarray(g, float) for g in G]); REPRO[f] = dict(patients=len(G), sessions=int(sum(len(g) for g in G)), icc=round(icc, 3), icc_boot95=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)], within_patient_sd=round(sdw, 3), mean=round(float(allv.mean()), 3), sd_over_mean=round(float(sdw / allv.mean()), 3))
EXP["reproducibility"] = REPRO


def within_corr(f, g, seed, nperm=10000, nboot=2000):
    G = [[s for s in S if valid(s, f, g)] for S in BYP.values()]; G = [x for x in G if len(x) >= 2]
    if len(G) < 3: return None
    xs = [np.array([R[s][g] for s in x], float) for x in G]; ys = [np.array([R[s][f] for s in x], float) for x in G]; CNT["correlations"] += 1

    def rr(xs, ys):
        a = np.concatenate([x - x.mean() for x in xs]); b = np.concatenate([y - y.mean() for y in ys]); return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
    r0 = rr(xs, ys); gp = np.random.default_rng(seed); cnt = 0
    for _ in range(nperm): cnt += abs(rr(xs, [gp.permutation(y) for y in ys])) >= abs(r0) - 1e-12
    bs = []
    for _ in range(nboot):
        ii = gp.integers(0, len(G), len(G)); v = rr([xs[i] for i in ii], [ys[i] for i in ii])
        if np.isfinite(v): bs.append(v)
    pm_x = np.array([x.mean() for x in xs]); pm_y = np.array([y.mean() for y in ys])
    return dict(patients=len(G), sessions=int(sum(len(x) for x in xs)), within_patient_pearson=round(r0, 3), perm_p=round((cnt + 1) / (nperm + 1), 4), boot95=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
                between_patient_pearson_of_patient_means=round(float(np.corrcoef(pm_x, pm_y)[0, 1]), 3))


EXP["within_patient_association_with_y"] = {g: within_corr("y", g, 140 + i) for i, g in enumerate(("Ci", "C", "Cc", "A", "B", "B2", "E", "D", "tvol"))}

# ---------------------------------------------------------------- tumor motion tracked in the images (exploratory; scripts/tumor_track_4dlung.py; sessions with a mean absolute final correlation of at least TRACK_QC)


def recs_multi(fs, yf):
    """Line of yf on several quantities of the later session (M6), fitted on all valid sessions of the other patients; the later sessions of the patient are the targets (as for M1 to M5)."""
    out = []
    for p, S in BYP.items():
        v = [s for s in S if valid(s, yf, *fs)]
        if len(v) < 2: continue
        others = [s for q, Sq in BYP.items() if q != p for s in Sq if valid(s, yf, *fs)]; X = np.array([[R[s][f] for f in fs] for s in others]); Y = np.array([R[s][yf] for s in others]); b = np.linalg.lstsq(np.c_[np.ones(len(X)), X], Y, rcond=None)[0]
        for t in v[1:]: out.append(dict(patient=p, session=t, initial=R[v[0]][yf], y=R[t][yf], pred=max(0.0, float(np.r_[1.0, [R[t][f] for f in fs]] @ b)), m0=M0(yf, p)))
    return out


IMG = dict(quality_threshold=TRACK_QC, sessions_tracked_and_used=int(sum(R[s]["yi"] is not None for s in R)), sessions_tracked_below_threshold=int(sum(R[s]["track_quality"] is not None and R[s]["yi"] is None for s in R)))
both = [s for s in R if R[s]["y"] is not None and R[s]["yi"] is not None]
if len(both) >= 3:
    a_ = np.array([R[s]["y"] for s in both]); b_ = np.array([R[s]["yi"] for s in both])
    IMG["agreement_with_contour_si_range"] = dict(sessions=len(both), spearman=round(float(np.corrcoef(rankdata(a_), rankdata(b_))[0, 1]), 3), pearson=round(float(np.corrcoef(a_, b_)[0, 1]), 3), mean_difference_tracker_minus_contour_mm=round(float((b_ - a_).mean()), 2),
                                                  mean_abs_difference_mm=round(float(np.abs(b_ - a_).mean()), 2), contour_median_mm=round(float(np.median(a_)), 2), tracker_median_mm=round(float(np.median(b_)), 2))
if IMG["sessions_tracked_and_used"] >= 4:
    for f, sd_ in (("yi", 200), ("yi3", 201)):
        recs = recs_persist(f, "M1"); IMG["persistence_" + f] = score(recs, sd_) if recs else None
    r2i = recs_persist("yi", "M2"); IMG["persistence_yi_M2_targets_with_two_or_more_earlier_sessions"] = dict(M2=score(r2i, 202), M1_same_targets=score([r for r in recs_persist("yi", "M1") if r["session"] in {x["session"] for x in r2i}], 203)) if r2i else None
    for i_, g in enumerate(("Ci", "C", "A", "B", "E")):
        for j_, kind in enumerate(("M3", "M4", "M5")):
            recs = recs_driver(g, kind, "yi")
            if recs: IMG[f"yi_{kind}_{g}"] = score(recs, 210 + 3 * i_ + j_)
    for i_, g in enumerate(("D", "tvol")):                    # static quantity of the later session only (one CT), line fitted on the other patients' sessions; added after the results above were seen
        recs = recs_driver(g, "M5", "yi")
        if recs: IMG[f"yi_M5_{g}"] = score(recs, 600 + i_)
    for i_, fs in enumerate((("D", "A"), ("D", "E"), ("D", "B"), ("D", "Ci"))):          # tumor height plus one amplitude of the later session; added after the results above were seen
        for yf, sd_ in (("yi", 610), ("y", 630)):
            recs = recs_multi(fs, yf)
            if recs: IMG[f"{yf}_M6_" + "_".join(fs)] = score(recs, sd_ + i_)
    IMG["sensitivity_without_sessions_with_a_registration_below_0.3"] = dict(sessions_excluded=[R[s]["sid"] for s in R if R[s]["yi"] is not None and R[s]["yi_s"] is None], persistence_yi=score(recs_persist("yi_s", "M1"), 700),
        within_patient_association={g: within_corr("yi_s", g, 710 + i_) for i_, g in enumerate(("Ci", "C", "A", "B", "E", "D"))}, trajectory=traj_eval(730, centered("Ti_s"), "yi3"), reproducibility=REPRO.get("yi_s"))
    UI = centered("Ti")
    if sum(1 for p_, S_ in BYP.items() if sum(s in UI for s in S_) >= 2) >= 3:
        IMG["trajectory"] = traj_eval(230, UI, "yi3"); IMG["curves_tumor_SI_mm"] = curve_eval(lambda s: UI[s][:, 2] if s in UI else None, 240)
    IMG["within_patient_association_with_yi"] = {g: within_corr("yi", g, 250 + i_) for i_, g in enumerate(("Ci", "C", "A", "B", "E", "D"))}


def spearman_perm(a, b, seed, nperm=10000):
    a, b = np.asarray(a, float), np.asarray(b, float); ra, rb = rankdata(a), rankdata(b); rho = float(np.corrcoef(ra, rb)[0, 1]); g = np.random.default_rng(seed); cnt = sum(abs(np.corrcoef(ra, rb[g.permutation(len(b))])[0, 1]) >= abs(rho) - 1e-12 for _ in range(nperm)); CNT["correlations"] += 1
    return dict(n=len(a), spearman=round(rho, 3), perm_p=round((cnt + 1) / (nperm + 1), 4))


# the earlier between-patient comparison (baseline sessions, one per patient) with the image-tracked range as the outcome, next to the contour range for the same sessions
BS = [s for s in R if R[s]["role"] == "baseline"]; IMG["baseline_sessions_between_patients"] = {}
for k_, f in enumerate(("A", "B", "C", "Ci", "D", "E")):
    for tag, yf, sd_ in (("image_tracked", "yi", 300 + 2 * k_), ("contour", "y", 301 + 2 * k_)):
        ss = [s for s in BS if R[s][yf] is not None and R[s][f] is not None]
        if len(ss) >= 5: IMG["baseline_sessions_between_patients"][f"{f}_vs_{yf}_{tag}"] = spearman_perm([R[s][f] for s in ss], [R[s][yf] for s in ss], sd_)


def loo_baseline(f, yf, seed):
    """Leave one patient out over the baseline sessions: line of the outcome yf on the quantity f fitted on the other patients, against the mean of the other patients (the structure of notes/tumor_range_4dlung.md)."""
    ss = [s for s in BS if R[s][yf] is not None and R[s][f] is not None]
    if len(ss) < 8: return None
    x = np.array([R[s][f] for s in ss], float); y = np.array([R[s][yf] for s in ss], float); recs = []
    for i, s in enumerate(ss):
        tr = np.arange(len(ss)) != i; b = np.linalg.lstsq(np.c_[np.ones(tr.sum()), x[tr]], y[tr], rcond=None)[0]; recs.append(dict(patient=R[s]["pid"], y=float(y[i]), pred=max(0.0, float(b[0] + b[1] * x[i])), m0=float(y[tr].mean())))
    return score(recs, seed)


IMG["baseline_sessions_leave_one_patient_out"] = {f"{f}_{yf}": loo_baseline(f, yf, 500 + 2 * k_ + (yf == "yi")) for k_, f in enumerate(("A", "B", "C", "Ci", "D", "E")) for yf in ("y", "yi")}
# agreement of the tracked and the contour SI range with the gold markers (the 7 baseline patients with markers; mean over the markers of the marker SI range, from results/fourdlung_summary.json)
SUMB = {(r["patient"].split("_")[0]): r for r in json.load(open("results/fourdlung_summary.json"))}; mk = []
for s in BS:
    r_ = SUMB.get(R[s]["pid"])
    if r_ and r_.get("markers_si_range") and R[s]["yi"] is not None: mk.append((R[s]["pid"], float(np.mean(r_["markers_si_range"])), R[s]["y"], R[s]["yi"]))
if mk:
    m_ = np.array([x[1] for x in mk]); c_ = np.array([np.nan if x[2] is None else x[2] for x in mk]); t_ = np.array([x[3] for x in mk])
    IMG["gold_marker_check_baseline_sessions"] = dict(patients=[x[0] for x in mk], marker_si_mm=[round(float(v), 2) for v in m_], contour_si_mm=[None if np.isnan(v) else round(float(v), 2) for v in c_], tracker_si_mm=[round(float(v), 2) for v in t_],
                                                      mean_abs_difference_to_markers_contour_mm=round(float(np.nanmean(np.abs(c_ - m_))), 2), mean_abs_difference_to_markers_tracker_mm=round(float(np.mean(np.abs(t_ - m_))), 2))
EXP["image_tracked_tumor_motion"] = IMG
RES["exploratory"] = EXP; RES["number_of_comparisons_computed"] = CNT["comparisons"]; RES["number_of_correlations_computed"] = CNT["correlations"]
for k, v in EXP.items(): print(k, json.dumps(v, default=str)[:3000], flush=True)
RES["tracker_directory"] = TRACK_DIR
json.dump(RES, open(f"results/repeat_prediction_4dlung{TAG}.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

# ---------------------------------------------------------------- figure of measured numbers
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 3, figsize=(17, 9.6)); ax = ax.ravel(); cmap = plt.get_cmap("tab20"); pids = sorted(BYP); col = {p: cmap(i % 20) for i, p in enumerate(pids)}
a = ax[0]
for r in recs1: a.scatter([r["initial"]], [r["y"]], s=22, color=col[r["patient"]])
lim = max([r["y"] for r in recs1] + [r["initial"] for r in recs1]) * 1.05; a.plot([0, lim], [0, lim], color="#999", lw=0.8); a.set_xlabel("tumor SI range in the initial session (mm, clinic contours)"); a.set_ylabel("tumor SI range in a later session (mm, clinic contours)"); a.set_title(f"one point per later session ({len(recs1)}), {PRI['P1_y_M1_against_M0']['patients']} patients", fontsize=10)
a = ax[1]
for p in pids:
    v = [s for s in BYP[p] if R[s]["y"] is not None]
    if len(v) > 1: a.plot(range(1, len(v) + 1), [R[s]["y"] for s in v], "-o", ms=3, lw=0.9, color=col[p]); a.annotate(p, (len(v), R[v[-1]]["y"]), fontsize=7, xytext=(3, 0), textcoords="offset points")
a.set_xlabel("session number (valid sessions, by date)"); a.set_ylabel("tumor SI range (mm)"); a.set_title("tumor SI range by session (clinic contours)", fontsize=10)
a = ax[2]; rows = [("M1 initial value", PRI["P1_y_M1_against_M0"]), ("M3 initial response x Ci", PRI["P2_y_M3_Ci_against_M0"])] + [(f"{k[2:]}".replace("_", " "), v) for k, v in EXP.items() if k.startswith("y_M") and k[2:4] in ("M4", "M5", "M3") and k[5:] in ("Ci", "A")]
for i, (n, v) in enumerate(rows): a.plot(v["difference_boot95"], [i, i], color="#333", lw=1.2); a.plot([v["difference_to_M0"]], [i], "o", color="#333", ms=4)
a.axvline(0, color="#999", lw=0.8); a.set_yticks(range(len(rows))); a.set_yticklabels([f"{n} (n={v['patients']})" for n, v in rows], fontsize=7); a.invert_yaxis(); a.set_xlabel("error minus error of the other-patient mean (mm)"); a.set_title("later sessions, clinic-contour SI range (left of 0: better)", fontsize=10)
a = ax[3]; tr = PRI["P3_trajectory"]; names = ["zero", "population", "initial", "initial_scaled"]; a.bar(range(4), [tr["3d_error_mm"][n] for n in names], color="#888"); a.set_xticks(range(4)); a.set_xticklabels(["no motion", "other\npatients", "initial\nsession", "initial, scaled\nto target"], fontsize=8)
a.set_ylabel("mean 3D error of the tumor trajectory (mm)"); a.set_title(f"tumor trajectory of later sessions, {tr['patients']} patients", fontsize=10)
a = ax[4]; rg = EXP["driver_persistence"].get("Ci")
if rg:
    rr_ = recs_persist("Ci", "M1")
    for r in rr_: a.scatter([r["initial"]], [r["y"]], s=22, color=col[r["patient"]])
    lim = max([r["y"] for r in rr_] + [r["initial"] for r in rr_]) * 1.05; a.plot([0, lim], [0, lim], color="#999", lw=0.8)
a.set_xlabel("tumor-side lung base shift, initial session (mm)"); a.set_ylabel("tumor-side lung base shift, later session (mm)"); a.set_title("driver in the initial and in a later session", fontsize=10)
a = ax[5]; G = [[s for s in S if valid(s, "y", "Ci")] for S in BYP.values()]; G = [x for x in G if len(x) >= 2]
for x in G:
    xi = np.array([R[s]["Ci"] for s in x]); yi = np.array([R[s]["y"] for s in x]); a.scatter(xi - xi.mean(), yi - yi.mean(), s=22, color=col[R[x[0]]["pid"]])
w = EXP["within_patient_association_with_y"].get("Ci"); a.axhline(0, color="#999", lw=0.6); a.axvline(0, color="#999", lw=0.6); a.set_xlabel("tumor-side lung base shift minus the patient's mean (mm)"); a.set_ylabel("tumor SI range minus the patient's mean (mm)")
a.set_title(f"within patient: r = {w['within_patient_pearson']:+.2f}, {w['patients']} patients, {w['sessions']} sessions" if w else "within patient", fontsize=10)
for a in ax: a.spines[["top", "right"]].set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", color=col[p], label=p, ms=4) for p in pids if len(BYP[p]) > 1]; fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"results/repeat_prediction_4dlung{TAG}.png", dpi=110)

# ---------------------------------------------------------------- figure of the image-tracked tumor motion (measured numbers only)
if IMG["sessions_tracked_and_used"] >= 4:
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2)); gm = IMG.get("gold_marker_check_baseline_sessions"); a = ax[0]
    if gm:
        mm_ = np.array(gm["marker_si_mm"]); a.plot([0, 10], [0, 10], color="#999", lw=0.8); a.scatter(mm_, gm["tracker_si_mm"], s=34, color="#333", label=f"image tracker (mean abs. difference {gm['mean_abs_difference_to_markers_tracker_mm']:.2f} mm)")
        a.scatter(mm_, [np.nan if v is None else v for v in gm["contour_si_mm"]], s=34, facecolors="none", edgecolors="#333", label=f"clinic contours ({gm['mean_abs_difference_to_markers_contour_mm']:.2f} mm)")
        for p_, x_, t_ in zip(gm["patients"], mm_, gm["tracker_si_mm"]): a.annotate(p_, (x_, t_), fontsize=7, xytext=(3, 2), textcoords="offset points")
        a.set_xlabel("gold marker SI range, mean over the markers (mm)"); a.set_ylabel("tumor SI range (mm)"); a.legend(frameon=False, fontsize=8, loc="upper left"); a.set_title(f"against gold markers, {len(gm['patients'])} baseline patients", fontsize=10)
    a = ax[1]; bo = [s for s in R if R[s]["y"] is not None and R[s]["yi"] is not None]
    for role, c_ in (("baseline", "#333"), ("repeat", "#aaa")):
        ss = [s for s in bo if R[s]["role"] == role]; a.scatter([R[s]["y"] for s in ss], [R[s]["yi"] for s in ss], s=22, color=c_, label=f"{role} sessions ({len(ss)})")
    a.plot([0, 13], [0, 13], color="#999", lw=0.8); a.set_xlabel("tumor SI range from the clinic contours (mm)"); a.set_ylabel("tumor SI range tracked in the images (mm)"); a.legend(frameon=False, fontsize=8, loc="upper left")
    for s in R:
        if R[s]["role"] == "baseline" and R[s]["pid"] in ("109", "111") and R[s]["yi"] is not None and R[s]["y"] is not None: a.annotate(R[s]["pid"], (R[s]["y"], R[s]["yi"]), fontsize=8, xytext=(4, 2), textcoords="offset points")
    a.set_title("tracker against contours where both exist", fontsize=10); a = ax[2]
    for p in pids:
        v = [s for s in BYP[p] if R[s]["yi"] is not None]
        if len(v) > 1: a.plot(range(1, len(v) + 1), [R[s]["yi"] for s in v], "-o", ms=3, lw=0.9, color=col[p]); a.annotate(p, (len(v), R[v[-1]]["yi"]), fontsize=7, xytext=(3, 0), textcoords="offset points")
    a.set_xlabel("session number (by date)"); a.set_ylabel("tumor SI range tracked in the images (mm)"); a.set_title("tracked tumor SI range by session (all sessions)", fontsize=10)
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"results/repeat_prediction_4dlung_tracker{TAG}.png", dpi=110)
