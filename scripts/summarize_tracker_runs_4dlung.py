"""Side-by-side table of the image-tracked results of scripts/repeat_prediction_4dlung.py when it is run with different trackers (TRACK_DIR and TAG arguments).

Usage: python -I scripts/summarize_tracker_runs_4dlung.py TAG [TAG ...]        reads results/repeat_prediction_4dlung<TAG>.json (TAG empty string = the first tracker; write '-' for it), writes results/tracker_runs_summary_4dlung.json and prints the table.
Every number is copied from those files; nothing is recomputed. Rows: sessions used; ICC of the tracked SI range; persistence (initial session value against the mean of the other patients) for the tracked range;
the response-times-amplitude models M3 with lung volume (A), skin (E, B) and lung base shift (C, Ci); the line on tumor height D; trajectory prediction; within-patient correlations; baseline between-patient Spearman and leave-one-patient-out for tumor height.
"""
import sys, json, os

tags = sys.argv[1:]; R = {}
for t in tags:
    tg = "" if t == "-" else t; f = f"results/repeat_prediction_4dlung{tg}.json"
    if os.path.exists(f): R[t] = json.load(open(f))
    else: print("missing", f)
rows = []


def add(name, fn):
    row = [name]
    for t in tags:
        try: v = fn(R[t]["exploratory"]["image_tracked_tumor_motion"], R[t]["exploratory"]) if t in R else None
        except Exception: v = None
        row.append(v)
    rows.append(row)


sc = lambda d: None if d is None else f"{d['mae']:.3f} vs {d['mae_M0']:.3f}; diff {d['difference_to_M0']:+.3f} ({d['difference_boot95'][0]:+.2f}, {d['difference_boot95'][1]:+.2f}); {d['patients_better_than_M0']}/{d['patients']} pts, {d['targets']} targets"
add("sessions used (of 80)", lambda I, E: I["sessions_tracked_and_used"])
add("ICC of tracked SI range (13 patients)", lambda I, E: f"{E['reproducibility']['yi']['icc']:.2f} ({E['reproducibility']['yi']['icc_boot95'][0]}, {E['reproducibility']['yi']['icc_boot95'][1]}); within-patient SD {E['reproducibility']['yi']['within_patient_sd']:.2f}")
add("agreement with contour SI range (Spearman, sessions)", lambda I, E: f"{I['agreement_with_contour_si_range']['spearman']:.2f}, {I['agreement_with_contour_si_range']['sessions']}")
add("gold markers: mean abs difference tracker / contour (mm)", lambda I, E: f"{I['gold_marker_check_baseline_sessions']['mean_abs_difference_to_markers_tracker_mm']} / {I['gold_marker_check_baseline_sessions']['mean_abs_difference_to_markers_contour_mm']}")
add("M1 initial session, SI range", lambda I, E: sc(I["persistence_yi"]))
add("M1 initial session, 3D range", lambda I, E: sc(I["persistence_yi3"]))
add("M1 without sessions with a registration below 0.3", lambda I, E: sc(I["sensitivity_without_sessions_with_a_registration_below_0.3"]["persistence_yi"]))
add("M2 mean of earlier sessions (targets with 2+ earlier)", lambda I, E: sc(I["persistence_yi_M2_targets_with_two_or_more_earlier_sessions"]["M2"]))
for g in ("A", "E", "B", "C", "Ci"): add(f"M3({g}) initial response x {g} of the later session", lambda I, E, g=g: sc(I[f"yi_M3_{g}"]))
add("M5 line on tumor height D", lambda I, E: sc(I["yi_M5_D"]))
add("trajectory 3D error: zero / population / initial / scaled (mm)", lambda I, E: "/".join(f"{I['trajectory']['3d_error_mm'][k]:.2f}" for k in ("zero", "population", "initial", "initial_scaled")))
add("trajectory: scaled minus zero (95%)", lambda I, E: f"{I['trajectory']['3d_error_mm_difference_to_zero_prediction']['initial_scaled']['mean']:+.2f} ({I['trajectory']['3d_error_mm_difference_to_zero_prediction']['initial_scaled']['boot95'][0]:+.2f}, {I['trajectory']['3d_error_mm_difference_to_zero_prediction']['initial_scaled']['boot95'][1]:+.2f})")
for g in ("A", "B", "E", "Ci", "C", "D"): add(f"within-patient r with tracked range, {g}", lambda I, E, g=g: f"{I['within_patient_association_with_yi'][g]['within_patient_pearson']:+.2f} (p {I['within_patient_association_with_yi'][g]['perm_p']})")
for g in ("A", "B", "E", "Ci", "C", "D"): add(f"baseline between patients, Spearman {g} vs tracked range", lambda I, E, g=g: f"{I['baseline_sessions_between_patients'][f'{g}_vs_yi_image_tracked']['spearman']:+.2f} (n {I['baseline_sessions_between_patients'][f'{g}_vs_yi_image_tracked']['n']}, p {I['baseline_sessions_between_patients'][f'{g}_vs_yi_image_tracked']['perm_p']})")
add("baseline leave-one-patient-out, line on D (mm)", lambda I, E: sc(I["baseline_sessions_leave_one_patient_out"]["D_yi"]))
add("baseline leave-one-patient-out, line on Ci (mm)", lambda I, E: sc(I["baseline_sessions_leave_one_patient_out"]["Ci_yi"]))
w = [max(len(str(r[0])) for r in rows)] + [max(len(str(r[i + 1])) for r in rows + [["", *tags]]) for i in range(len(tags))]
print(" | ".join(["".ljust(w[0])] + [t.ljust(w[i + 1]) for i, t in enumerate(tags)]))
for r in rows: print(" | ".join([str(r[0]).ljust(w[0])] + [str(r[i + 1]).ljust(w[i + 1]) for i in range(len(tags))]))
json.dump(dict(tags=tags, rows=rows), open("results/tracker_runs_summary_4dlung.json", "w"), indent=1)
