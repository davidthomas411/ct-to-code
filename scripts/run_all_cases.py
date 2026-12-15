"""Unified batch runner for multi-case benchmarks (rib kinematics, closed body contour, elastic lung motion).

Usage: python scripts/run_all_cases.py [cases...]   (default: 1..10)
Writes results/summary_10cases.json with all-case medians and per-case breakdowns.
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import rib_kinematics
import bodymodel_closed
import motion_elastic


def run(cases):
    t0 = time.time()
    rib_rows, body_rows, mot_rows = [], [], []
    for c in cases:
        print(f"\n=== CASE {c:02d} ===", flush=True)
        c_ = f"copd_{c:02d}"
        # 1. Rib kinematics
        rf = f"results/{c_}_rib_kinematics.json"
        if os.path.exists(rf):
            r = json.load(open(rf))
        else:
            r = rib_kinematics.fit_case(c, f"results/{c_}_rib_kinematics")
        rib_rows.append(dict(case=c, **r["median_mm"], axis=r["global_anat_axis_deg"]))
        print("  ribs:", r["median_mm"], flush=True)

        # 2. Closed body contour (exhale)
        bf = f"results/{c_}_exp_body_closed.json"
        if os.path.exists(bf):
            b = json.load(open(bf))
        else:
            b = bodymodel_closed.run_case(c, "exp", f"results/{c_}_exp_body_closed")
        b_rad = [x for x in b["radial_baseline"] if x["knot_spacing_mm"] == 10.0][0]
        b_cls = [x for x in b["closed_contour"] if x["knot_spacing_mm"] == 10.0 and x["harmonics"] == 14][0]
        body_rows.append(dict(
            case=c,
            radial_dice=b_rad["dice"], radial_missed_pct=b_rad["missed_body_pct"],
            closed_dice=b_cls["dice"], closed_missed_pct=b_cls["missed_body_pct"],
        ))
        print("  body:", body_rows[-1], flush=True)

        # 3. Elastic lung motion (f_coarse=3 for speed across all 10 cases)
        mf = f"results/{c_}_motion_elastic.json"
        if os.path.exists(mf):
            m = json.load(open(mf))
        else:
            m = motion_elastic.run_case(c, f"results/{c_}_motion_elastic", f_coarse=3)
        row_m = dict(
            case=c,
            none=m["no_registration"]["median"],
            kin_1dof=m.get("kinematic_geom_diaph_1dof_anat_sliding_fem", {}).get("median"),
            kin_2dof=m.get("kinematic_geom_diaph_2dof_pump_bucket_sliding_fem", {}).get("median"),
            mask_whole=m.get("iterative_sliding_inhale_mask_whole_fem", {}).get("median"),
            mask_per_lobe=m.get("iterative_sliding_inhale_mask_per_lobe_fem", {}).get("median"),
            oracle_dvf_bc=m["oracle_dvf_boundary_fem"]["median"],
            gpu_reg=m["gpu_registration"]["median"],
        )
        mot_rows.append(row_m)
        print("  motion:", row_m, flush=True)

    def med_col(rows, k):
        vals = [x[k] for x in rows if x.get(k) is not None]
        return round(float(np.median(vals)), 2) if vals else None

    summary = dict(
        cases=cases,
        rib_median_mm={k: med_col(rib_rows, k) for k in ("none", "old_hinge_1dof", "anat_hinge_1dof", "pump_bucket_2dof", "rotation_3dof")},
        body_median={k: round(float(np.median([x[k] for x in body_rows])), 4) for k in ("radial_dice", "closed_dice", "radial_missed_pct", "closed_missed_pct")},
        motion_median_mm={k: med_col(mot_rows, k) for k in ("none", "kin_1dof", "kin_2dof", "mask_whole", "mask_per_lobe", "oracle_dvf_bc", "gpu_reg")},
        per_case_ribs=rib_rows,
        per_case_body=body_rows,
        per_case_motion=mot_rows,
        seconds=round(time.time() - t0, 1),
    )
    json.dump(summary, open("results/summary_10cases.json", "w"), indent=1)
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("per_case")}, indent=1))
    return summary


if __name__ == "__main__":
    cases = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else list(range(1, 11))
    run(cases)
