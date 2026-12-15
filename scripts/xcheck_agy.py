"""Cross-check of agy's CT-native 4DCT pipeline (run_4dct_case.py, rerun here on all cases) against its reported viewer numbers and against the TotalSegmentator-based per-lobe FEM.
Usage: python scripts/xcheck_agy.py     reads results/agy_xcheck/4dct_caseNN.json, results/agy_cases.json, results/fem_d4_caseNN.json; writes results/agy_xcheck/summary.json"""
import json, os, numpy as np
R = "results"; rows = []
rep = {r["case"]: r for r in json.load(open(f"{R}/agy_cases.json"))["cases"]} if os.path.exists(f"{R}/agy_cases.json") else {}
for c in range(1, 11):
    f = f"{R}/agy_xcheck/4dct_case{c:02d}.json"
    if not os.path.exists(f): continue
    d = json.load(open(f)); l3 = d["landmarks_300_T00_to_T50"]; mine = json.load(open(f"{R}/fem_d4_case{c:02d}.json"))["per_lobe_fem_sliding"]["median"]
    rows.append(dict(case=c, none=l3["no_registration"]["median"], surface_fem=l3["sliding_surface_only_fem"]["median"], vessel_em_fem=l3["vessel_tree_em_fem"]["median"], viewer_reported=rep.get(c, {}).get("tre_ves_med"), mine_ts_lobes=mine,
                     lopo_1knob=d["five_dct_10phase_lopo_mm"]["volume_only_1knob"]["median"], lopo_2knob=d["five_dct_10phase_lopo_mm"]["volume_plus_airflow_2knob"]["median"], hyst_T20_T80=d["hysteresis_loop_mm"]["T20_vs_T80_median"], hyst_T30_T70=d["hysteresis_loop_mm"]["T30_vs_T70_median"],
                     inter=d.get("intermediate_phases_from_T00_T50_volume_only", {}), seconds=d["seconds"]))
    print(rows[-1]["case"], {k: v for k, v in rows[-1].items() if k not in ("inter", "case")}, flush=True)
if rows:
    med = lambda k: round(float(np.median([r[k] for r in rows if r[k] is not None])), 2)
    s = dict(cases=len(rows), median_over_cases={k: med(k) for k in ("none", "surface_fem", "vessel_em_fem", "viewer_reported", "mine_ts_lobes", "lopo_1knob", "lopo_2knob", "hyst_T20_T80", "hyst_T30_T70")}, per_case=rows)
    json.dump(s, open(f"{R}/agy_xcheck/summary.json", "w"), indent=1); print(s["median_over_cases"])
