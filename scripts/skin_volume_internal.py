"""Do the skin-derived numbers (volume swept by the front skin, type) predict the internal lung motion better than the mean field? DIR-Lab 4DCT, T50 to T00, 10 cases, leave one case out.

Usage: python scripts/skin_volume_test.py && python scripts/skin_volume_internal.py         reads results/skin_volume.json; writes results/skin_volume_internal.json
Same atlas as scripts/lung_predict.py: lung displacement field in canonical lung coordinates (the per-lobe FEM field of the case, a model field), ridge regression of the field on a few numbers measured in the exhale and inhale scans,
scored on the 300 landmarks (median error per case, median over cases, mm).
Regressors (standardized; N has none and gives the mean field of the other cases):
  N          none
  A          g, log of the lung volume ratio inhale/exhale (TotalSegmentator lobes, as in lung_predict.py)
  S          skin volume change at T00 (mL), the volume swept by the front skin (no lung measurement)
  S+T        skin volume change and the lower fraction of the front skin change (type from the skin)
  A+T        g and the lower fraction
  A+F        g and the diaphragm fraction from the CT (type from the inside, an oracle)
  A+L, S+L   g (or the skin volume) and the SI motion of the lowest-quarter landmarks per litre of lung volume change (type from tracked landmarks, an oracle, all 10 cases)
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
src = open(os.path.join(os.path.dirname(__file__), "lung_predict.py")).read().split("ONLY = os.environ")[0]
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/skin_volume_internal"; sys.argv = ["lung_predict.py", "unused"]; exec(compile(src, "lung_predict.py", "exec")); out = OUT
os.environ["TARGET"] = "fem"; sk = json.load(open("results/skin_volume.json"))["per_case"]
allr = [load_case("d4", c) for c in range(1, 11)]; print("loaded", len(allr), flush=True)
tre = lambda r, up: np.linalg.norm(r["pe"] + up - r["pi"], axis=1)
for r in allr:
    c = r["c"]; r["x"]["dVa_T00"] = sk[str(c)]["dVa_T00_mL"]; r["x"]["type_lo"] = sk[str(c)]["lower_fraction_of_front_skin_volume"]; r["x"]["f_dia"] = sk[str(c)]["diaphragm_fraction"]; r["x"]["si_per_L"] = sk[str(c)].get("landmark_si_per_L", 0.0)
REG = {"N": [], "A": ["g"], "S": ["dVa_T00"], "S+T": ["dVa_T00", "type_lo"], "A+T": ["g", "type_lo"], "A+F": ["g", "f_dia"], "T": ["type_lo"], "F": ["f_dia"], "A+L": ["g", "si_per_L"], "S+L": ["dVa_T00", "si_per_L"]}
res = dict(regressors=REG, per_case={})
for j, rj in enumerate(allr):
    key = f"d4_{rj['c']:02d}"; row = dict(none=st(tre(rj, 0 * rj["pe"])), x={k: round(float(v), 3) for k, v in rj["x"].items()}); train = [r for i, r in enumerate(allr) if i != j]
    for v, names in REG.items():
        m = fit_beta(train, names); row[v] = st(tre(rj, field_at(rj["surf"], rj["pe"], predict_U(m, rj["x"]))))
    res["per_case"][key] = row; print(key, {k: row[k]["median"] for k in ["none"] + list(REG)}, flush=True)
res["median_over_cases"] = {k: round(float(np.median([v[k]["median"] for v in res["per_case"].values()])), 2) for k in ["none"] + list(REG)}
res["cases_lower_than_N"] = {k: int(sum(v[k]["median"] < v["N"]["median"] for v in res["per_case"].values())) for k in REG if k != "N"}
print(res["median_over_cases"], res["cases_lower_than_N"]); json.dump(res, open(out + ".json", "w"), indent=1)
