"""Can a single 3D image tell where in the breathing cycle it was taken? DIR-Lab 4DCT, 10 cases x 10 phases (T00 end inspiration, T50 end expiration).

Usage: python scripts/phase_from_image.py        writes results/phase_from_image.json
Per phase image (CT-native lung segmentation of dirlab4d_native.py): lung volume (L), craniocaudal lung extent (mm), lung base position relative to the scan top (mm).
Target h = |k - 5| / 5 for phase Tk0 (1 at T00, 0 at T50, 0.2 at T40 and T60): the position in the cycle by time, with inhale and exhale at the same value.
Scores (RMSE of h, 0 is perfect, the constant mean of h gives 0.30): leave-one-case-out linear regression on absolute image features (no knowledge of the patient),
and the same with the patient's own range known (volume normalized by that patient's min and max over the phases), which is an upper bound that a single image cannot reach.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from concurrent.futures import ProcessPoolExecutor
import dirlab4d_native as D


def feats(args):
    c, k = args; ct, sp = D.load_phase(c, f"T{k * 10:02d}"); _, Lm, Rm = D.segment_body_and_lungs(ct, sp); lung = Lm | Rm
    z = np.nonzero(lung.any((1, 2)))[0]; vol = float(lung.sum() * np.prod(sp) / 1e6)
    return c, k, vol, float((z.max() - z.min() + 1) * sp[0]), float(z.max() * sp[0])      # raw slice 0 is superior, so the largest index is the base


if __name__ == "__main__":
    jobs = [(c, k) for c in range(1, 11) for k in range(10)]
    with ProcessPoolExecutor(5) as ex: rows = list(ex.map(feats, jobs))
    T = {(c, k): (v, h, b) for c, k, v, h, b in rows}; res = dict(per_phase={f"{c}_{k}": dict(volume_L=round(v, 3), extent_mm=round(h, 1), base_mm=round(b, 1)) for (c, k), (v, h, b) in T.items()})
    X, y, g = [], [], []; Xn = []
    for c in range(1, 11):
        V = np.array([T[(c, k)][0] for k in range(10)]); Hh = np.array([T[(c, k)][1] for k in range(10)]); B = np.array([T[(c, k)][2] for k in range(10)])
        for k in range(10):
            X.append([V[k], Hh[k]]); Xn.append([(V[k] - V.min()) / (V.max() - V.min() + 1e-9), (Hh[k] - Hh.min()) / (Hh.max() - Hh.min() + 1e-9)]); y.append(abs(k - 5) / 5); g.append(c)
    X, Xn, y, g = np.array(X), np.array(Xn), np.array(y), np.array(g)

    def loo(Z):
        err = np.zeros(len(y))
        for c in range(1, 11):
            tr, te = g != c, g == c; A = np.c_[np.ones(tr.sum()), Z[tr]]; w = np.linalg.lstsq(A, y[tr], rcond=None)[0]; err[te] = np.c_[np.ones(te.sum()), Z[te]] @ w - y[te]
        return float(np.sqrt((err ** 2).mean()))
    res["rmse_h_constant"] = round(float(np.sqrt(((y - y.mean()) ** 2).mean())), 3)
    res["rmse_h_absolute_volume_and_extent_leave_one_case_out"] = round(loo(X), 3); res["rmse_h_absolute_volume_only"] = round(loo(X[:, :1]), 3)
    res["rmse_h_own_range_normalized_volume_and_extent"] = round(loo(Xn), 3)
    res["within_case_range_L"] = {c: round(float(max(T[(c, k)][0] for k in range(10)) - min(T[(c, k)][0] for k in range(10))), 3) for c in range(1, 11)}
    res["between_case_sd_of_mean_volume_L"] = round(float(np.std([np.mean([T[(c, k)][0] for k in range(10)]) for c in range(1, 11)])), 3)
    res["median_within_case_range_L"] = round(float(np.median(list(res["within_case_range_L"].values()))), 3)
    json.dump(res, open("results/phase_from_image.json", "w"), indent=1); print({k: v for k, v in res.items() if k != "per_phase"})
