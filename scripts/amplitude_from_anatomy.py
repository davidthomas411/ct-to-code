"""Can a number taken from the exhale scan alone set the amplitude of the mean motion field? 4DCT, 10 cases, leave one case out.
Usage: python scripts/amplitude_from_anatomy.py        reads results/lung_predict_atlasfem_d4.json (scale_curve, anatomy per case)
For each case the error of the mean field scaled by a factor s was stored (median landmark error, s from 0 to 1.6). The factor is predicted from one anatomical number x of the exhale scan by a line fitted on the other nine cases
(the best factor of each case, found with the landmarks, is the fitting target); the error of the held-out case at its predicted factor (clipped to 0 to 1.6, interpolated on the stored curve) is reported.
Four candidate numbers (lung volume, lung height, depth, width): this is a screen on 10 cases and the best of four is optimistic."""
import json, numpy as np
d = json.load(open("results/lung_predict_atlasfem_d4.json"))["per_case"]; keys = list(d); sc = np.array(d[keys[0]]["scale_curve"]["scales"]); E = np.array([d[k]["scale_curve"]["median_error"] for k in keys])
best = sc[E.argmin(1)]; none_err = E[:, 0]; unit = E[:, 10]; print("case, best scale, error at scale 1, error at best scale, error at scale 0 (no registration)")
for k, b, e1, eb, e0 in zip(keys, best, unit, E.min(1), none_err): print(f"  {k} {b:.2f} {e1:.2f} {eb:.2f} {e0:.2f}")
print(f"median error: scale 1 (mean field) {np.median(unit):.2f}; best scale per case (bound) {np.median(E.min(1)):.2f}; scale 0 {np.median(none_err):.2f}")
for name in ("lung_volume_L", "height_mm", "ap_mm", "width_mm"):
    x = np.array([d[k]["anatomy"][name] for k in keys]); r = np.corrcoef(x, best)[0, 1]; held = []; pred = []
    for i in range(len(keys)):
        tr = [j for j in range(len(keys)) if j != i]; A = np.c_[np.ones(len(tr)), x[tr]]; w = np.linalg.lstsq(A, best[tr], rcond=None)[0]; s = float(np.clip(w[0] + w[1] * x[i], 0, 1.6)); pred.append(s); held.append(np.interp(s, sc, E[i]))
    print(f"{name:14s} correlation with best scale {r:+.2f}; held-out median error {np.median(held):.2f} (mean {np.mean(held):.2f}); predicted scales {[round(v, 2) for v in pred]}")
print("best scales:", [round(float(b), 2) for b in best])
