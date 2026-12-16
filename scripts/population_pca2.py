"""Richer fixed-length description of each case's program, and a PCA over cases.

Usage: python scripts/population_pca2.py        reads results/copd_NN_* program files, writes results/population_pca2.json
Blocks (same numbers, same order for every case; a structure absent from a scan is marked missing and filled with the mean of the cases that have it):
  ribs     24 ribs x 20 points x (z, y, x, a, b)                       centerline and elliptic section radii, mm
  vert     T1 to T12 x 12 numbers                                      joint (3), mean ellipsoid center (3), extents of the ellipsoid centers (3), mean semi-axes (3)
  bones    sternum, clavicles, scapulae, humeri, costal cartilages x 7  centroid (3), extents (3), mean radius of the tube/sphere program
  skin     12 levels between T10 and T1 x (centroid 2, 32 radii)        mm
  lungs    left lung, right lung, 5 lobes x 172                          degree-12 spherical-harmonic radial surface ('hull' mode for all), center (3)
  vessels  left, right x 74                                              branch count, length, length by radius bin (5), mean and max radius, median branch length, 4x4x4 length distribution in the lung box
  mat      mean HU of the 10 TotalSegmentator groups
Positions are relative to the mean of the T1 to T10 vertebra joints (translation only). Each block is scaled by the square root of its total variance before the joint PCA.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from program_features import features, SP, LOBES, BONES
R = "results"; cases = [c for c in range(1, 10)]


Fs = {c: features(c, R) for c in cases}; blocks = ["ribs", "vert", "bones", "skin", "lungs", "vessels", "mat"]; n = len(cases)
X = {b: np.stack([Fs[c][b] for c in cases]) for b in blocks}; obs = {b: ~np.isnan(X[b]) for b in blocks}
def impute(Xb, ob):
    mu = np.array([Xb[ob[:, j], j].mean() if ob[:, j].any() else 0.0 for j in range(Xb.shape[1])]); Y = np.where(ob, Xb, mu[None, :]); return Y
Y = {b: impute(X[b], obs[b]) for b in blocks}
scale = {b: float(np.sqrt(((Y[b] - Y[b].mean(0)) ** 2).sum() / n)) for b in blocks}
J = np.concatenate([(Y[b] - Y[b].mean(0)) / scale[b] for b in blocks], 1); _, S, _ = np.linalg.svd(J, full_matrices=False); var = S ** 2 / (S ** 2).sum()
out = dict(cases=cases, numbers_per_block={b: int(X[b].shape[1]) for b in blocks}, total_numbers=int(sum(X[b].shape[1] for b in blocks)), missing_fraction={b: round(float((~obs[b]).mean()), 3) for b in blocks}, cumulative_variance=[round(float(v), 3) for v in np.cumsum(var)])


def loo(K):
    err = {b: [] for b in blocks}
    for i in range(n):
        tr = [j for j in range(n) if j != i]; M = {b: impute(X[b][tr], obs[b][tr]) for b in blocks}; mu = {b: M[b].mean(0) for b in blocks}
        Jt = np.concatenate([(M[b] - mu[b]) / scale[b] for b in blocks], 1); _, _, Vk = np.linalg.svd(Jt, full_matrices=False); Vk = Vk[:K]
        xi = {b: np.where(obs[b][i], X[b][i], mu[b]) for b in blocks}; j = np.concatenate([(xi[b] - mu[b]) / scale[b] for b in blocks]); rec = Vk.T @ (Vk @ j) if K else np.zeros_like(j); o = 0
        for b in blocks:
            w = X[b].shape[1]; e = (rec[o:o + w] - j[o:o + w]) * scale[b]; e = e[obs[b][i]]
            if len(e): err[b].append(float(np.sqrt((e ** 2).mean())))
            o += w
    return {b: round(float(np.mean(err[b])), 3) for b in blocks}


out["leave_one_out_rmse_per_observed_number"] = {f"K={K}": loo(K) for K in (0, 1, 3, 5, 7)}
out["leave_one_out_ratio_to_mean_program"] = {k: {b: round(v[b] / out["leave_one_out_rmse_per_observed_number"]["K=0"][b], 2) for b in blocks} for k, v in out["leave_one_out_rmse_per_observed_number"].items()}
out["note"] = "RMSE per number: mm for ribs, vert, bones, skin, lungs; HU for mat; vessels mix counts, meters, fractions and mm, so use the ratio table for them. Only numbers present in the held-out scan are scored. K=0 is the mean program."
json.dump(out, open(f"{R}/population_pca2.json", "w"), indent=1); print(json.dumps(out, indent=1))
