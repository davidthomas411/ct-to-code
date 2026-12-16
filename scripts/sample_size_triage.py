"""Sample sizes for a pre-4DCT triage tool: will the tumor move more than a threshold (for example 10 mm SI)? Planning arithmetic only; every input is an assumption stated here, none comes from our data.
Usage: python scripts/sample_size_triage.py
(a) Estimating sensitivity at a target value with a given 95% half-width (Wald): n_pos = z^2 s (1 - s) / w^2; total n = n_pos / prevalence.
(b) Estimating specificity: n_neg = z^2 t (1 - t) / w^2; total n = n_neg / (1 - prevalence).
(c) AUC with a given 95% half-width (Hanley-McNeil standard error) for a true AUC of 0.85.
(d) Riley et al. criterion for model development (BMJ 2020;368:m441), criterion 1, shrinkage S = 0.9: n = P / ((S - 1) ln(1 - R2cs / S)), with R2cs = the model's Cox-Snell R2 and P = candidate predictor parameters.
    Maximum R2cs = 1 - exp(2 (p ln p + (1 - p) ln(1 - p))). The model strength is an assumption: 15% of the maximum is the default suggested by the authors when nothing is known.
(e) Paired comparison of absolute error against a baseline: n = ((z_a + z_b) sd / delta)^2 with sd the standard deviation of the per-patient difference of absolute errors (assumed 1.5 mm).
"""
import numpy as np
from scipy.stats import norm
z = 1.96
print("(a) patients needed to estimate sensitivity 0.85 within +/- w, by prevalence of motion above the threshold")
for w in (0.10, 0.07):
    npos = z ** 2 * 0.85 * 0.15 / w ** 2; print(f"  w={w}: positives {npos:.0f};", "; ".join(f"p={p:.2f}: {npos / p:.0f} patients" for p in (0.08, 0.11, 0.15, 0.25)))
print("(b) specificity 0.90 within +/- 0.05: negatives", round(z ** 2 * 0.9 * 0.1 / 0.05 ** 2), "; patients:", "; ".join(f"p={p:.2f}: {z ** 2 * 0.9 * 0.1 / 0.05 ** 2 / (1 - p):.0f}" for p in (0.08, 0.11, 0.15, 0.25)))
def hm_se(auc, npos, nneg):
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc); return np.sqrt((auc * (1 - auc) + (npos - 1) * (q1 - auc ** 2) + (nneg - 1) * (q2 - auc ** 2)) / (npos * nneg))
print("(c) 95% half-width of AUC 0.85 (Hanley-McNeil):")
for p in (0.08, 0.11, 0.15, 0.25):
    print(f"  p={p:.2f}: " + "; ".join(f"n={n}: +/-{z * hm_se(0.85, n * p, n * (1 - p)):.3f}" for n in (150, 300, 500, 800, 1200)))
print("(d) Riley criterion 1 (shrinkage 0.9), patients needed:")
for p in (0.08, 0.11, 0.15, 0.25):
    mx = 1 - np.exp(2 * (p * np.log(p) + (1 - p) * np.log(1 - p)))
    for frac in (0.15, 0.30):
        r2 = frac * mx; row = []
        for P in (3, 5, 10, 15): row.append(f"P={P}: {P / ((0.9 - 1) * np.log(1 - r2 / 0.9)):.0f}")
        print(f"  p={p:.2f} max R2cs={mx:.2f}, assumed R2cs={r2:.3f} ({int(frac * 100)}% of max): " + "; ".join(row))
print("(e) paired comparison of absolute SI error, power 0.8, alpha 0.05, sd of the paired difference 1.5 mm:")
for d in (0.3, 0.5, 0.75, 1.0): print(f"  detect a {d} mm lower mean absolute error: {((1.96 + 0.84) * 1.5 / d) ** 2:.0f} patients")
