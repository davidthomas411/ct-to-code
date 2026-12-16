"""Test of a synthetic motion generator for a single-scan phantom: mean displacement field of other patients plus random draws along their principal modes.

Usage: python scripts/synth4d_test.py out_prefix
Data: each case's exhale-to-inhale lung displacement field in canonical lung coordinates (lung_predict.py: 600 directions x 7 radii per lung).
  COPDgene (10 cases): GPU registration field.  DIR-Lab 4DCT (10 cases, T50 to T00): per-lobe FEM field (a model field, not a measured one; the measured motion is the 300 landmarks).
Leave one case out within each dataset. The modes and the Gaussian over mode scores come from the other cases only. Scores are on the held-out case's 300 landmarks.
  T1 coverage:  landmark error when the held-out case's own K mode coefficients are fitted to its landmarks (K = 0 is the mean field). This is a bound on what draws from the family could reach, not a prediction.
  T2 draws:     error of 100 random draws (K = min(5, n-2) modes, scores ~ Gaussian with the training variances), compared with the error of the real field of each other patient applied to this patient.
  T3 validity:  J = det(I + grad u) of 10 draws on the lung grid: percent of voxels with J <= 0, and mean J against the draw's own volume change.
"""
import sys, os, json, numpy as np, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
src = open(os.path.join(os.path.dirname(__file__), "lung_predict.py")).read().split("ONLY = os.environ")[0]
OUT = sys.argv[1]; sys.argv = ["lung_predict.py", "unused"]; exec(compile(src, "lung_predict.py", "exec")); out = OUT
tre = lambda r, up: np.linalg.norm(r["pe"] + up - r["pi"], axis=1)
rng = np.random.default_rng(0); NSAMP = 100; NJ = 10; KMAX = 5
os.environ.pop("TARGET", None); allr = [load_case("copd", c) for c in range(1, 11)]; os.environ["TARGET"] = "fem"; allr += [load_case("d4", c) for c in range(1, 11)]; print("loaded", len(allr), flush=True)
NAMES = ("lung_left", "lung_right")
vec = lambda U: np.concatenate([U[n].reshape(-1) for n in NAMES]); unvec = lambda v: {n: v[i * ND * len(S) * 3:(i + 1) * ND * len(S) * 3].reshape(ND, len(S), 3) for i, n in enumerate(NAMES)}


def pre(surf, pts):
    lung, kk, ss = canon(surf, pts); i1 = np.clip(np.searchsorted(S, ss), 1, len(S) - 1); i0 = i1 - 1; w = np.clip((ss - S[i0]) / (S[i1] - S[i0]), 0, 1); return lung, kk, i0, i1, w


def apply(p, U):
    lung, kk, i0, i1, w = p; o = np.zeros((len(lung), 3))
    for li, nm in enumerate(NAMES):
        m = lung == li; o[m] = (1 - w[m, None]) * U[nm][kk[m], i0[m]] + w[m, None] * U[nm][kk[m], i1[m]]
    return o


rows = {}
for kind in ("copd", "d4"):
    cases = [r for r in allr if r["kind"] == kind]; n = len(cases)
    for j, rj in enumerate(cases):
        tr = [r for i, r in enumerate(cases) if i != j]; X = np.stack([vec(r["U"]) for r in tr]); mu = X.mean(0); _, Sv, Vt = np.linalg.svd(X - mu, full_matrices=False); K = min(KMAX, len(tr) - 1); sig = Sv[:K] / np.sqrt(len(tr) - 1)
        pl = pre(rj["surf"], rj["pe"]); base = apply(pl, unvec(mu)); modes = [apply(pl, unvec(Vt[k])) for k in range(K)]
        row = dict(none=st(tre(rj, 0 * rj["pe"])), mean=st(tre(rj, base)), real_own_field=st(tre(rj, apply(pl, rj["U"]))))
        # T1 coverage
        d = (rj["pi"] - rj["pe"] - base).reshape(-1); cov = {}
        for k in range(0, K + 1):
            if k == 0: a = np.zeros(0); res = d
            else:
                A = np.stack([m.reshape(-1) for m in modes[:k]], 1); a = np.linalg.solve(A.T @ A + 1e-6 * np.eye(k), A.T @ d); res = d - A @ a
            cov[f"K={k}"] = round(float(np.median(np.linalg.norm(res.reshape(-1, 3), axis=1))), 3)
        row["coverage_median_landmark_error"] = cov
        # T2 draws, and real fields of other patients
        errs = []; amps = []
        for _ in range(NSAMP):
            a = rng.standard_normal(K) * sig; f = base + sum(a[k] * modes[k] for k in range(K)); errs.append(float(np.median(np.linalg.norm(rj["pe"] + f - rj["pi"], axis=1)))); amps.append(float(np.median(np.linalg.norm(f, axis=1))))
        other = []; other_amp = []
        for r in tr:
            f = apply(pl, r["U"]); other.append(float(np.median(np.linalg.norm(rj["pe"] + f - rj["pi"], axis=1)))); other_amp.append(float(np.median(np.linalg.norm(f, axis=1))))
        none_med = row["none"]["median"]
        row["draws"] = dict(error_median=round(float(np.median(errs)), 2), error_p10=round(float(np.percentile(errs, 10)), 2), error_p90=round(float(np.percentile(errs, 90)), 2), frac_better_than_none=round(float(np.mean(np.array(errs) < none_med)), 2), frac_better_than_mean=round(float(np.mean(np.array(errs) < row["mean"]["median"])), 2), amplitude_median=round(float(np.median(amps)), 2), amplitude_p10=round(float(np.percentile(amps, 10)), 2), amplitude_p90=round(float(np.percentile(amps, 90)), 2))
        row["other_patients_real_fields"] = dict(error_median=round(float(np.median(other)), 2), error_min=round(float(np.min(other)), 2), error_max=round(float(np.max(other)), 2), amplitude_median=round(float(np.median(other_amp)), 2))
        own_amp = float(np.median(np.linalg.norm(rj["pi"] - rj["pe"], axis=1))); row["own_landmark_motion_median"] = round(own_amp, 2); row["own_amplitude_percentile_in_draws"] = round(float(np.mean(np.array(amps) < own_amp)), 2)
        # T3 validity on the lung grid
        M = rj["P"]["Mc"]; ii = np.argwhere(ndi.binary_dilation(M, iterations=2)); pts = ii * SPC; pg = pre(rj["surf"], pts); Me = ndi.binary_erosion(M, iterations=1); jl = []; dv = []
        for s in range(NJ + 1):
            a = np.zeros(K) if s == 0 else rng.standard_normal(K) * sig; U = unvec(mu + sum(a[k] * Vt[k] for k in range(K)))
            u = np.zeros(M.shape + (3,)); u[tuple(ii.T)] = apply(pg, U); g = [np.stack(np.gradient(u[..., c], *SPC), -1) for c in range(3)]
            Jm = np.stack(g, -2) + np.eye(3); Jd = np.linalg.det(Jm[Me]); jl.append(dict(sample="mean" if s == 0 else f"draw{s}", percent_J_le_0=round(float(100 * np.mean(Jd <= 0)), 3), mean_J=round(float(Jd.mean()), 3), min_J=round(float(Jd.min()), 3)))
        row["validity"] = jl; row["validity_median_percent_J_le_0_draws"] = round(float(np.median([x["percent_J_le_0"] for x in jl[1:]])), 3)
        rows[f"{kind}_{rj['c']:02d}"] = row; print(f"{kind}_{rj['c']:02d}", row["none"]["median"], row["mean"]["median"], cov, row["draws"]["error_median"], row["other_patients_real_fields"]["error_median"], row["validity_median_percent_J_le_0_draws"], flush=True)
summ = {}
for kind in ("copd", "d4"):
    ks = [k for k in rows if k.startswith(kind)]; g = lambda f: round(float(np.median([f(rows[k]) for k in ks])), 2)
    summ[kind] = dict(none=g(lambda r: r["none"]["median"]), mean_field=g(lambda r: r["mean"]["median"]), own_real_field=g(lambda r: r["real_own_field"]["median"]), coverage={f"K={k}": g(lambda r: r["coverage_median_landmark_error"].get(f"K={k}", np.nan)) for k in range(0, KMAX + 1)}, draws_error_median=g(lambda r: r["draws"]["error_median"]), other_patients_real_error_median=g(lambda r: r["other_patients_real_fields"]["error_median"]), frac_draws_better_than_none=g(lambda r: r["draws"]["frac_better_than_none"]), own_amplitude_percentile=g(lambda r: r["own_amplitude_percentile_in_draws"]), percent_J_le_0_draws=g(lambda r: r["validity_median_percent_J_le_0_draws"]), percent_J_le_0_mean=g(lambda r: r["validity"][0]["percent_J_le_0"]))
print(json.dumps(summ, indent=1)); json.dump(dict(summary=summ, per_case=rows), open(out + ".json", "w"), indent=1)
