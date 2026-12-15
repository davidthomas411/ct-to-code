"""Learned pose-corrective term for the lung motion model (SMPL-style blend shapes), leave one case out, DIR-Lab COPDgene.

Usage: python scripts/lungmodel_learn.py out_prefix [base]       base = sliding_surface_fit (default) or blended_drivers_sliding
Each lung is mapped to a canonical unit ball with its own exhale surface program: x = c + s r(d) d, direction d, relative radius s.
For every case i the residual of the base model against the registration field, R_i(d, s) = u_field - u_base (mm), is sampled on 600 directions x 7 radii per lung.
Held-out case j: R_hat_j = mean over training cases, or a per-node linear regression on g = log(lung volume ratio) (one scalar, the "pose"), or the held-out residual projected on the
first K principal components of the training residuals (an upper bound on what K blend shapes can give).
Score: landmark error of u_base + R_hat at the 300 landmarks.
"""
import sys, os, json, numpy as np, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from sh import fib, basis, read_surfaces
from lungmotion import Case, DIBH, F, SPC, prepare, st
from scipy.spatial import cKDTree
out = sys.argv[1]; base = sys.argv[2] if len(sys.argv) > 2 else "sliding_surface_fit"; R = "results"; ND, S = 600, np.array([0.15, 0.3, 0.45, 0.6, 0.72, 0.84, 0.95]); D = fib(ND); tree = cKDTree(D)
cases = []
for c in range(1, 11):
    f = f"{R}/lm_copd_{c:02d}_{base}.npz"
    if not os.path.exists(f) or not os.path.exists(f"{R}/copd_{c:02d}_lungsurface_exp.py"): continue
    C = Case(c); P = prepare(C); pe, pi = C.landmarks(); u_b = np.load(f)["u"].astype(np.float32); Mc = P["Mc"]
    dvf = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/copd_{c:02d}_dvf_ca3.npy").astype(np.float32)[::F, ::F, ::F]; ug = np.stack([dvf[..., 2], dvf[..., 1], dvf[..., 0]], -1)
    idx = ndi.distance_transform_edt(~Mc, return_indices=True, return_distances=False); ub_f, ug_f = u_b[tuple(idx)], ug[tuple(idx)]
    surf = read_surfaces(f"{R}/copd_{c:02d}_lungsurface_exp.py"); vr = json.load(open(f"{R}/copd_{c:02d}_ventilation.json"))["volume_ratio_masks"]
    samp = lambda a, pts: np.stack([ndi.map_coordinates(a[..., k], (pts / SPC).T, order=1, mode="nearest") for k in range(3)], 1)
    res = {}
    for nm in ("lung_left", "lung_right"):
        e = surf[nm]; r = basis(D, e["L"]) @ e["coef"]; pts = e["c"] + (S[None, :, None] * r[:, None, None]) * D[:, None, :]; pts = pts.reshape(-1, 3)
        res[nm] = (samp(ug_f, pts) - samp(ub_f, pts)).reshape(ND, len(S), 3)
    cases.append(dict(c=c, C=C, P=P, pe=pe, pi=pi, ub_f=ub_f, surf=surf, g=float(np.log(vr)), R=res))
    print("case", c, "volume ratio", round(vr, 3), flush=True)


def at(case, resid):
    """Landmark prediction of base + residual (residual dict lung -> (ND, nS, 3))."""
    pe = case["pe"]; sv = np.full(len(pe), np.inf); out_ = np.zeros((len(pe), 3)); dd = np.zeros((len(pe), 3))
    for nm in ("lung_left", "lung_right"):
        e = case["surf"][nm]; v = pe - e["c"]; rho = np.linalg.norm(v, axis=1); d = v / np.maximum(rho[:, None], 1e-9); s = np.clip(rho / np.maximum(basis(d, e["L"]) @ e["coef"], 1e-6), 0.0, 1.0)
        _, k = tree.query(d); r_ = np.stack([[np.interp(s[i], S, resid[nm][k[i], :, j]) for j in range(3)] for i in range(len(pe))]); upd = (rho / np.maximum(basis(d, e["L"]) @ e["coef"], 1e-6)) < sv
        sv[upd] = (rho / np.maximum(basis(d, e["L"]) @ e["coef"], 1e-6))[upd]; out_[upd] = r_[upd]
    return out_


def base_lm(case):
    ub = np.stack([ndi.map_coordinates(case["ub_f"][..., k], (case["pe"] / SPC).T, order=1, mode="nearest") for k in range(3)], 1); return ub


res = dict(base=base, cases=[c["c"] for c in cases], per_case={})
zero = {nm: np.zeros((ND, len(S), 3)) for nm in ("lung_left", "lung_right")}
for j, cj in enumerate(cases):
    tr = [c for i, c in enumerate(cases) if i != j]; e0 = np.linalg.norm(cj["pe"] + base_lm(cj) - cj["pi"], axis=1); out_j = dict(none=st(np.linalg.norm(cj["pe"] - cj["pi"], axis=1)), base=st(e0))
    ub = base_lm(cj); mean_r = {nm: np.mean([c["R"][nm] for c in tr], 0) for nm in zero}; out_j["mean_residual"] = st(np.linalg.norm(cj["pe"] + ub + at(cj, mean_r) - cj["pi"], axis=1))
    g = np.array([c["g"] for c in tr]); A = np.stack([np.ones_like(g), g - g.mean()], 1); reg = {}
    for nm in zero:
        Y = np.stack([c["R"][nm].reshape(-1) for c in tr]); beta = np.linalg.lstsq(A.T @ A + 1e-3 * np.eye(2), A.T @ Y, rcond=None)[0]; reg[nm] = (np.array([1.0, cj["g"] - g.mean()]) @ beta).reshape(ND, len(S), 3)
    out_j["regression_on_log_volume_ratio"] = st(np.linalg.norm(cj["pe"] + ub + at(cj, reg) - cj["pi"], axis=1))
    for K in (1, 2, 3, 5):
        pc = {}
        for nm in zero:
            Y = np.stack([c["R"][nm].reshape(-1) for c in tr]); mu = Y.mean(0); U, Sg, Vt = np.linalg.svd(Y - mu, full_matrices=False); y = cj["R"][nm].reshape(-1) - mu; V = Vt[:K]; pc[nm] = (mu + V.T @ (V @ y)).reshape(ND, len(S), 3)
        out_j[f"oracle_{K}_components"] = st(np.linalg.norm(cj["pe"] + ub + at(cj, pc) - cj["pi"], axis=1))
    res["per_case"][str(cj["c"])] = out_j; print(cj["c"], {k: v["median"] for k, v in out_j.items()}, flush=True)
med = lambda k: round(float(np.median([v[k]["median"] for v in res["per_case"].values()])), 2)
res["median_over_cases_of_median_error_mm"] = {k: med(k) for k in next(iter(res["per_case"].values()))}; print(res["median_over_cases_of_median_error_mm"]); json.dump(res, open(out + ".json", "w"), indent=1)
