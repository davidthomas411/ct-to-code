"""Prediction of inhale lung motion from the exhale scan and a few observed numbers (no inhale lung surface, no inhale vessel tree).

Usage: python scripts/lung_predict.py out_prefix
Each lung is mapped to a canonical unit ball with its own exhale surface program (x = c + s r(d) d). Training targets: the GPU registration field of the 10 COPDgene cases sampled
on 600 directions x 7 radii per lung. Model: u(q) = X beta(q), per node ridge regression on a few observed numbers X:
  A  [1, g]                    g = log(lung volume ratio inhale/exhale)             (one number: a spirometer or bellows reading)
  B  [1, g, dz_liver, dy_sternum]   plus the vertical shift of the liver centroid and the anterior shift of the sternum centroid (diaphragm and chest wall)
  C  [1, dz_liver, dy_sternum]   without the volume
  N  [1]                       no observed number: the mean displacement field of the training cases (driver-free baseline)
Variants of the use of the prediction:
  atlas      the predicted displacement is the answer
  atlas+FEM  only the normal component of the predicted displacement is imposed on the lung boundary of an elastic lung (Q1 FEM, nu 0.3, sliding), the interior is solved
Scores: leave one case out among the 20 cases (10 COPDgene, 10 DIR-Lab 4DCT T50 to T00), trained on the same dataset, on both, or on the other one (landmark error).
TARGET=fem trains on the per-lobe FEM fields (fem_base.py) instead of the registration field, which exists only for COPDgene; names ending in 0 are regressions through the origin.
"""
import sys, os, json, numpy as np, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from sh import fib, basis, read_surfaces
from lungmotion import Case, prepare, F, SPC, DIBH, st
from motion_elastic import VoxelElasticMesh
from scipy.spatial import cKDTree
out = sys.argv[1]; R = "results"; ND, S = 600, np.array([0.15, 0.3, 0.45, 0.6, 0.72, 0.84, 0.95]); D = fib(ND); tree = cKDTree(D); SPW = np.array([2.0, 1.5, 1.5])


def canon(surf, pts):
    """For points in exhale coordinates: lung name, direction index, relative radius, best (lowest relative radius) per point."""
    best = np.full(len(pts), np.inf); lung = np.zeros(len(pts), int); kk = np.zeros(len(pts), int); ss = np.zeros(len(pts))
    for li, nm in enumerate(("lung_left", "lung_right")):
        e = surf[nm]; v = pts - e["c"]; rho = np.linalg.norm(v, axis=1); d = v / np.maximum(rho[:, None], 1e-9); rel = rho / np.maximum(basis(d, e["L"]) @ e["coef"], 1e-6); _, k = tree.query(d)
        upd = rel < best; best[upd] = rel[upd]; lung[upd] = li; kk[upd] = k[upd]; ss[upd] = np.clip(rel[upd], 0, 1)
    return lung, kk, ss


def field_at(surf, pts, U):
    lung, kk, ss = canon(surf, pts); out_ = np.zeros((len(pts), 3))
    for li, nm in enumerate(("lung_left", "lung_right")):
        m = lung == li
        if m.any():
            Un = U[nm]; out_[m] = np.stack([[np.interp(ss[i], S, Un[kk[i], :, j]) for j in range(3)] for i in np.nonzero(m)[0]])
    return out_


def sample_canonical(surf, u_coarse):
    """GPU field (coarse grid, filled) at the canonical nodes of each lung."""
    res = {}
    for nm in ("lung_left", "lung_right"):
        e = surf[nm]; r = basis(D, e["L"]) @ e["coef"]; pts = (e["c"] + (S[None, :, None] * r[:, None, None]) * D[:, None, :]).reshape(-1, 3)
        res[nm] = np.stack([ndi.map_coordinates(u_coarse[..., k], (pts / SPC).T, order=1, mode="nearest") for k in range(3)], 1).reshape(ND, len(S), 3)
    return res


def load_case(kind, c):
    C = Case(c, kind); P = prepare(C); pe, pi = C.landmarks(); name = f"copd_{c:02d}" if kind == "copd" else f"d4_case{c:02d}"
    surf = read_surfaces(f"{R}/{name}_lungsurface_exp.py"); lobes = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
    ve, vi = C.union("exp", lobes).sum(), C.union("insp", lobes).sum(); g = float(np.log(vi / ve)); cz = lambda m: np.argwhere(m).mean(0) * SPW
    liver_dz = float((cz(C.union("insp", ["liver"])) - cz(C.union("exp", ["liver"])))[0]); st_dy = float((cz(C.union("insp", ["sternum"])) - cz(C.union("exp", ["sternum"])))[1])
    rec = dict(kind=kind, c=c, C=C, P=P, pe=pe, pi=pi, surf=surf, x=dict(g=g, liver_dz=liver_dz, sternum_dy=st_dy))
    if kind == "copd" or os.environ.get("TARGET") == "fem":
        if os.environ.get("TARGET") == "fem": ug = np.load(f"{R}/lm_{name}_fem_per_lobe.npz")["u"].astype(np.float32)
        else:
            dvf = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/{name}_dvf_ca3.npy").astype(np.float32)[::F, ::F, ::F]; ug = np.stack([dvf[..., 2], dvf[..., 1], dvf[..., 0]], -1)
        idx = ndi.distance_transform_edt(~P["Mc"], return_indices=True, return_distances=False); rec["ug"] = ug; rec["U"] = sample_canonical(surf, ug[tuple(idx)])
    return rec


REG = {"N": [], "A": ["g"], "B": ["g", "liver_dz", "sternum_dy"], "C": ["liver_dz", "sternum_dy"], "A0": ["g"], "B0": ["g", "liver_dz", "sternum_dy"], "C0": ["liver_dz", "sternum_dy"]}   # names ending in 0: through the origin (no intercept), so zero motion gives zero displacement


def fit_beta(train, names, lam=1.0, origin=False):
    X = np.array([[t["x"][n] for n in names] for t in train]); mu, sd = (np.zeros(X.shape[1]), np.abs(X).mean(0) + 1e-9) if origin else (X.mean(0), X.std(0) + 1e-9); Z = (X - mu) / sd; A = Z if origin else np.c_[np.ones(len(Z)), Z]; B = {}
    for nm in ("lung_left", "lung_right"):
        Y = np.stack([t["U"][nm].reshape(-1) for t in train]); reg = lam * np.eye(A.shape[1]); reg[0, 0] = lam if origin else 0; B[nm] = np.linalg.solve(A.T @ A + reg, A.T @ Y)
    return dict(names=names, mu=mu, sd=sd, B=B, origin=origin)


def predict_U(model, x):
    z = (np.array([x[n] for n in model["names"]]) - model["mu"]) / model["sd"]; a = z if model["origin"] else np.r_[1.0, z]; return {nm: (a @ model["B"][nm]).reshape(ND, len(S), 3) for nm in model["B"]}


def fem_with_boundary(rec, Upred, nu=0.30, full=False):
    """Elastic lung (whole lung, coarse grid) with only the normal component of the predicted displacement imposed on the boundary; tangential motion free (sliding)."""
    M = rec["C"].union("exp", ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"])[::F, ::F, ::F]
    mesh = VoxelElasticMesh(M, SPC, E=1.0, nu=nu); b = mesh.bdry_ids; xb = mesh.node_xyz[b]; nb = mesh.bdry_normals; up = field_at(rec["surf"], xb, Upred)
    sc = mesh.K_diag_scale; wn, wt = 80.0 * sc, 0.05 * sc; I3 = np.eye(3)[None]; nnT = nb[:, :, None] * nb[:, None, :]; Pk = wn * nnT + wt * (I3 - nnT)
    rhs = np.zeros((mesh.nn, 3)); rhs[b] = wn * (nb * up).sum(1, keepdims=True) * nb
    if full: Pk = np.broadcast_to(wn * np.eye(3)[None], (len(b), 3, 3)).copy(); rhs[b] = wn * up      # all three components of the atlas displacement on the boundary, only the interior is solved
    u, _ = mesh.solve(b, Pk, rhs.ravel()); return mesh, u


ONLY = os.environ.get("ONLY_KIND")      # ONLY_KIND=d4 (or copd): load and score one dataset only (needed for ATLAS_FEM)
allr = ([load_case("copd", c) for c in range(1, 11)] if ONLY != "d4" else []) + ([load_case("d4", c) for c in range(1, 11)] if ONLY != "copd" else []); print(f"loaded {len(allr)} cases", flush=True)
tre = lambda r, up: np.linalg.norm(r["pe"] + up - r["pi"], axis=1)
if os.environ.get("ATLAS_FEM"):
    # Anatomy plus physics without an observed driver: the atlas (mean of the other cases' fields in canonical coordinates; regressor N has no observed number, A the lung volume change) gives only the NORMAL displacement of the lung boundary;
    # the patient's own elastic lung (whole lung, coarse grid, Poisson ratio NU, sliding, optional density-dependent E is not used) then decides the tangential slip and the interior. Leave one case out within the dataset.
    NU = float(os.environ.get("NU", 0.30)); res = dict(targets=os.environ.get("TARGET", "dvf"), nu=NU, per_case={})
    for j, rj in enumerate(allr):
        key = f"{rj['kind']}_{rj['c']:02d}"; row = dict(none=st(tre(rj, 0 * rj["pe"]))); train = [r for i, r in enumerate(allr) if i != j and r["kind"] == rj["kind"]]
        for v in ("N", "A"):
            m = fit_beta(train, REG[v]); Up = predict_U(m, rj["x"]); row[f"atlas|{v}"] = st(tre(rj, field_at(rj["surf"], rj["pe"], Up)))
            mesh, u = fem_with_boundary(rj, Up, nu=NU); row[f"atlas+FEM|{v}"] = st(tre(rj, mesh.interp_points(u, rj["pe"])))
            mesh, u = fem_with_boundary(rj, Up, nu=NU, full=True); row[f"atlas+FEMfull|{v}"] = st(tre(rj, mesh.interp_points(u, rj["pe"])))
        m = fit_beta(train, REG["N"]); fld = field_at(rj["surf"], rj["pe"], predict_U(m, rj["x"])); sc = np.linspace(0, 1.6, 17); errs = [float(np.median(tre(rj, a * fld))) for a in sc]; kbest = int(np.argmin(errs))
        lungs = rj["C"].union("exp", ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]); ii = np.argwhere(lungs); ex = (ii.max(0) - ii.min(0) + 1) * SPW
        row["scale_curve"] = dict(scales=[round(float(a), 2) for a in sc], median_error=[round(e, 3) for e in errs]); row["anatomy"] = dict(lung_volume_L=round(float(lungs.sum() * np.prod(SPW) / 1e6), 3), height_mm=round(float(ex[0]), 1), ap_mm=round(float(ex[1]), 1), width_mm=round(float(ex[2]), 1))     # anatomy of the exhale scan only
        row["atlas_N_oracle_scale"] = dict(median=round(errs[kbest], 2), scale=round(float(sc[kbest]), 2))     # error if the amplitude were known exactly (one global scale on the mean field; uses the answer, so a bound, not a method)
        res["per_case"][key] = row; print(key, {k: v["median"] for k, v in row.items() if isinstance(v, dict) and "median" in v}, flush=True)
    res["median_over_cases"] = {k: round(float(np.median([v[k]["median"] for v in res["per_case"].values()])), 2) for k in next(iter(res["per_case"].values())) if isinstance(next(iter(res["per_case"].values()))[k], dict) and "median" in next(iter(res["per_case"].values()))[k]}; print(res["median_over_cases"]); json.dump(res, open(out + ".json", "w"), indent=1); sys.exit(0)
res = dict(targets=os.environ.get("TARGET", "dvf"), regressors=REG, per_case={})
for j, rj in enumerate(allr):
    key = f"{rj['kind']}_{rj['c']:02d}"; row = dict(none=st(tre(rj, 0 * rj["pe"])), x={k: round(v, 3) for k, v in rj["x"].items()})
    sets = {"same_dataset": [r for i, r in enumerate(allr) if i != j and r["kind"] == rj["kind"]], "both_datasets": [r for i, r in enumerate(allr) if i != j], "other_dataset": [r for r in allr if r["kind"] != rj["kind"]]}
    for sn, train in sets.items():
        for v, names in REG.items():
            m = fit_beta(train, names, origin=v.endswith("0")); row[f"{sn}|{v}"] = st(tre(rj, field_at(rj["surf"], rj["pe"], predict_U(m, rj["x"]))))
    res["per_case"][key] = row; print(key, {k: v["median"] for k, v in row.items() if k != "x" and ("B0" in k or "A0" in k or k == "none")}, flush=True)
def med(kind, k): return round(float(np.median([v[k]["median"] for kk, v in res["per_case"].items() if kk.startswith(kind)])), 2)
res["median_over_cases"] = {kind: {k: med(kind, k) for k in next(iter(res["per_case"].values())) if k != "x"} for kind in ("copd", "d4")}
for kind in res["median_over_cases"]: print(kind, res["median_over_cases"][kind], flush=True)
json.dump(res, open(out + ".json", "w"), indent=1)
