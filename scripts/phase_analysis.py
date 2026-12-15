"""DIR-Lab 4DCT intermediate phases: model accuracy and parameters across the breathing cycle.

Usage: python scripts/phase_analysis.py out_prefix
Reference = T50 (end exhale). For each case and each phase k in T00, T10, T20, T30, T40 (the phases with landmarks):
  FEM per lobe   each exhale lobe slides onto the observed lobe of phase k (motion_elastic.py), scored on the 75 landmarks of Sampled4D
  atlas          prediction without the phase-k lobes: displacement atlas in the canonical lung frame, regression through the origin on g = log(lung volume at phase k / at T50),
                 trained on the FEM fields of the other 9 cases at all their phases (leave one case out)
  parameters     g, vertical liver shift and anterior sternum shift relative to T50
Writes <out>.json and <out>.png.
"""
import sys, os, json, time, numpy as np, scipy.ndimage as ndi, SimpleITK as sitk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import dirlab4d as D4
from motion_elastic import VoxelElasticMesh, solve_iterative_sliding_sdf, read_nii, tre_stats
from native import LOBES
from sh import fib, basis, read_surfaces
from scipy.spatial import cKDTree
from local_config import TS4D
out = sys.argv[1]; R = "results"; F = 3; PH = [0, 10, 20, 30, 40]; SPW = np.array([2.0, 1.5, 1.5]); ND, S = 600, np.array([0.15, 0.3, 0.45, 0.6, 0.72, 0.84, 0.95]); DIRS = fib(ND); tree = cKDTree(DIRS)


def lm_mm(c, ph):
    nz = D4.load(c, 50).shape[0]; sc = D4.SPACING[c]; p = D4.landmarks(c, ph, sampled=True); return np.stack([(nz - p[:, 2]) * 2.5, (p[:, 1] - 1) * sc, (p[:, 0] - 1) * sc], 1)


def seg(c, ph, n):
    f = f"{TS4D}/seg/case{c:02d}_T{ph:02d}/{n}.nii.gz"; return (sitk.GetArrayFromImage(sitk.ReadImage(f)) > 0) if os.path.exists(f) else None


def canon(surf, pts):
    best = np.full(len(pts), np.inf); lung = np.zeros(len(pts), int); kk = np.zeros(len(pts), int); ss = np.zeros(len(pts))
    for li, nm in enumerate(("lung_left", "lung_right")):
        e = surf[nm]; v = pts - e["c"]; rho = np.linalg.norm(v, axis=1); d = v / np.maximum(rho[:, None], 1e-9); rel = rho / np.maximum(basis(d, e["L"]) @ e["coef"], 1e-6); _, k = tree.query(d)
        upd = rel < best; best[upd] = rel[upd]; lung[upd] = li; kk[upd] = k[upd]; ss[upd] = np.clip(rel[upd], 0, 1)
    return lung, kk, ss


def field_at(surf, pts, U):
    lung, kk, ss = canon(surf, pts); o = np.zeros((len(pts), 3))
    for li, nm in enumerate(("lung_left", "lung_right")):
        for i in np.nonzero(lung == li)[0]: o[i] = [np.interp(ss[i], S, U[nm][kk[i], :, j]) for j in range(3)]
    return o


def sample_canonical(surf, u, spc):
    res = {}
    for nm in ("lung_left", "lung_right"):
        e = surf[nm]; r = basis(DIRS, e["L"]) @ e["coef"]; pts = (e["c"] + (S[None, :, None] * r[:, None, None]) * DIRS[:, None, :]).reshape(-1, 3)
        res[nm] = np.stack([ndi.map_coordinates(u[..., k], (pts / spc).T, order=1, mode="nearest") for k in range(3)], 1).reshape(ND, len(S), 3)
    return res


rows = {}; t0 = time.time()
for c in range(1, 11):
    Le = {}
    for l in LOBES: a, SP = read_nii(f"{TS4D}/seg/case{c:02d}_T50/{l}.nii.gz"); Le[l] = a > 0
    spc = SP * F; meshes = {l: VoxelElasticMesh(Le[l][::F, ::F, ::F], spc, E=1.0, nu=0.30) for l in LOBES}; ref = lm_mm(c, 50); surf = read_surfaces(f"{R}/d4_case{c:02d}_lungsurface_exp.py")
    cov = np.zeros(Le[LOBES[0]][::F, ::F, ::F].shape, bool)
    for l in LOBES: cov |= Le[l][::F, ::F, ::F]
    idx = ndi.distance_transform_edt(~cov, return_indices=True, return_distances=False); vol50 = sum(Le[l].sum() for l in LOBES); cz = lambda m: np.argwhere(m).mean(0) * SPW
    liver50, stern50 = cz(seg(c, 50, "liver")), cz(seg(c, 50, "sternum")); rows[c] = {}
    for ph in PH:
        Lk = {l: seg(c, ph, l) for l in LOBES}; pk = lm_mm(c, ph); uc = np.zeros(cov.shape + (3,), np.float32); lu = np.zeros_like(ref); best = np.full(len(ref), np.inf)
        for l in LOBES:
            m = meshes[l]; ul = solve_iterative_sliding_sdf(m, Lk[l], SP, n_outer=8, w_norm=80.0, w_tang=0.1); ijk = np.argwhere(Le[l][::F, ::F, ::F]); uc[tuple(ijk.T)] = m.interp_points(ul, ijk * spc)
            d, _ = cKDTree(m.node_xyz).query(ref); t = d < best; best[t] = d[t]; lu[t] = m.interp_points(ul, ref[t])
        ufull = uc[tuple(idx)]; g = float(np.log(sum(Lk[l].sum() for l in LOBES) / vol50))
        rows[c][ph] = dict(none=tre_stats(np.linalg.norm(ref - pk, axis=1)), fem=tre_stats(np.linalg.norm(ref + lu - pk, axis=1)), g=g, liver_dz=float((cz(seg(c, ph, "liver")) - liver50)[0]), sternum_dy=float((cz(seg(c, ph, "sternum")) - stern50)[1]),
                           U=sample_canonical(surf, ufull, spc), surf=surf, ref=ref, pk=pk)
    print("case", c, {ph: (rows[c][ph]["none"]["median"], rows[c][ph]["fem"]["median"]) for ph in PH}, f"{time.time() - t0:.0f}s", flush=True)
# atlas through the origin on g, trained on the other nine cases at all their phases
for c in range(1, 11):
    train = [(rows[o][ph]["g"], rows[o][ph]["U"]) for o in range(1, 11) if o != c for ph in PH]; g = np.array([t[0] for t in train]); den = float((g ** 2).sum() + 1e-6); B = {}
    for nm in ("lung_left", "lung_right"): B[nm] = sum(gi * U[nm] for gi, U in train) / den
    for ph in PH:
        r = rows[c][ph]; Up = {nm: r["g"] * B[nm] for nm in B}; r["atlas"] = tre_stats(np.linalg.norm(r["ref"] + field_at(r["surf"], r["ref"], Up) - r["pk"], axis=1))
res = {str(c): {str(ph): {k: v for k, v in rows[c][ph].items() if k in ("none", "fem", "atlas", "g", "liver_dz", "sternum_dy")} for ph in PH} for c in rows}
med = lambda ph, k: round(float(np.median([rows[c][ph][k]["median"] for c in rows])), 2)
res["median_over_cases_by_phase"] = {f"T{ph:02d}": {k: med(ph, k) for k in ("none", "fem", "atlas")} for ph in PH}; print(res["median_over_cases_by_phase"])
json.dump(res, open(out + ".json", "w"), indent=1)
fig, ax = plt.subplots(1, 4, figsize=(20, 4.8)); xs = np.arange(len(PH)); lab = [f"T{p:02d}" for p in PH]
for c in rows:
    ax[0].plot(xs, [rows[c][p]["g"] for p in PH], "-o", ms=3, label=f"case {c}"); ax[1].plot(xs, [rows[c][p]["liver_dz"] for p in PH], "-o", ms=3); ax[2].plot(xs, [rows[c][p]["sternum_dy"] for p in PH], "-o", ms=3)
for a, t in zip(ax[:3], ("log lung volume relative to T50", "liver centroid shift, z, mm", "sternum centroid shift, y, mm (negative = anterior)")): a.set_xticks(xs); a.set_xticklabels(lab); a.set_title(t, fontsize=10)
ax[0].legend(fontsize=6, ncol=2)
nn = np.array([[rows[c][p]["none"]["median"], rows[c][p]["fem"]["median"], rows[c][p]["atlas"]["median"]] for c in rows for p in PH]); ax[3].scatter(nn[:, 0], nn[:, 1], s=14, label="FEM per lobe (observed lobes)"); ax[3].scatter(nn[:, 0], nn[:, 2], s=14, label="atlas from volume change"); ax[3].plot([0, nn[:, 0].max()], [0, nn[:, 0].max()], "k:", lw=0.8)
ax[3].set_xlabel("median error without registration, mm"); ax[3].set_ylabel("median error of the model, mm"); ax[3].legend(fontsize=8); ax[3].set_title("Each point: one case and phase (75 landmarks)", fontsize=10)
fig.suptitle("DIR-Lab 4DCT: parameters across the phases from end inhale (T00) to end exhale (T50), and model accuracy against motion amplitude"); fig.tight_layout(); fig.savefig(out + ".png", dpi=70); print("wrote", out)
