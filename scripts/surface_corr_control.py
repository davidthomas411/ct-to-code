"""Non-physical surface correspondence as the competitor of the sliding elastic solve (the tangential part of the boundary motion).

Usage: [KIND=d4] python scripts/surface_corr_control.py CASE [CASE ...]        writes results/surface_corr_<kind>_NN.json; compares with results/interp_control_<kind>_NN.json
Per lobe, every boundary node x of the exhale lobe is mapped to the inhale lobe by a radial correspondence from the lobe centroids: with d the direction from the exhale centroid c_e to x and r_e(d), r_i(d) the radius of the farthest lobe voxel along d
(for the exhale lobe from c_e, for the inhale lobe from its centroid c_i), x' = c_i + (|x - c_e| / r_e(d)) r_i(d) d. This is the star-shaped correspondence of the lung surface programs; it uses no elasticity and no sliding rule.
The interior is filled from these boundary displacements by the same fills as in interp_control.py (thin-plate-spline with smoothing 1e5, and an affine map). Landmarks are assigned to the nearest lobe mesh node.
"""
import sys, os, json, time, numpy as np, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from motion_elastic import VoxelElasticMesh, read_nii, load_landmarks, tre_stats
from native import DIBH, LOBES
R = "results"; f = 3; KIND = os.environ.get("KIND", "copd")
if KIND == "d4":
    from lungmotion import Case, TS4D


def fib(n):
    i = np.arange(n) + 0.5; cz = 1 - 2 * i / n; ph = np.pi * (1 + 5 ** 0.5) * i; s = np.sqrt(1 - cz ** 2); return np.stack([cz, s * np.sin(ph), s * np.cos(ph)], 1)


D = fib(4000); TREE = cKDTree(D); RR = np.arange(0, 300.0, 1.0)


def hull_radius(mask, c, SP):
    P = c[None, None, :] + RR[None, :, None] * D[:, None, :]; idx = (P / SP).reshape(-1, 3).T
    ins = ndi.map_coordinates(mask.astype(np.uint8), idx, order=0, mode="constant").reshape(len(D), len(RR)) > 0
    return (len(RR) - 1 - np.argmax(ins[:, ::-1], axis=1)) * ins.any(1) * 1.0


for case in [int(a) for a in sys.argv[1:]]:
    t0 = time.time(); c_ = f"copd_{case:02d}" if KIND == "copd" else f"d4_case{case:02d}"; pe, pi = load_landmarks(case) if KIND == "copd" else Case(case, "d4").landmarks(); Le, Li = {}, {}
    pe_dir, pi_dir = (f"{DIBH}/seg_copd/{c_}_exp", f"{DIBH}/seg_copd/{c_}_insp") if KIND == "copd" else (f"{TS4D}/seg/case{case:02d}_T50", f"{TS4D}/seg/case{case:02d}_T00")
    for l in LOBES:
        a, SP = read_nii(f"{pe_dir}/{l}.nii.gz"); b, _ = read_nii(f"{pi_dir}/{l}.nii.gz"); Le[l], Li[l] = a > 0, b > 0
    spc = SP * f; best = np.full(len(pe), np.inf); U = {k: np.zeros_like(pe) for k in ("radial_tps", "radial_affine")}; depth = np.zeros(len(pe))
    for l in LOBES:
        me = Le[l][::f, ::f, ::f]
        if me.sum() < 20 or Li[l].sum() < 20: continue
        mesh = VoxelElasticMesh(me, spc, E=1.0, nu=0.30); d, _ = cKDTree(mesh.node_xyz).query(pe); take = d < best; best[take] = d[take]
        if not take.any(): continue
        ce, ci = np.argwhere(Le[l]).mean(0) * SP, np.argwhere(Li[l]).mean(0) * SP; re, ri = hull_radius(Le[l], ce, SP), hull_radius(Li[l], ci, SP)
        b = np.asarray(mesh.bdry_ids); xb = mesh.node_xyz[b]; v = xb - ce; rho = np.linalg.norm(v, axis=1); dirn = v / np.maximum(rho[:, None], 1e-9); k = TREE.query(dirn)[1]
        scale = np.where(re[k] > 1.0, ri[k] / np.maximum(re[k], 1.0), 1.0); xnew = ci + (rho * scale)[:, None] * dirn; ub = xnew - xb; P = pe[take]
        sel = np.arange(0, len(xb), max(1, int(np.ceil(len(xb) / 2500))))
        U["radial_tps"][take] = RBFInterpolator(xb[sel], ub[sel], kernel="thin_plate_spline", degree=1, smoothing=1e5)(P)
        U["radial_affine"][take] = np.c_[P, np.ones(len(P))] @ np.linalg.lstsq(np.c_[xb, np.ones(len(xb))], ub, rcond=None)[0]; depth[take] = cKDTree(xb).query(P)[0]
    res = dict(case=case, kind=KIND, no_registration=tre_stats(np.linalg.norm(pe - pi, axis=1)), seconds=round(time.time() - t0))
    for k in U:
        e = np.linalg.norm(pe + U[k] - pi, axis=1); res[k] = tre_stats(e); res[k + "_depth_ge_10mm"] = tre_stats(e[depth >= 10]) if (depth >= 10).any() else None
    ref = json.load(open(f"{R}/interp_control_{c_}.json")); res["fem_from_interp_control"] = ref["fem"]; res["fem_depth_ge_10mm"] = ref["fem_depth_ge_10mm"]
    json.dump(res, open(f"{R}/surface_corr_{c_}.json", "w"), indent=1); print(case, {k: res[k]["median"] for k in ("no_registration", "radial_tps", "radial_affine")}, "fem", ref["fem"]["median"], res["seconds"], "s", flush=True)
