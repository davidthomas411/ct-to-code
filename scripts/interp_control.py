"""Control for the elastic lung model: same boundary displacements, non-physical interior.

Usage: [KIND=d4] python scripts/interp_control.py CASE [CASE ...]        writes results/interp_control_<kind>_NN.json
Per lobe the sliding elastic solve of fem_base.py gives nodal displacements. Controls use only the displacements of that lobe's boundary nodes (including the tangential slip the solve found) and fill the interior without physics:
  rbf_s*  thin-plate-spline radial basis interpolation, smoothing 0, 1e3, 1e5, 1e7, over all boundary nodes (at most 2,500 per lobe, taken at a regular stride; scipy RBFInterpolator, linear polynomial term). A first version used only the 150 nearest boundary nodes and extrapolated badly into the interior (8 to 12 mm); it was replaced because it is a weak control
  affine  one affine map per lobe fitted to the boundary displacements by least squares
  *_normal_only  the same two fits (affine, smoothing 1e5) using only the normal component of the boundary displacement, so the tangential slip found by the elastic solve is not given to the control
  fem     the elastic solution itself (as in fem_base.py)
The boundary displacements of the first controls come from the elastic solve (normal part imposed by the observed inhale surface, tangential part found by elasticity), so those controls receive the elastic slip.
Landmarks are assigned to the nearest lobe mesh node, as in fem_base.py. Errors are landmark errors in mm; also split by depth (distance to the nearest boundary node): under 10 mm and 10 mm or more.
If the elastic interior is better than the interpolation of the same boundary data, the physics adds information in the interior; if equal, the result comes from the boundary data.
"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from motion_elastic import VoxelElasticMesh, solve_iterative_sliding_sdf, read_nii, load_landmarks, tre_stats
from native import DIBH, LOBES
R = "results"; f = 3; KIND = os.environ.get("KIND", "copd")
if KIND == "d4":
    from lungmotion import Case, TS4D
for case in [int(a) for a in sys.argv[1:]]:
    t0 = time.time(); c_ = f"copd_{case:02d}" if KIND == "copd" else f"d4_case{case:02d}"; pe, pi = load_landmarks(case) if KIND == "copd" else Case(case, "d4").landmarks(); Le, Li = {}, {}
    pe_dir, pi_dir = (f"{DIBH}/seg_copd/{c_}_exp", f"{DIBH}/seg_copd/{c_}_insp") if KIND == "copd" else (f"{TS4D}/seg/case{case:02d}_T50", f"{TS4D}/seg/case{case:02d}_T00")
    for l in LOBES:
        a, SP = read_nii(f"{pe_dir}/{l}.nii.gz"); b, _ = read_nii(f"{pi_dir}/{l}.nii.gz"); Le[l], Li[l] = a > 0, b > 0
    spc = SP * f; best = np.full(len(pe), np.inf); SM = (0.0, 1e3, 1e5, 1e7); U = {k: np.zeros_like(pe) for k in ["fem", "affine"] + [f"rbf_s{m:g}" for m in SM] + ["affine_normal_only", "rbf_s1e+05_normal_only"]}; depth = np.zeros(len(pe))
    for l in LOBES:
        me = Le[l][::f, ::f, ::f]
        if me.sum() < 20 or Li[l].sum() < 20: continue
        mesh = VoxelElasticMesh(me, spc, E=1.0, nu=0.30); ul = solve_iterative_sliding_sdf(mesh, Li[l], SP, n_outer=8, w_norm=80.0, w_tang=0.1)
        d, _ = cKDTree(mesh.node_xyz).query(pe); take = d < best; best[take] = d[take]
        if not take.any(): continue
        b = np.asarray(mesh.bdry_ids); xb, ub = mesh.node_xyz[b], ul[b]; P = pe[take]
        U["fem"][take] = mesh.interp_points(ul, P)
        sel = np.arange(0, len(xb), max(1, int(np.ceil(len(xb) / 2500))))
        for m in SM: U[f"rbf_s{m:g}"][take] = RBFInterpolator(xb[sel], ub[sel], kernel="thin_plate_spline", degree=1, smoothing=m)(P)
        nb = np.asarray(mesh.bdry_normals); un = (ub * nb).sum(1, keepdims=True) * nb        # normal component only: the tangential slip found by the elastic solve is dropped
        U["rbf_s1e+05_normal_only"][take] = RBFInterpolator(xb[sel], un[sel], kernel="thin_plate_spline", degree=1, smoothing=1e5)(P)
        An = np.c_[xb, np.ones(len(xb))]; U["affine_normal_only"][take] = np.c_[P, np.ones(len(P))] @ np.linalg.lstsq(An, un, rcond=None)[0]
        A = np.c_[xb, np.ones(len(xb))]; W = np.linalg.lstsq(A, ub, rcond=None)[0]; U["affine"][take] = np.c_[P, np.ones(len(P))] @ W
        depth[take] = cKDTree(xb).query(P)[0]
    res = dict(case=case, kind=KIND, no_registration=tre_stats(np.linalg.norm(pe - pi, axis=1)), landmarks=int(len(pe)), seconds=round(time.time() - t0))
    for k in U:
        e = np.linalg.norm(pe + U[k] - pi, axis=1); res[k] = tre_stats(e); res[k + "_depth_lt_10mm"] = tre_stats(e[depth < 10]) if (depth < 10).any() else None; res[k + "_depth_ge_10mm"] = tre_stats(e[depth >= 10]) if (depth >= 10).any() else None
    res["landmarks_depth_lt_10mm"] = int((depth < 10).sum())
    json.dump(res, open(f"{R}/interp_control_{c_}.json", "w"), indent=1); print(case, {k: res[k]["median"] for k in ["no_registration"] + list(U)}, "deep:", {k: (res[k + "_depth_ge_10mm"] or {}).get("median") for k in U}, res["seconds"], "s", flush=True)
