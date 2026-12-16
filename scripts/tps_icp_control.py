"""Stronger non-physical competitor for the sliding step: non-rigid ICP with thin-plate-spline regularization (TPS-ICP) of each exhale lobe surface to the inhale lobe surface.

Usage: [KIND=d4] python scripts/tps_icp_control.py CASE [CASE ...]        writes results/tps_icp_<kind>_NN.json
Per lobe: start from the centroid translation; repeat 25 times: nearest inhale-surface point for every deformed exhale boundary node (pairs farther than 3 times the median distance are dropped), fit a thin-plate-spline displacement
(scipy RBFInterpolator, linear term) from the ORIGINAL boundary nodes to these targets with smoothing lambda_k (annealed geometrically from 1e6 to LAM_END), update. The final displacement function is applied to the landmarks.
No elasticity, no mass, no sliding rule: tangential correspondence comes only from nearest points under a smoothness prior. LAM_END in {1e5, 1e4, 1e3} is reported for each case (the best single value over cases is the control).
"""
import sys, os, json, time, numpy as np, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from motion_elastic import VoxelElasticMesh, read_nii, load_landmarks, tre_stats
from native import DIBH, LOBES
R = "results"; f = 3; KIND = os.environ.get("KIND", "copd"); ENDS = (1e5, 1e4, 1e3); NIT = 25
if KIND == "d4":
    from lungmotion import Case, TS4D
for case in [int(a) for a in sys.argv[1:]]:
    t0 = time.time(); c_ = f"copd_{case:02d}" if KIND == "copd" else f"d4_case{case:02d}"; pe, pi = load_landmarks(case) if KIND == "copd" else Case(case, "d4").landmarks(); Le, Li = {}, {}
    pe_dir, pi_dir = (f"{DIBH}/seg_copd/{c_}_exp", f"{DIBH}/seg_copd/{c_}_insp") if KIND == "copd" else (f"{TS4D}/seg/case{case:02d}_T50", f"{TS4D}/seg/case{case:02d}_T00")
    for l in LOBES:
        a, SP = read_nii(f"{pe_dir}/{l}.nii.gz"); b, _ = read_nii(f"{pi_dir}/{l}.nii.gz"); Le[l], Li[l] = a > 0, b > 0
    spc = SP * f; best = np.full(len(pe), np.inf); U = {e: np.zeros_like(pe) for e in ENDS}
    for l in LOBES:
        me = Le[l][::f, ::f, ::f]
        if me.sum() < 20 or Li[l].sum() < 20: continue
        mesh = VoxelElasticMesh(me, spc, E=1.0, nu=0.30); d, _ = cKDTree(mesh.node_xyz).query(pe); take = d < best; best[take] = d[take]
        if not take.any(): continue
        xb = mesh.node_xyz[np.asarray(mesh.bdry_ids)]; sel = np.arange(0, len(xb), max(1, int(np.ceil(len(xb) / 1500)))); xs = xb[sel]
        bnd = Li[l] & ~ndi.binary_erosion(Li[l]); T = np.argwhere(bnd) * SP; T = T[::max(1, len(T) // 30000)]; tree = cKDTree(T); shift = np.argwhere(Li[l]).mean(0) * SP - np.argwhere(Le[l]).mean(0) * SP; P = pe[take]
        for lam_end in ENDS:
            lams = np.geomspace(1e6, lam_end, NIT); y = xs + shift; D = None
            for lam in lams:
                dist, j = tree.query(y); keep = dist < 3 * np.median(dist)
                D = RBFInterpolator(xs[keep], (T[j] - xs)[keep], kernel="thin_plate_spline", degree=1, smoothing=lam); y = xs + D(xs)
            U[lam_end][take] = D(P)
    res = dict(case=case, kind=KIND, no_registration=tre_stats(np.linalg.norm(pe - pi, axis=1)), seconds=round(time.time() - t0))
    for e in ENDS: res[f"tps_icp_{e:g}"] = tre_stats(np.linalg.norm(pe + U[e] - pi, axis=1))
    json.dump(res, open(f"{R}/tps_icp_{c_}.json", "w"), indent=1); print(case, {k: res[k]["median"] for k in res if k.startswith(("no_", "tps"))}, res["seconds"], "s", flush=True)
