"""FEM per-lobe sliding motion (motion_elastic.py) as a base field for the learned correction.

Usage: [NU=0.30] [TAG=suffix] python scripts/fem_base.py CASE [CASE ...]      NU: Poisson ratio of the lung body; TAG: suffix for the output names (default none)
Each lobe is a Q1 hexahedral linear-elastic body (Poisson ratio 0.3, 3x coarser than the working grid) whose boundary slides onto the inhale lobe surface (observed inhale lobe masks);
lobes slide against each other. Writes results/lm_copd_NN_fem_per_lobe.npz (u in mm on the coarse grid, filled outside the lobes by the nearest value) and results/fem_copd_NN.json.
"""
import sys, os, json, time, numpy as np, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from motion_elastic import VoxelElasticMesh, solve_iterative_sliding_sdf, read_nii, load_landmarks, tre_stats
from native import DIBH, LOBES
from scipy.spatial import cKDTree
R = "results"; f = 3; NU = float(os.environ.get("NU", 0.30)); TAG = os.environ.get("TAG", ""); KIND = os.environ.get("KIND", "copd")      # KIND=d4: DIR-Lab 4DCT, exhale T50 to inhale T00, TotalSegmentator output under TS4D
if KIND == "d4":
    from lungmotion import Case, TS4D
for case in [int(a) for a in sys.argv[1:]]:
    t0 = time.time(); c_ = f"copd_{case:02d}" if KIND == "copd" else f"d4_case{case:02d}"; pe, pi = load_landmarks(case) if KIND == "copd" else Case(case, "d4").landmarks(); Le, Li = {}, {}
    pe_dir, pi_dir = (f"{DIBH}/seg_copd/{c_}_exp", f"{DIBH}/seg_copd/{c_}_insp") if KIND == "copd" else (f"{TS4D}/seg/case{case:02d}_T50", f"{TS4D}/seg/case{case:02d}_T00")
    for l in LOBES:
        a, SP = read_nii(f"{pe_dir}/{l}.nii.gz"); b, _ = read_nii(f"{pi_dir}/{l}.nii.gz"); Le[l], Li[l] = a > 0, b > 0
    spc = SP * f; shape_c = Le[LOBES[0]][::f, ::f, ::f].shape; u_c = np.zeros(shape_c + (3,), np.float32); cov = np.zeros(shape_c, bool); lobe_u = np.zeros_like(pe); best = np.full(len(pe), np.inf)
    for l in LOBES:
        me = Le[l][::f, ::f, ::f]
        if me.sum() < 20 or Li[l].sum() < 20: continue
        mesh = VoxelElasticMesh(me, spc, E=1.0, nu=NU); ul = solve_iterative_sliding_sdf(mesh, Li[l], SP, n_outer=8, w_norm=80.0, w_tang=0.1)
        ijk = np.argwhere(me); u_c[tuple(ijk.T)] = mesh.interp_points(ul, ijk * spc); cov |= me
        d, _ = cKDTree(mesh.node_xyz).query(pe); take = d < best; best[take] = d[take]; lobe_u[take] = mesh.interp_points(ul, pe[take])
    idx = ndi.distance_transform_edt(~cov, return_indices=True, return_distances=False); u_f = u_c[tuple(idx)]
    e = np.linalg.norm(pe + lobe_u - pi, axis=1); res = dict(case=case, poisson_ratio=NU, per_lobe_fem_sliding=tre_stats(e), no_registration=tre_stats(np.linalg.norm(pe - pi, axis=1)), seconds=round(time.time() - t0))
    np.savez_compressed(f"{R}/lm_{c_}_fem_per_lobe{TAG}.npz", u=u_f.astype(np.float16), mask=cov); json.dump(res, open(f"{R}/fem_{c_}{TAG}.json", "w"), indent=1); print(case, res["per_lobe_fem_sliding"], res["seconds"], "s", flush=True)
