"""FEM per-lobe sliding motion (motion_elastic.py) as a base field for the learned correction.

Usage: [NU=0.30] [EXP_N=0] [TAG=suffix] python scripts/fem_base.py CASE [CASE ...]      EXP_N: E per element proportional to (exhale density / lobe median density)^EXP_N, density = (1000 + HU) / 1000 of the exhale CT (COPDgene working grid, or the 4DCT T50 CT under TS4D/ct); 0 is homogeneous      NU: Poisson ratio of the lung body; TAG: suffix for the output names (default none)
Each lobe is a Q1 hexahedral linear-elastic body (Poisson ratio 0.3, 3x coarser than the working grid) whose boundary slides onto the inhale lobe surface (observed inhale lobe masks);
lobes slide against each other. Writes results/lm_copd_NN_fem_per_lobe.npz (u in mm on the coarse grid, filled outside the lobes by the nearest value) and results/fem_copd_NN.json.
"""
import sys, os, json, time, numpy as np, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from motion_elastic import VoxelElasticMesh, solve_iterative_sliding_sdf, read_nii, load_landmarks, tre_stats
from native import DIBH, LOBES
from scipy.spatial import cKDTree
R = "results"; f = 3; NU = float(os.environ.get("NU", 0.30)); EXP_N = float(os.environ.get("EXP_N", 0)); TAG = os.environ.get("TAG", ""); KIND = os.environ.get("KIND", "copd")      # KIND=d4: DIR-Lab 4DCT, exhale T50 to inhale T00, TotalSegmentator output under TS4D
if KIND == "d4":
    from lungmotion import Case, TS4D
import SimpleITK as sitk


def elem_scale_from_ct(me, f):
    """E factor per active coarse element: (mean density of the block / median over the lobe)^EXP_N, density (1000 + HU) / 1000 of the exhale CT, clipped to 0.2 to 5."""
    rho = np.clip((1000.0 + CT_E) / 1000.0, 0.02, 0.6); n = [(s // f) * f for s in rho.shape]; blk = rho[:n[0], :n[1], :n[2]].reshape(n[0] // f, f, n[1] // f, f, n[2] // f, f).mean((1, 3, 5)); rc = np.zeros(me.shape, np.float32)
    z, y, x = [min(a, b) for a, b in zip(me.shape, blk.shape)]; rc[:z, :y, :x] = ndi.gaussian_filter(blk, 1.0)[:z, :y, :x]; v = rc[me]
    return np.clip((np.maximum(v, 1e-3) / np.median(v)) ** EXP_N, 0.2, 5.0)


for case in [int(a) for a in sys.argv[1:]]:
    if EXP_N: CT_E = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/copd_{case:02d}_exp.nii.gz" if KIND == "copd" else f"{TS4D}/ct/case{case:02d}_T50.nii.gz")).astype(np.float32)
    t0 = time.time(); c_ = f"copd_{case:02d}" if KIND == "copd" else f"d4_case{case:02d}"; pe, pi = load_landmarks(case) if KIND == "copd" else Case(case, "d4").landmarks(); Le, Li = {}, {}
    pe_dir, pi_dir = (f"{DIBH}/seg_copd/{c_}_exp", f"{DIBH}/seg_copd/{c_}_insp") if KIND == "copd" else (f"{TS4D}/seg/case{case:02d}_T50", f"{TS4D}/seg/case{case:02d}_T00")
    for l in LOBES:
        a, SP = read_nii(f"{pe_dir}/{l}.nii.gz"); b, _ = read_nii(f"{pi_dir}/{l}.nii.gz"); Le[l], Li[l] = a > 0, b > 0
    spc = SP * f; shape_c = Le[LOBES[0]][::f, ::f, ::f].shape; u_c = np.zeros(shape_c + (3,), np.float32); cov = np.zeros(shape_c, bool); lobe_u = np.zeros_like(pe); best = np.full(len(pe), np.inf)
    for l in LOBES:
        me = Le[l][::f, ::f, ::f]
        if me.sum() < 20 or Li[l].sum() < 20: continue
        es = None
        if EXP_N:
            es = elem_scale_from_ct(me, f)
        mesh = VoxelElasticMesh(me, spc, E=1.0, nu=NU, elem_scale=es); ul = solve_iterative_sliding_sdf(mesh, Li[l], SP, n_outer=8, w_norm=80.0, w_tang=0.1)
        ijk = np.argwhere(me); u_c[tuple(ijk.T)] = mesh.interp_points(ul, ijk * spc); cov |= me
        d, _ = cKDTree(mesh.node_xyz).query(pe); take = d < best; best[take] = d[take]; lobe_u[take] = mesh.interp_points(ul, pe[take])
    idx = ndi.distance_transform_edt(~cov, return_indices=True, return_distances=False); u_f = u_c[tuple(idx)]
    e = np.linalg.norm(pe + lobe_u - pi, axis=1); res = dict(case=case, poisson_ratio=NU, density_exponent=EXP_N, per_lobe_fem_sliding=tre_stats(e), no_registration=tre_stats(np.linalg.norm(pe - pi, axis=1)), seconds=round(time.time() - t0))
    np.savez_compressed(f"{R}/lm_{c_}_fem_per_lobe{TAG}.npz", u=u_f.astype(np.float16), mask=cov); json.dump(res, open(f"{R}/fem_{c_}{TAG}.json", "w"), indent=1); print(case, res["per_lobe_fem_sliding"], res["seconds"], "s", flush=True)
