"""Controlled 20-case physics comparison (10 COPDgene + 10 DIR-Lab 4DCT):
Does elasticity + continuum physics add value when vessel trees & 5-lobe fissures are included?

Implements STATUS.md Next #1 & #2 with fixed pre-chosen hyperparameters (no per-case tuning):
  1. no_registration      : static landmarks
  2. tps_icp_surface      : non-physical per-lobe thin-plate-spline ICP on surfaces (lam_end = 1e4)
  3. fem_surface_homog    : sliding linear elastic Q1 Voxel-FEM per lobe (nu = 0.30, n = 0)
  4. fem_surface_nm2      : density-dependent E ~ rho^(-2) sliding Voxel-FEM per lobe (tested out-of-cohort on 4DCT)
  5. em_tps_vessels       : TPS-ICP + identical 5-lobe fissures + identical annealed CPD/Sinkhorn vessel matching
  6. em_fem_vessels       : sliding Q1 Voxel-FEM + identical 5-lobe fissures + identical annealed vessel matching

Evaluates BOTH 300-landmark TRE AND interior 3D physical deformation checks inside all 5 lobes:
  - % folded voxels (J = det(I + grad u) <= 0)
  - |mean(J) - V_insp / V_exp| volume conservation mismatch
  - Inhale mass-conservation HU RMSE & regional J correlation (corr(J, J_HU))

Usage:
  python scripts/tps_icp_vessel_control.py [OUT_PNG] [WORKERS]
"""
import os, sys, json, time, pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import scipy.ndimage as ndi
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from local_config import DIBH, TS4D
from native import LOBES
from dirlab4d_native import load_landmarks_300, SPECS_4DCT
from motion_elastic import (
    VoxelElasticMesh, solve_iterative_sliding_sdf, read_nii, load_landmarks, tre_stats,
)
from vessel_match import load_vessel_tree, extract_keypoints, assign_points_to_lobes, soft_match_step, match_region
from run_4dct_case import extract_vessels_ct

OUT_JSON = os.path.join(os.path.dirname(__file__), "..", "results", "tps_icp_vessel_control.json")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "tps_fem_ctrl_cache")


def _load_d4_landmarks_ts4d(case):
    p0_raw, p5_raw, _, _ = load_landmarks_300(case)
    z_max_mm = (SPECS_4DCT[case]["nz"] - 1) * 2.5
    pe = p5_raw.copy()
    pe[:, 0] = z_max_mm - pe[:, 0]
    pi = p0_raw.copy()
    pi[:, 0] = z_max_mm - pi[:, 0]
    return pe, pi


def _load_or_extract_trees(kind, case, ct_e, ct_i, Le, Li, sp):
    if kind == "copd":
        c_ = f"copd_{case:02d}"
        for base in (os.path.join(os.path.dirname(__file__), "..", "results"), r"d:\Thomas-lab\ct-to-code\results"):
            fe, fi = os.path.join(base, f"{c_}_exp_tree.py"), os.path.join(base, f"{c_}_insp_tree.py")
            if os.path.exists(fe) and os.path.exists(fi):
                return load_vessel_tree(fe), load_vessel_tree(fi)
    else:
        tree_cache = os.path.join(CACHE_DIR, f"d4_case{case:02d}_trees.pkl")
        if os.path.exists(tree_cache):
            with open(tree_cache, "rb") as fh:
                return pickle.load(fh)
    L_e = Le[LOBES[0]] | Le[LOBES[1]]
    R_e = Le[LOBES[2]] | Le[LOBES[3]] | Le[LOBES[4]]
    L_i = Li[LOBES[0]] | Li[LOBES[1]]
    R_i = Li[LOBES[2]] | Li[LOBES[3]] | Li[LOBES[4]]
    te = extract_vessels_ct(ct_e, L_e, R_e, sp, target_vox=1.5)
    ti = extract_vessels_ct(ct_i, L_i, R_i, sp, target_vox=1.5)
    if kind == "d4":
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = os.path.join(CACHE_DIR, f"d4_case{case:02d}_trees.{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump((te, ti), fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, os.path.join(CACHE_DIR, f"d4_case{case:02d}_trees.pkl"))
    return te, ti


def _tps_icp_and_vessel_lobe(mesh, li_mask, sp_full, xe, re, te, xi, ri, ti, lam_end=1e4):
    """Per-lobe non-physical TPS-ICP surface baseline + annealed EM-TPS vessel-constrained fit."""
    xb = mesh.node_xyz[np.asarray(mesh.bdry_ids)]
    sel = np.arange(0, len(xb), max(1, int(np.ceil(len(xb) / 1400))))
    xs = xb[sel]
    bnd = li_mask & ~ndi.binary_erosion(li_mask)
    T = np.argwhere(bnd) * sp_full
    T = T[::max(1, len(T) // 30000)]
    tree = cKDTree(T)
    shift = np.argwhere(li_mask).mean(0) * sp_full - mesh.node_xyz.mean(0)

    y = xs + shift
    D_surf = None
    for lam in np.geomspace(1e6, lam_end, 25):
        dist, j = tree.query(y)
        keep = dist < 3.0 * max(float(np.median(dist)), 0.5)
        if keep.sum() < 12:
            keep = np.ones(len(dist), dtype=bool)
        D_surf = RBFInterpolator(xs[keep], (T[j] - xs)[keep], kernel="thin_plate_spline", degree=1, smoothing=float(lam))
        y = xs + D_surf(xs)

    if len(xe) < 5 or len(xi) < 5:
        return D_surf, D_surf

    # Deduplicate vessel keypoints closer than 0.4 mm so RBF system is always well-conditioned
    kp_tree = cKDTree(xe)
    keep_kp = np.ones(len(xe), dtype=bool)
    for k_i in range(len(xe)):
        if not keep_kp[k_i]:
            continue
        for nb in kp_tree.query_ball_point(xe[k_i], 0.4):
            if nb > k_i:
                keep_kp[nb] = False
    xe, re, te = xe[keep_kp], re[keep_kp], te[keep_kp]

    sigmas = (14.0, 9.0, 6.0, 4.0, 2.8, 2.0)
    w_schedule = (0.6, 1.2, 2.2, 3.5, 5.0, 6.5)
    D_cur = D_surf
    for sig, wv_mult in zip(sigmas, w_schedule):
        ye = xe + D_cur(xe)
        z_tgt, conf = soft_match_step(ye, re, te, xi, ri, ti, sigma_mm=sig, sigma_r=0.9, max_mahal=2.8)
        u_kp = z_tgt - xe
        good = conf > 0.45

        y_bdry = xs + D_cur(xs)
        dist, j = tree.query(y_bdry)
        keep_b = dist < 3.0 * max(float(np.median(dist)), 0.5)
        if good.any():
            d_kv, _ = cKDTree(xe[good]).query(xs)
            keep_b &= (d_kv > 0.5)
        if keep_b.sum() < 12:
            keep_b = np.ones(len(xs), dtype=bool)

        xb_use = xs[keep_b]
        ub_tgt = T[j[keep_b]] - xb_use
        sb_vec = np.full(len(xb_use), float(lam_end), dtype=np.float64)

        if good.any():
            xv_use = xe[good]
            uv_tgt = u_kp[good]
            sv_vec = float(lam_end) / np.maximum(wv_mult * (conf[good] ** 2), 0.05)
            X_fit = np.vstack([xb_use, xv_use])
            U_raw = np.vstack([ub_tgt, uv_tgt])
            smooth = np.concatenate([sb_vec, sv_vec])
        else:
            X_fit = xb_use
            U_raw = ub_tgt
            smooth = sb_vec

        U_damped = 0.15 * D_cur(X_fit) + 0.85 * U_raw
        D_cur = RBFInterpolator(X_fit, U_damped, kernel="thin_plate_spline", degree=1, smoothing=smooth)

    return D_surf, D_cur


def _lobe_physics_samples(me, mesh, u_nodes, ct_e, ct_i, li_mask, sp_full, sp_c, f=3):
    """Evaluate Jacobian J = det(I + grad u) and inhale mass-conservation HU consistency inside interior coarse voxels."""
    # Only include nodes inside active lobe mask `me` (node grid shape is `me.shape + 1`)
    node_grid = np.zeros(tuple(s + 1 for s in me.shape) + (3,), dtype=np.float64)
    node_valid = np.zeros(tuple(s + 1 for s in me.shape), dtype=bool)
    ni, nj, nk = mesh.node_ijk.T
    node_grid[ni, nj, nk] = u_nodes
    node_valid[ni, nj, nk] = True

    interior = (
        node_valid[1:-1, 1:-1, 1:-1]
        & node_valid[:-2, 1:-1, 1:-1] & node_valid[2:, 1:-1, 1:-1]
        & node_valid[1:-1, :-2, 1:-1] & node_valid[1:-1, 2:, 1:-1]
        & node_valid[1:-1, 1:-1, :-2] & node_valid[1:-1, 1:-1, 2:]
    )
    if interior.sum() < 5:
        return None
    ii, jj, kk = np.nonzero(interior)
    ii += 1; jj += 1; kk += 1
    F = np.zeros((len(ii), 3, 3), dtype=np.float64)
    F[:, :, 0] = (node_grid[ii + 1, jj, kk] - node_grid[ii - 1, jj, kk]) / (2.0 * sp_c[0])
    F[:, :, 1] = (node_grid[ii, jj + 1, kk] - node_grid[ii, jj - 1, kk]) / (2.0 * sp_c[1])
    F[:, :, 2] = (node_grid[ii, jj, kk + 1] - node_grid[ii, jj, kk - 1]) / (2.0 * sp_c[2])
    F += np.eye(3)[None, :, :]
    J = np.linalg.det(F)

    xyz_e = np.stack([(ii - 0.5) * sp_c[0], (jj - 0.5) * sp_c[1], (kk - 0.5) * sp_c[2]], axis=1)
    xyz_i = xyz_e + node_grid[ii, jj, kk]
    hu_e = ndi.map_coordinates(ct_e, (xyz_e / sp_full[None, :]).T, order=1, mode="nearest")
    hu_i = ndi.map_coordinates(ct_i, (xyz_i / sp_full[None, :]).T, order=1, mode="nearest")
    li_hit = ndi.map_coordinates(li_mask.astype(np.float32), (xyz_i / sp_full[None, :]).T, order=0, mode="nearest") > 0.5
    v_ratio = float(li_mask.sum()) / max(float(me.sum()) * (f ** 3), 1.0)
    return dict(J=J, hu_e=hu_e, hu_i=hu_i, li_hit=li_hit, v_ratio=v_ratio)


def _summarize_phys(samples_list):
    if not samples_list:
        return dict(fold_pct=0.0, j_vol_err=None, mass_hu_rmse=None, j_hu_corr=None)
    J = np.concatenate([s["J"] for s in samples_list])
    hu_e = np.concatenate([s["hu_e"] for s in samples_list])
    hu_i = np.concatenate([s["hu_i"] for s in samples_list])
    hit = np.concatenate([s["li_hit"] for s in samples_list])
    fold_pct = round(100.0 * float((J <= 0.0).mean()), 3)
    # Volume conservation against true inhale/exhale mask ratio
    vr = np.mean([s["v_ratio"] for s in samples_list])
    j_mean_err = round(abs(float(np.clip(J, 0.25, 4.0).mean()) - vr), 4)
    # Mass conservation in parenchymal voxels (< -350 HU) inside true inhale lung
    par = hit & (hu_e < -350.0) & (hu_i < -350.0) & (J > 0.1)
    if par.sum() < 20:
        return dict(fold_pct=fold_pct, j_vol_err=j_mean_err, mass_hu_rmse=None, j_hu_corr=None)
    hu_pred = (1000.0 + hu_e[par]) / np.clip(J[par], 0.35, 3.5) - 1000.0
    rmse_hu = round(float(np.sqrt(np.mean((hu_pred - hu_i[par]) ** 2))), 1)
    j_hu = (1000.0 + hu_e[par]) / np.maximum(1000.0 + hu_i[par], 25.0)
    corr = round(float(np.corrcoef(np.clip(J[par], 0.4, 3.0), np.clip(j_hu, 0.4, 3.0))[0, 1]), 3)
    return dict(fold_pct=fold_pct, j_vol_err=j_mean_err, mass_hu_rmse=rmse_hu, j_hu_corr=corr)


def run_one_case(task):
    kind, case = task
    t0 = time.time()
    c_ = f"copd_{case:02d}" if kind == "copd" else f"d4_case{case:02d}"
    save_vis = c_ in ("copd_01", "d4_case08")
    cache_json = os.path.join(CACHE_DIR, f"{c_}.json")
    cache_vis = os.path.join(CACHE_DIR, f"{c_}_vis.npz")
    if os.environ.get("RERUN_CTRL") != "1" and os.path.exists(cache_json) and (not save_vis or os.path.exists(cache_vis)):
        with open(cache_json, "r") as fh:
            out = json.load(fh)
        if save_vis:
            with np.load(cache_vis) as z:
                out["_vis"] = {k: z[k].copy() for k in z.files}
        return out
    f = 3
    pe, pi = load_landmarks(case) if kind == "copd" else _load_d4_landmarks_ts4d(case)
    pe_dir, pi_dir = (f"{DIBH}/seg_copd/{c_}_exp", f"{DIBH}/seg_copd/{c_}_insp") if kind == "copd" else (f"{TS4D}/seg/case{case:02d}_T50", f"{TS4D}/seg/case{case:02d}_T00")
    ct_e = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/{c_}_exp.nii.gz" if kind == "copd" else f"{TS4D}/ct/case{case:02d}_T50.nii.gz")).astype(np.float32)
    ct_i = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/{c_}_insp.nii.gz" if kind == "copd" else f"{TS4D}/ct/case{case:02d}_T00.nii.gz")).astype(np.float32)

    Le, Li, SP = {}, {}, None
    for l in LOBES:
        a, SP = read_nii(f"{pe_dir}/{l}.nii.gz")
        b, _ = read_nii(f"{pi_dir}/{l}.nii.gz")
        Le[l], Li[l] = a > 0, b > 0
    spc = SP * f

    te_all, ti_all = _load_or_extract_trees(kind, case, ct_e, ct_i, Le, Li, SP)
    kp_e, kp_i = {}, {}
    for side in ("left", "right"):
        side_lobes = [l for l in LOBES if l.endswith(side)]
        xe, re, te, _ = extract_keypoints(te_all[side], r_min=1.20, sample_step_mm=4.5, max_pts=2800)
        xi, ri, ti, _ = extract_keypoints(ti_all[side], r_min=1.20, sample_step_mm=4.5, max_pts=3200)
        em = assign_points_to_lobes(xe, {l: Le[l] for l in side_lobes}, SP)
        im = assign_points_to_lobes(xi, {l: Li[l] for l in side_lobes}, SP)
        for l in side_lobes:
            kp_e[l] = (xe[em[l]], re[em[l]], te[em[l]])
            kp_i[l] = (xi[im[l]], ri[im[l]], ti[im[l]])

    rho = np.clip((1000.0 + ct_e) / 1000.0, 0.02, 0.6)
    n_b = [(s // f) * f for s in rho.shape]
    blk = ndi.gaussian_filter(rho[:n_b[0], :n_b[1], :n_b[2]].reshape(n_b[0] // f, f, n_b[1] // f, f, n_b[2] // f, f).mean((1, 3, 5)), 1.0)

    methods = ("tps_icp_surface", "fem_surface_homog", "fem_surface_nm2", "em_tps_vessels", "em_fem_vessels")
    u_lm = {m: np.zeros_like(pe) for m in methods}
    phys_s = {m: [] for m in methods}
    best_d = np.full(len(pe), np.inf)
    vis_pack = None
    save_vis = c_ in ("copd_01", "d4_case08")
    if save_vis:
        sh_c = Le[LOBES[0]][::f, ::f, ::f].shape
        u_vol_et = np.zeros(sh_c + (3,), np.float32)
        u_vol_ef = np.zeros(sh_c + (3,), np.float32)
        j_vol_et = np.ones(sh_c, np.float32)
        j_vol_ef = np.ones(sh_c, np.float32)
        cov_c = np.zeros(sh_c, bool)

    for l in LOBES:
        me = Le[l][::f, ::f, ::f]
        if me.sum() < 20 or Li[l].sum() < 20:
            continue
        mesh = VoxelElasticMesh(me, spc, E=1.0, nu=0.30)
        rc = np.zeros(me.shape, np.float32)
        zz, yy, xx = [min(a, b) for a, b in zip(me.shape, blk.shape)]
        rc[:zz, :yy, :xx] = blk[:zz, :yy, :xx]
        v_r = rc[me]
        es_nm2 = np.clip((np.maximum(v_r, 1e-3) / np.median(v_r)) ** (-2.0), 0.2, 5.0)
        mesh_nm2 = VoxelElasticMesh(me, spc, E=1.0, nu=0.30, elem_scale=es_nm2)

        xe, re, te = kp_e[l]
        xi, ri, ti = kp_i[l]
        D_tps_surf, D_tps_ves = _tps_icp_and_vessel_lobe(mesh, Li[l], SP, xe, re, te, xi, ri, ti, lam_end=1e4)
        u_fem_h = solve_iterative_sliding_sdf(mesh, Li[l], SP, n_outer=8, w_norm=80.0, w_tang=0.1)
        u_fem_nm2 = solve_iterative_sliding_sdf(mesh_nm2, Li[l], SP, n_outer=8, w_norm=80.0, w_tang=0.1)
        u_fem_ves, _, _ = match_region(l, mesh, Li[l], SP, xe, re, te, xi, ri, ti)

        dl, _ = cKDTree(mesh.node_xyz).query(pe)
        take = dl < best_d
        best_d[take] = dl[take]

        u_tps_s_nodes = D_tps_surf(mesh.node_xyz)
        u_tps_v_nodes = D_tps_ves(mesh.node_xyz)

        u_lm["tps_icp_surface"][take] = D_tps_surf(pe[take])
        u_lm["em_tps_vessels"][take] = D_tps_ves(pe[take])
        u_lm["fem_surface_homog"][take] = mesh.interp_points(u_fem_h, pe[take])
        u_lm["fem_surface_nm2"][take] = mesh_nm2.interp_points(u_fem_nm2, pe[take])
        u_lm["em_fem_vessels"][take] = mesh.interp_points(u_fem_ves, pe[take])

        node_map = {
            "tps_icp_surface": u_tps_s_nodes,
            "fem_surface_homog": u_fem_h,
            "fem_surface_nm2": u_fem_nm2,
            "em_tps_vessels": u_tps_v_nodes,
            "em_fem_vessels": u_fem_ves,
        }
        for m_nm, un in node_map.items():
            ps = _lobe_physics_samples(me, mesh, un, ct_e, ct_i, Li[l], SP, spc, f=f)
            if ps is not None:
                ps["lobe"] = l
                phys_s[m_nm].append(ps)

        if save_vis:
            ijk = np.argwhere(me)
            pts_c = ijk * spc
            u_vol_et[tuple(ijk.T)] = D_tps_ves(pts_c)
            u_vol_ef[tuple(ijk.T)] = mesh.interp_points(u_fem_ves, pts_c)
            cov_c |= me
            for u_arr, j_vol in ((u_tps_v_nodes, j_vol_et), (u_fem_ves, j_vol_ef)):
                ng = np.zeros(tuple(s + 1 for s in me.shape) + (3,), np.float64)
                nv = np.zeros(tuple(s + 1 for s in me.shape), bool)
                ni, nj, nk = mesh.node_ijk.T
                ng[ni, nj, nk] = u_arr; nv[ni, nj, nk] = True
                intr = nv[1:-1, 1:-1, 1:-1] & nv[:-2, 1:-1, 1:-1] & nv[2:, 1:-1, 1:-1] & nv[1:-1, :-2, 1:-1] & nv[1:-1, 2:, 1:-1] & nv[1:-1, 1:-1, :-2] & nv[1:-1, 1:-1, 2:]
                if intr.any():
                    i0, j0, k0 = np.nonzero(intr)
                    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
                    Fm = np.zeros((len(i1), 3, 3), np.float64)
                    Fm[:, :, 0] = (ng[i1 + 1, j1, k1] - ng[i1 - 1, j1, k1]) / (2 * spc[0])
                    Fm[:, :, 1] = (ng[i1, j1 + 1, k1] - ng[i1, j1 - 1, k1]) / (2 * spc[1])
                    Fm[:, :, 2] = (ng[i1, j1, k1 + 1] - ng[i1, j1, k1 - 1]) / (2 * spc[2])
                    Fm += np.eye(3)[None, :, :]
                    j_vol[np.minimum(i1, me.shape[0] - 1), np.minimum(j1, me.shape[1] - 1), np.minimum(k1, me.shape[2] - 1)] = np.linalg.det(Fm).astype(np.float32)

    if save_vis:
        lung_e = np.logical_or.reduce([Le[l] for l in LOBES])
        yc = int(round(np.median(np.argwhere(lung_e)[:, 1])))
        nz, _, nx = ct_e.shape
        zz, xx = np.meshgrid(np.arange(nz), np.arange(nx), indexing="ij")
        coords_c = np.stack([zz / float(f), np.full_like(zz, yc / float(f), dtype=float), xx / float(f)], axis=0)
        lung_cor = lung_e[:, yc, :]
        def _warp_cor(uv):
            idx_nn = ndi.distance_transform_edt(~cov_c, return_indices=True, return_distances=False)
            uv_f = uv[tuple(idx_nn)]
            disp = np.stack([ndi.map_coordinates(uv_f[..., ax], coords_c, order=1, mode="nearest") for ax in range(3)], axis=0)
            z_src = zz - 0 + disp[0] / float(SP[0])
            y_src = yc + disp[1] / float(SP[1])
            x_src = xx + disp[2] / float(SP[2])
            w = ndi.map_coordinates(ct_i, np.stack([z_src, y_src, x_src], axis=0), order=1, mode="constant", cval=-1000.0)
            return np.where(lung_cor, w, ct_e[:, yc, :])
        j_tps_cor = ndi.map_coordinates(j_vol_et, coords_c, order=1, mode="nearest")
        j_fem_cor = ndi.map_coordinates(j_vol_ef, coords_c, order=1, mode="nearest")
        vis_pack = dict(
            ct_exp=ct_e[:, yc, :].copy(),
            ct_tps=_warp_cor(u_vol_et).copy(),
            ct_fem=_warp_cor(u_vol_ef).copy(),
            lung_cor=lung_cor.copy(),
            j_tps=np.where(lung_cor, j_tps_cor, np.nan),
            j_fem=np.where(lung_cor, j_fem_cor, np.nan),
            sp_zx=np.array([float(SP[0]), float(SP[2])], dtype=np.float32),
        )

    out = dict(
        id=c_, kind=kind, case=case,
        no_registration=tre_stats(np.linalg.norm(pe - pi, axis=1)),
        seconds=round(time.time() - t0, 1),
    )
    for m_nm in methods:
        out[m_nm] = dict(tre=tre_stats(np.linalg.norm(pe + u_lm[m_nm] - pi, axis=1)), phys=_summarize_phys(phys_s[m_nm]))
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp_json = os.path.join(CACHE_DIR, f"{c_}.{os.getpid()}.json.tmp")
    with open(tmp_json, "w") as fh:
        json.dump(out, fh, indent=2)
    os.replace(tmp_json, cache_json)
    if vis_pack is not None:
        tmp_vis = os.path.join(CACHE_DIR, f"{c_}.{os.getpid()}.vis.tmp.npz")
        np.savez_compressed(tmp_vis, **vis_pack)
        os.replace(tmp_vis, cache_vis)
        out["_vis"] = vis_pack
    print(
        f"  {c_:10s} ({out['seconds']:4.1f}s) | TPS-Surf={out['tps_icp_surface']['tre']['median']:.2f} "
        f"FEM-Surf={out['fem_surface_homog']['tre']['median']:.2f} FEM-nm2={out['fem_surface_nm2']['tre']['median']:.2f} | "
        f"EM-TPS={out['em_tps_vessels']['tre']['median']:.2f} (fold {out['em_tps_vessels']['phys']['fold_pct']:.2f}%) vs "
        f"EM-FEM={out['em_fem_vessels']['tre']['median']:.2f} (fold {out['em_fem_vessels']['phys']['fold_pct']:.2f}%)",
        flush=True,
    )
    return out


def _render_summary_png(cases_res, vis_dict, out_png):
    fig = plt.figure(figsize=(19.5, 13.5), facecolor="#0e1117")
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.16)

    # Top: Real CT Coronal Warped Comparison + Jacobian J maps on copd_01 & d4_case08
    gs_top = gs_outer[0].subgridspec(2, 5, wspace=0.06, hspace=0.12)
    vis_ids = [vid for vid in ("copd_01", "d4_case08") if vid in vis_dict]
    top_titles = [
        "Real Exhale CT\n(Target Anatomy)",
        "EM-TPS Warped CT\n(Non-Physical + Vessels)",
        "EM-FEM Warped CT\n(Sliding Elastic + Vessels)",
        "EM-TPS Jacobian J\n(det(I + grad u), Expansion >1)",
        "EM-FEM Jacobian J\n(det(I + grad u), Expansion >1)",
    ]
    r_map = {r["id"]: r for r in cases_res}
    for row_i, vid in enumerate(vis_ids):
        vp = vis_dict[vid]
        rec = r_map[vid]
        zf = float(vp["sp_zx"][0]) / float(vp["sp_zx"][1]) if "sp_zx" in vp else (2.0 / 1.5)
        hu_w = lambda s: np.clip((ndi.zoom(s[::-1], (zf, 1.0), order=1) + 1024.0) / 1224.0, 0.0, 1.0)
        imgs = [hu_w(vp["ct_exp"]), hu_w(vp["ct_tps"]), hu_w(vp["ct_fem"]),
                ndi.zoom(vp["j_tps"][::-1], (zf, 1.0), order=0),
                ndi.zoom(vp["j_fem"][::-1], (zf, 1.0), order=0)]
        j_tps_v = vp["j_tps"][np.isfinite(vp["j_tps"])]
        j_fem_v = vp["j_fem"][np.isfinite(vp["j_fem"])]
        jt_mean = float(np.mean(j_tps_v)) if len(j_tps_v) else float("nan")
        jf_mean = float(np.mean(j_fem_v)) if len(j_fem_v) else float("nan")
        for col_i, im in enumerate(imgs):
            ax = fig.add_subplot(gs_top[row_i, col_i])
            if col_i < 3:
                ax.imshow(im, cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(hu_w(vp["ct_exp"]), cmap="gray", vmin=0.0, vmax=1.0, alpha=0.45)
                ax.imshow(im, cmap="RdYlBu_r", vmin=0.8, vmax=2.2 if rec["kind"] == "copd" else 1.5, alpha=0.82)
            ax.set_xticks([]); ax.set_yticks([])
            if row_i == 0:
                ax.set_title(top_titles[col_i], color="white", fontsize=10, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(vid, color="#58a6ff", fontsize=11, fontweight="bold")
            if col_i == 1:
                ax.text(0.5, 0.02, f"TRE={rec['em_tps_vessels']['tre']['median']:.2f}mm | Fold={rec['em_tps_vessels']['phys']['fold_pct']:.2f}%",
                        transform=ax.transAxes, color="#ffa657", fontsize=8.3, fontweight="bold", ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117cc", edgecolor="none"))
            if col_i == 2:
                ax.text(0.5, 0.02, f"TRE={rec['em_fem_vessels']['tre']['median']:.2f}mm | Fold={rec['em_fem_vessels']['phys']['fold_pct']:.2f}%",
                        transform=ax.transAxes, color="#7ee787", fontsize=8.3, fontweight="bold", ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117cc", edgecolor="none"))
            if col_i == 3:
                ax.text(0.5, 0.02, f"mean(J)={jt_mean:.2f} | Fold={rec['em_tps_vessels']['phys']['fold_pct']:.2f}%",
                        transform=ax.transAxes, color="#ffa657", fontsize=8.3, fontweight="bold", ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117cc", edgecolor="none"))
            if col_i == 4:
                ax.text(0.5, 0.02, f"mean(J)={jf_mean:.2f} | Fold={rec['em_fem_vessels']['phys']['fold_pct']:.2f}%",
                        transform=ax.transAxes, color="#7ee787", fontsize=8.3, fontweight="bold", ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117cc", edgecolor="none"))

    # Bottom: Paired 20-Case Landmark Median TRE Comparison + Cohort Summary
    gs = gs_outer[1].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.18)

    # Left: Paired 20-Case Landmark Median TRE Comparison (EM-TPS vs EM-FEM + Surface baselines)
    ax0 = fig.add_subplot(gs[0])
    ax0.set_facecolor("#161b22")
    labels = [r["id"] for r in cases_res]
    y = np.arange(len(labels))
    med_ts = [r["tps_icp_surface"]["tre"]["median"] for r in cases_res]
    med_fh = [r["fem_surface_homog"]["tre"]["median"] for r in cases_res]
    med_et = [r["em_tps_vessels"]["tre"]["median"] for r in cases_res]
    med_ef = [r["em_fem_vessels"]["tre"]["median"] for r in cases_res]
    ax0.barh(y - 0.25, med_ts, height=0.22, color="#8b949e", label=f"TPS-ICP Surface (med {np.median(med_ts):.2f} mm)")
    ax0.barh(y - 0.02, med_et, height=0.22, color="#f59e0b", label=f"EM-TPS + Vessels (med {np.median(med_et):.2f} mm)")
    ax0.barh(y + 0.21, med_ef, height=0.22, color="#39d353", label=f"EM-FEM + Vessels (med {np.median(med_ef):.2f} mm)")
    ax0.set_yticks(y); ax0.set_yticklabels(labels, color="#e6edf3", fontsize=9, fontweight="bold")
    ax0.invert_yaxis()
    ax0.set_xlabel("Median 300-Landmark Error (mm)", color="#e6edf3", fontsize=10.5)
    ax0.set_title("20-Case Paired Control: Non-Physical TPS vs Sliding Elastic FEM (w/ Vessels)", color="white", fontsize=11.5, fontweight="bold")
    ax0.tick_params(colors="#c9d1d9")
    ax0.grid(axis="x", color="#30363d", linestyle="--", alpha=0.6)
    ax0.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="white", fontsize=9.2, loc="lower right")

    # Right: Cohort Summary & Physics Metrics (TRE, % Folded Voxels, Mass-Conservation HU RMSE, J-HU Corr)
    ax1 = fig.add_subplot(gs[1])
    ax1.set_facecolor("#161b22")
    cohorts = [("COPDgene (10)", [r for r in cases_res if r["kind"] == "copd"]),
               ("DIR-Lab 4DCT (10)", [r for r in cases_res if r["kind"] == "d4"]),
               ("All 20 Cases", cases_res)]
    m_keys = [("tps_icp_surface", "TPS-ICP\nSurf", "#8b949e"),
              ("fem_surface_homog", "FEM\nn=0", "#58a6ff"),
              ("fem_surface_nm2", "FEM\nn=-2", "#a371f7"),
              ("em_tps_vessels", "EM-TPS\n+Vessels", "#f59e0b"),
              ("em_fem_vessels", "EM-FEM\n+Vessels", "#39d353")]
    x = np.arange(len(cohorts))
    w = 0.15
    max_bar = 0.0
    for idx_m, (mk, ml, mc) in enumerate(m_keys):
        vals = [float(np.median([r[mk]["tre"]["median"] for r in cs])) for _, cs in cohorts]
        max_bar = max(max_bar, max(vals))
        bars = ax1.bar(x + (idx_m - 2) * w, vals, width=w * 0.92, color=mc, label=ml.replace("\n", " "))
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", color="#e6edf3", fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0, max_bar * 1.56)
    ax1.set_xticks(x); ax1.set_xticklabels([c[0] for c in cohorts], color="#e6edf3", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Median Over Cases of Median TRE (mm)", color="#e6edf3", fontsize=10.5)
    ax1.set_title("Cohort Summary (n=-2 Test + Vessel-Constrained Control)", color="white", fontsize=11.5, fontweight="bold")
    ax1.tick_params(colors="#c9d1d9")
    ax1.grid(axis="y", color="#30363d", linestyle="--", alpha=0.6)
    ax1.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="white", fontsize=8.0, loc="upper right", ncol=2)

    # Add concise physical integrity readout box at top-left (clear of ncol=2 upper-right legend)
    f_et = np.median([r["em_tps_vessels"]["phys"]["fold_pct"] for r in cases_res])
    f_ef = np.median([r["em_fem_vessels"]["phys"]["fold_pct"] for r in cases_res])
    r_et = np.median([r["em_tps_vessels"]["phys"]["mass_hu_rmse"] for r in cases_res if r["em_tps_vessels"]["phys"]["mass_hu_rmse"] is not None])
    r_ef = np.median([r["em_fem_vessels"]["phys"]["mass_hu_rmse"] for r in cases_res if r["em_fem_vessels"]["phys"]["mass_hu_rmse"] is not None])
    c_et = np.median([r["em_tps_vessels"]["phys"]["j_hu_corr"] for r in cases_res if r["em_tps_vessels"]["phys"]["j_hu_corr"] is not None])
    c_ef = np.median([r["em_fem_vessels"]["phys"]["j_hu_corr"] for r in cases_res if r["em_fem_vessels"]["phys"]["j_hu_corr"] is not None])
    txt = (
        f"3D Interior Physics (20-Case Medians)\n"
        f"EM-TPS+Ves: Fold={f_et:.2f}% | HU_RMSE={r_et:.1f} | r={c_et:.3f}\n"
        f"EM-FEM+Ves: Fold={f_ef:.2f}% | HU_RMSE={r_ef:.1f} | r={c_ef:.3f}"
    )
    ax1.text(0.02, 0.96, txt, transform=ax1.transAxes, va="top", ha="left", color="#7ee787",
             fontsize=8.2, family="monospace", bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117ee", edgecolor="#30363d"))

    fig.suptitle("Controlled Physics Test Across All 20 DIR-Lab Cases (10 COPDgene + 10 4DCT): CT Code EM-FEM vs Non-Physical TPS",
                 color="white", fontsize=13.5, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.06)
    fig.savefig(out_png, dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Wrote", out_png, flush=True)


def main():
    out_png = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results", "check_tps_vs_fem_vessel_control.png")
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    tasks = [("copd", c) for c in range(1, 11)] + [("d4", c) for c in range(1, 11)]
    t0 = time.time()
    print(f"Running 20-case TPS vs FEM control with {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_one_case, t): idx for idx, t in enumerate(tasks)}
        ordered = [None] * len(tasks)
        for fut in as_completed(futs):
            idx = futs[fut]
            r = fut.result()
            ordered[idx] = r
            print(
                f"  [{sum(x is not None for x in ordered):2d}/20] {r['id']:10s} ({r['seconds']:4.1f}s) | "
                f"TPS-Surf={r['tps_icp_surface']['tre']['median']:.2f} FEM0={r['fem_surface_homog']['tre']['median']:.2f} FEM-2={r['fem_surface_nm2']['tre']['median']:.2f} | "
                f"EM-TPS={r['em_tps_vessels']['tre']['median']:.2f} ({r['em_tps_vessels']['phys']['fold_pct']:.2f}% fold) vs "
                f"EM-FEM={r['em_fem_vessels']['tre']['median']:.2f} ({r['em_fem_vessels']['phys']['fold_pct']:.2f}% fold)",
                flush=True,
            )
    results = ordered
    vis_dict = {r["id"]: r.pop("_vis") for r in results if "_vis" in r}

    def _agg(subset):
        m_all = ("no_registration", "tps_icp_surface", "fem_surface_homog", "fem_surface_nm2", "em_tps_vessels", "em_fem_vessels")
        out = {}
        for m in m_all:
            if m == "no_registration":
                vals = [r[m]["median"] for r in subset]
                out[m] = dict(median_of_medians=round(float(np.median(vals)), 2), mean_of_means=round(float(np.mean([r[m]["mean"] for r in subset])), 2))
            else:
                meds = [r[m]["tre"]["median"] for r in subset]
                mns = [r[m]["tre"]["mean"] for r in subset]
                folds = [r[m]["phys"]["fold_pct"] for r in subset]
                hurs = [r[m]["phys"]["mass_hu_rmse"] for r in subset if r[m]["phys"]["mass_hu_rmse"] is not None]
                corrs = [r[m]["phys"]["j_hu_corr"] for r in subset if r[m]["phys"]["j_hu_corr"] is not None]
                out[m] = dict(
                    median_of_medians=round(float(np.median(meds)), 2),
                    mean_of_means=round(float(np.mean(mns)), 2),
                    median_fold_pct=round(float(np.median(folds)), 3),
                    max_fold_pct=round(float(np.max(folds)), 3),
                    median_mass_hu_rmse=round(float(np.median(hurs)), 1) if hurs else None,
                    median_j_hu_corr=round(float(np.median(corrs)), 3) if corrs else None,
                )
        return out

    copd_res = [r for r in results if r["kind"] == "copd"]
    d4_res = [r for r in results if r["kind"] == "d4"]
    wins_ef_vs_et = int(sum(r["em_fem_vessels"]["tre"]["median"] < r["em_tps_vessels"]["tre"]["median"] for r in results))
    wins_nm2_vs_h = dict(
        copd=int(sum(r["fem_surface_nm2"]["tre"]["median"] < r["fem_surface_homog"]["tre"]["median"] for r in copd_res)),
        d4=int(sum(r["fem_surface_nm2"]["tre"]["median"] < r["fem_surface_homog"]["tre"]["median"] for r in d4_res)),
    )
    summary = dict(
        n_cases=len(results),
        wins_em_fem_vs_em_tps=wins_ef_vs_et,
        wins_fem_nm2_vs_homog=wins_nm2_vs_h,
        copd10=_agg(copd_res),
        d4_10=_agg(d4_res),
        all20=_agg(results),
        per_case=results,
        runtime_s=round(time.time() - t0, 1),
    )
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY (median of medians, mm) ===", flush=True)
    for lbl, grp in (("COPDgene (10)", summary["copd10"]), ("DIR-Lab 4DCT (10)", summary["d4_10"]), ("All 20 Cases", summary["all20"])):
        print(lbl, {k: (v["median_of_medians"], v.get("median_fold_pct")) for k, v in grp.items()}, flush=True)
    print(f"EM-FEM beats EM-TPS: {wins_ef_vs_et}/20 | FEM n=-2 beats n=0: COPD {wins_nm2_vs_h['copd']}/10, 4DCT {wins_nm2_vs_h['d4']}/10 | {summary['runtime_s']}s", flush=True)

    _render_summary_png(results, vis_dict, out_png)


if __name__ == "__main__":
    main()
