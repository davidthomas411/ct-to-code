"""Match exhale and inhale pulmonary vessel tree programs via fissure-aware per-lobe EM-FEM.

Uses ONLY the anatomy program (no CT intensities, no GPU DVF):
  1. Loads exhale and inhale rooted vessel trees (`copd_NN_exp_tree.py`, `copd_NN_insp_tree.py`).
  2. Partitions vessel keypoints by lobe (using the lobe SH surface programs or masks) so
     arteries/veins on opposite sides of lobar fissures NEVER false-match across fissures.
  3. Initializes each lobe via iterative nonlinear sliding contact onto its inhale lobe SH surface.
  4. Runs annealed EM-FEM (CPD/Sinkhorn E-step with radius + tangent similarity and true
     distance-calibrated outlier rejection; M-step = 3D Voxel-FEM linear elasticity with
     sliding pleural/fissure contact + soft vessel anchor springs).
  5. Evaluates the continuous 3D lung motion field on the 300 independent DIR-Lab landmarks.

Usage: python scripts/vessel_match.py CASE [out_prefix] [coarse_factor]
"""
import sys, os, ast, json, time
import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH, LOBES
from motion_elastic import (
    read_nii, load_landmarks, VoxelElasticMesh,
    signed_distance_field, solve_iterative_sliding_sdf, tre_stats,
)


def load_vessel_tree(path):
    """Parse branch(lung, id, parent, [[z, y, x, r], ...]) -> dict(left=[...], right=[...])."""
    trees = {"left": [], "right": []}
    for line in open(path):
        if line.startswith("branch("):
            a = ast.literal_eval("(" + line[7:line.rindex(")")] + ")")
            side, bid, par, pts = a[0], int(a[1]), int(a[2]), np.asarray(a[3], dtype=np.float64)
            trees[side].append(dict(id=bid, parent=par, pts=pts))
    return trees


def extract_keypoints(branches, r_min=1.20, sample_step_mm=4.5, max_pts=2800):
    """Extract bifurcations + sampled thick centerline keypoints with (xyz, radius, tangent)."""
    n = len(branches)
    blen = np.zeros(n)
    depth = np.zeros(n, dtype=int)
    for i, b in enumerate(branches):
        p = b["pts"][:, :3]
        if len(p) > 1:
            blen[i] = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        j, d = b["parent"], 0
        while j >= 0:
            d += 1
            j = branches[j]["parent"]
        depth[i] = d
    sub_len = blen.copy()
    for i in np.argsort(-depth):
        p = branches[i]["parent"]
        if p >= 0:
            sub_len[p] += sub_len[i]

    pts_list, rad_list, tan_list, is_bif_list, score_list = [], [], [], [], []
    for i, b in enumerate(branches):
        P = b["pts"]
        if len(P) == 0:
            continue
        xyz, rad = P[:, :3], P[:, 3]
        if len(P) >= 2:
            d = np.gradient(xyz, axis=0)
            t = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        else:
            t = np.zeros((1, 3))
        if b["parent"] >= 0 and rad[0] >= r_min and sub_len[i] >= 10.0:
            pts_list.append(xyz[0])
            rad_list.append(rad[0])
            tan_list.append(t[0])
            is_bif_list.append(True)
            score_list.append(float(rad[0]) * np.log1p(sub_len[i]))
        if rad.max() >= r_min and blen[i] >= 3.0:
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
            last_s = -1e9
            for k in range(len(P)):
                if rad[k] >= r_min and (s[k] - last_s >= sample_step_mm):
                    pts_list.append(xyz[k])
                    rad_list.append(rad[k])
                    tan_list.append(t[k])
                    is_bif_list.append(False)
                    score_list.append(float(rad[k]) * np.log1p(sub_len[i]) * 0.7)
                    last_s = s[k]

    if not pts_list:
        return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), np.zeros(0, bool)
    pts = np.asarray(pts_list)
    rad = np.asarray(rad_list)
    tan = np.asarray(tan_list)
    bif = np.asarray(is_bif_list)
    sc = np.asarray(score_list)

    order = np.argsort(-sc)
    kept, kept_pts = [], []
    tree = None
    for idx in order:
        p = pts[idx]
        if kept_pts:
            if len(kept_pts) <= 64 or len(kept_pts) % 64 == 0:
                tree = cKDTree(np.asarray(kept_pts))
            if tree is not None and tree.query(p)[0] < 2.0:
                continue
            tail = kept_pts[-(len(kept_pts) % 64):] if len(kept_pts) % 64 else []
            if tail and min(np.linalg.norm(p - q) for q in tail) < 2.0:
                continue
        kept.append(idx)
        kept_pts.append(p)
        if len(kept) >= max_pts:
            break
    kept = np.asarray(kept, dtype=int)
    return pts[kept], rad[kept], tan[kept], bif[kept]


def soft_match_step(y_pts, y_rad, y_tan, z_pts, z_rad, z_tan, sigma_mm, sigma_r=0.9, max_mahal=2.8, k_nn=16):
    """Sparse k-NN CPD/Sinkhorn E-step with distance-calibrated outlier rejection."""
    tZ = cKDTree(z_pts)
    k = min(k_nn, len(z_pts))
    dists, idxs = tZ.query(y_pts, k=k)
    if k == 1:
        dists, idxs = dists[:, None], idxs[:, None]

    d2 = (dists ** 2) / (2.0 * sigma_mm ** 2)
    dr2 = ((y_rad[:, None] - z_rad[idxs]) ** 2) / (2.0 * sigma_r ** 2)
    cos_t = np.abs((y_tan[:, None, :] * z_tan[idxs]).sum(-1))
    dt2 = ((1.0 - cos_t) ** 2) / (2.0 * 0.55 ** 2)

    cost = d2 + 0.5 * dr2 + 0.3 * dt2
    A = np.exp(np.clip(-cost, -40.0, 0.0))
    # Outlier affinity corresponds to a point at distance max_mahal * sigma
    c_out = np.exp(-0.5 * max_mahal ** 2)

    # 3 Sinkhorn passes preserving true outlier channel scale
    W = A.copy()
    col_sum = np.zeros(len(z_pts), dtype=np.float64)
    for _ in range(3):
        W = W / (W.sum(1, keepdims=True) + c_out)
        col_sum[:] = c_out
        np.add.at(col_sum, idxs.ravel(), W.ravel())
        W = W / np.maximum(col_sum[idxs], 1e-12)
    P = W / (W.sum(1, keepdims=True) + c_out)
    conf = P.sum(1)
    # Also zero out points whose nearest neighbor is beyond max_mahal * sigma
    too_far = dists[:, 0] > (max_mahal * sigma_mm)
    conf = np.where(too_far, 0.0, conf)
    z_target = (P[..., None] * z_pts[idxs]).sum(1) / np.maximum(P.sum(1, keepdims=True), 1e-9)
    return z_target, conf


def assign_points_to_lobes(pts_mm, lobe_masks, sp):
    """Assign each 3D point (mm) to its enclosing (or nearest) lobe name."""
    shape = np.array(next(iter(lobe_masks.values())).shape)
    ijk = np.round(pts_mm / sp[None, :]).astype(int).clip(0, shape - 1)
    names = list(lobe_masks.keys())
    out = np.full(len(pts_mm), -1, dtype=int)
    for idx, nm in enumerate(names):
        ins = lobe_masks[nm][tuple(ijk.T)]
        out[ins] = idx
    # Any remaining point (e.g. near hilum/boundary) gets nearest lobe by EDT
    miss = out < 0
    if miss.any():
        best_d = np.full(miss.sum(), np.inf)
        best_l = np.zeros(miss.sum(), dtype=int)
        m_ijk = ijk[miss]
        for idx, nm in enumerate(names):
            edt = ndi.distance_transform_edt(~lobe_masks[nm], sampling=sp)
            d = edt[tuple(m_ijk.T)]
            take = d < best_d
            best_d[take] = d[take]
            best_l[take] = idx
        out[miss] = best_l
    return {nm: (out == idx) for idx, nm in enumerate(names)}


def match_region(name, mesh, mask_i, sp_full, xe, re, te, xi, ri, ti,
                 sigmas=(14.0, 9.0, 6.0, 4.0, 2.8, 2.0), w_schedule=(0.6, 1.2, 2.2, 3.5, 5.0, 6.5)):
    """Annealed EM-FEM matching for one lung or one lobe."""
    sd, gr = signed_distance_field(mask_i, sp_full)
    scale = mesh.K_diag_scale
    wn = 60.0 * scale
    wt = 0.04 * scale
    b_ids = mesh.bdry_ids
    xb = mesh.node_xyz[b_ids]

    # Step 0: initialize from pure sliding-contact elastic deformation of the region's surface
    u = solve_iterative_sliding_sdf(mesh, mask_i, sp_full, n_outer=7, w_norm=60.0, w_tang=0.06)
    if len(xe) < 5 or len(xi) < 5:
        return u, np.zeros((0, 3)), np.zeros(0)

    _, kp_nids = cKDTree(mesh.node_xyz).query(xe)
    I3 = np.eye(3)[None, :, :]
    z_tgt = xe.copy()
    conf = np.zeros(len(xe))

    for it, (sig, wv_mult) in enumerate(zip(sigmas, w_schedule)):
        ye = xe + mesh.interp_points(u, xe)
        z_tgt, conf = soft_match_step(ye, re, te, xi, ri, ti, sigma_mm=sig, sigma_r=0.9, max_mahal=2.8)
        u_kp_tgt = z_tgt - xe

        x_cur = xb + u[b_ids]
        idx = (x_cur / sp_full[None, :]).T
        phi = ndi.map_coordinates(sd, idx, order=1, mode="nearest")
        n_i = np.stack([ndi.map_coordinates(gr[..., k], idx, order=1, mode="nearest") for k in range(3)], 1)
        n_i /= np.maximum(np.linalg.norm(n_i, axis=1, keepdims=True), 1e-6)
        gn = (n_i * u[b_ids]).sum(1) - phi
        nnT = n_i[:, :, None] * n_i[:, None, :]
        P_b = wn * nnT + wt * (I3 - nnT)
        rhs = np.zeros((mesh.nn, 3), dtype=np.float64)
        u_tang_cur = u[b_ids] - (n_i * u[b_ids]).sum(1, keepdims=True) * n_i
        rhs[b_ids] = wn * gn[:, None] * n_i + wt * u_tang_cur

        good = conf > 0.45
        if good.any():
            g_nids = kp_nids[good]
            g_w = (wv_mult * scale) * (conf[good] ** 2)
            P_v = g_w[:, None, None] * I3
            np.add.at(rhs, g_nids, g_w[:, None] * u_kp_tgt[good])
            p_rows = np.concatenate([b_ids, g_nids])
            p_blks = np.concatenate([P_b, P_v], axis=0)
        else:
            p_rows, p_blks = b_ids, P_b

        u_new, _ = mesh.solve(p_rows, p_blks, rhs.ravel(), x0=u.ravel(), tol=1e-6, maxiter=800)
        u = 0.15 * u + 0.85 * u_new

    good = conf > 0.45
    res_d = np.linalg.norm((xe + mesh.interp_points(u, xe)) - z_tgt, axis=1)[good]
    print(f"  {name:24s}: matched {int(good.sum()):4d}/{len(xe):4d} kp, median res {float(np.median(res_d)) if len(res_d) else -1:.2f} mm", flush=True)
    return u, z_tgt, conf


def run_case(case, out_prefix=None, f_coarse=2, nu=0.30, use_sh_surface=True):
    t0 = time.time()
    c_ = f"copd_{case:02d}"
    seg_e = f"{DIBH}/seg_copd/{c_}_exp"
    seg_i = f"{DIBH}/seg_copd/{c_}_insp"
    pe, pi = load_landmarks(case)

    Le, Li = {}, {}
    SP = None
    for l in LOBES:
        a, SP = read_nii(f"{seg_e}/{l}.nii.gz")
        b, _ = read_nii(f"{seg_i}/{l}.nii.gz")
        Le[l] = a > 0
        Li[l] = b > 0

    if use_sh_surface and os.path.exists(f"results/{c_}_lungsurface_L12.npz") and f"insp_{LOBES[0]}" in np.load(f"results/{c_}_lungsurface_L12.npz").files:   # per-lobe surfaces exist only for runs without LUNGS_ONLY
        z_sh = np.load(f"results/{c_}_lungsurface_L12.npz")
        Li_surf = {l: z_sh[f"insp_{l}"] for l in LOBES}
        surf_src = "sh_L12_per_lobe"
    else:
        Li_surf = Li
        surf_src = "inhale_mask_per_lobe"

    te_all = load_vessel_tree(f"results/{c_}_exp_tree.py")
    ti_all = load_vessel_tree(f"results/{c_}_insp_tree.py")

    # Extract keypoints per side, then partition into lobes (fissure-aware!)
    kp_e, kp_i = {}, {}
    for side in ("left", "right"):
        side_lobes = [l for l in LOBES if l.endswith(side)]
        xe, re, te, be = extract_keypoints(te_all[side], r_min=1.20, sample_step_mm=4.5, max_pts=2800)
        xi, ri, ti, bi = extract_keypoints(ti_all[side], r_min=1.20, sample_step_mm=4.5, max_pts=3200)
        e_map = assign_points_to_lobes(xe, {l: Le[l] for l in side_lobes}, SP)
        i_map = assign_points_to_lobes(xi, {l: Li_surf[l] for l in side_lobes}, SP)
        for l in side_lobes:
            me_, mi_ = e_map[l], i_map[l]
            kp_e[l] = (xe[me_], re[me_], te[me_], be[me_])
            kp_i[l] = (xi[mi_], ri[mi_], ti[mi_], bi[mi_])

    spc = SP * f_coarse
    u_lm = np.zeros_like(pe)
    best_d = np.full(len(pe), np.inf)
    lobe_stats = {}
    lobe_meshes_u = {}

    for l in LOBES:
        ml_e = Le[l][::f_coarse, ::f_coarse, ::f_coarse]
        mesh = VoxelElasticMesh(ml_e, spc, E=1.0, nu=nu)
        xe, re, te, be = kp_e[l]
        xi, ri, ti, bi = kp_i[l]
        u_l, z_tgt, conf = match_region(l, mesh, Li_surf[l], SP, xe, re, te, xi, ri, ti)
        dl, _ = cKDTree(mesh.node_xyz).query(pe)
        take = dl < best_d
        best_d[take] = dl[take]
        u_lm[take] = mesh.interp_points(u_l, pe[take])
        good = conf > 0.45
        res_d = np.linalg.norm((xe + mesh.interp_points(u_l, xe)) - z_tgt, axis=1)[good] if good.any() else np.array([])
        lobe_stats[l] = dict(
            exp_kp=int(len(xe)), insp_kp=int(len(xi)),
            matched_kp=int(good.sum()),
            median_vessel_res_mm=round(float(np.median(res_d)), 2) if len(res_d) else None,
        )
        lobe_meshes_u[l] = (mesh, u_l)

    # Also score GPU reference
    dvf = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/{c_}_dvf_ca3.npy").astype(np.float32)
    uz = np.stack([dvf[..., 2], dvf[..., 1], dvf[..., 0]], -1)
    ugpu = np.stack([ndi.map_coordinates(uz[..., k], (pe / SP).T, order=1, mode="nearest") for k in range(3)], 1)

    err_v = np.linalg.norm(pe + u_lm - pi, axis=1)
    res = dict(
        case=case,
        mode="per_lobe_fissure_aware_em_fem",
        surface_source=surf_src,
        coarse_factor=f_coarse,
        poisson_nu=nu,
        landmarks=len(pe),
        no_registration=tre_stats(np.linalg.norm(pe - pi, axis=1)),
        vessel_per_lobe_em_fem=tre_stats(err_v),
        gpu_registration=tre_stats(np.linalg.norm(pe + ugpu - pi, axis=1)),
        lobes=lobe_stats,
        seconds=round(time.time() - t0, 1),
    )
    if out_prefix:
        json.dump(res, open(out_prefix + ".json", "w"), indent=1)
        # Save per-landmark errors for visual diagnostics
        np.savez_compressed(
            out_prefix + "_eval.npz",
            pe=pe, pi=pi, pred=pe + u_lm, err_mm=err_v,
            err_none=np.linalg.norm(pe - pi, axis=1),
            err_gpu=np.linalg.norm(pe + ugpu - pi, axis=1),
        )
    return res


if __name__ == "__main__":
    case = int(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else f"results/copd_{case:02d}_vessel_match_lobe"
    fc = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    res = run_case(case, out, f_coarse=fc)
    print(json.dumps(res, indent=1))
