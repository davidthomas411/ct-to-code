"""Build precomputed basis + 20-patient real-CT slice packs for the Live 23-Slider 4D CT Code Explorer (/code).

Exports to results/viewer_4dct/ (gitignored, localhost only):
  - code_explorer_basis.bin : float32 (18, 63912) = [w_mean, B_ext_0..5, B_cage_0..5, B_mat_0..2, P_vol, P_chest]
  - code_explorer_meta.json : layout/shapes + all 20 patients' 23-number CT Codes (4dct_01..10 & copd_01..10),
                              plus semantic names & population min/max/SD ranges for all 23 sliders.
  - explorer_pat_<pid>.npz  : compact Exhale & Inhale real CT multi-slice packs (5 axial, 5 coronal, 3 sagittal)
                              + top 3D lobe-isolated canonical pulmonary vessel segments for real-time deformation.

Usage:
  python scripts/build_code_explorer_data.py
"""
import os, sys, ast, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from local_config import DIBH, TS4D
from smpl_thorax_codec import (
    SP_DEFAULT, DOM_TORSO, DOM_LUNG_L, DOM_LUNG_R, DOM_CART,
    SHAPES, BLOCK_ORDER, BLOCK_SIZES, TOTAL_CANONICAL_NUMBERS, LOBE_NAMES,
    clean_cc, preload_masks
)
from population_smpl_thorax import (
    PATIENTS, K_SPLITS, SUBSPACE_BLOCKS, ensure_all_cached,
    fit_canonical_pca_fold, project_canonical_pca, _fold_impute_and_scale,
)
from build_4dct_viewer_data import hu_to_uint8
from dirlab4d_native import load_phase

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "viewer_4dct")


def _load_cached_vessels_lobe_isolated(p, lobes_e, shape_ct, frame6, max_branches=220):
    """Load pre-extracted vessel trees from disk, assign 5-lobe IDs, and enforce avascular fissures (< 0.05s/case)."""
    all_br = []
    if p["cohort"] == "copd":
        tree_p = rf"d:\Thomas-lab\ct-to-code\results\copd_{p['idx']:02d}_exp_tree.py"
        with open(tree_p) as f:
            for line in f:
                if line.startswith("branch("):
                    a = ast.literal_eval("(" + line[7:line.rindex(")")] + ")")
                    all_br.append(np.asarray(a[3], dtype=np.float32))
    else:
        meta_p = os.path.join(OUT_DIR, f"case_{p['idx']:02d}_meta.json")
        m = json.load(open(meta_p))
        z_max_mm = (int(m["shape_view"][0]) - 1) * float(m["spacing_view_zyx"][0])
        for v in m["vessels_vec"]:
            pts = np.asarray(v["p"], dtype=np.float32).copy()
            pts[:, 0] = z_max_mm - pts[:, 0]  # viewer T00 superior-0 -> TS4D superior-up mm
            # Expand scalar/3D radius
            if pts.shape[1] < 4:
                pts = np.c_[pts, np.ones(len(pts), dtype=np.float32)]
            all_br.append(pts)

    scored = sorted(
        [pts for pts in all_br if len(pts) >= 2],
        key=lambda pts: -(len(pts) * float(pts[:, 3].mean())),
    )[:max_branches]

    # Build 1..5 lobe lookup volume
    lobe_vol = np.zeros(shape_ct, dtype=np.uint8)
    for lid, m_l in enumerate(lobes_e, start=1):
        lobe_vol[m_l] = lid

    c0, L = np.asarray(frame6[:3], float), np.asarray(frame6[3:6], float)
    L_bar = float((L[0] * L[1] * L[2]) ** (1.0 / 3.0))
    sh_max = np.array(shape_ct, int) - 1
    segs = []
    for pts in scored:
        step = max(1, len(pts) // 5)
        ix = sorted(set(list(range(0, len(pts), step)) + [len(pts) - 1]))
        p_s = pts[ix]
        for k in range(len(p_s) - 1):
            a, bb = p_s[k], p_s[k + 1]
            ia = np.clip(np.round(a[:3] / SP_DEFAULT).astype(int), 0, sh_max)
            ib = np.clip(np.round(bb[:3] / SP_DEFAULT).astype(int), 0, sh_max)
            la = int(lobe_vol[ia[0], ia[1], ia[2]])
            lb = int(lobe_vol[ib[0], ib[1], ib[2]])
            lobe = la if la > 0 else lb
            if la > 0 and lb > 0 and la != lb:
                continue  # enforce strictly lobe-isolated avascular fissure!
            if lobe == 0:
                lobe = 1 if a[2] > c0[2] else 3
            ra = float(np.where(a[3] < 2.2, np.clip(a[3] * 0.62, 0.42, 1.45), np.clip(a[3] * 0.85, 1.3, 8.5)))
            rb = float(np.where(bb[3] < 2.2, np.clip(bb[3] * 0.62, 0.42, 1.45), np.clip(bb[3] * 0.85, 1.3, 8.5)))
            segs.append([
                (a[0] - c0[0]) / L[0], (a[1] - c0[1]) / L[1], (a[2] - c0[2]) / L[2], ra / L_bar,
                (bb[0] - c0[0]) / L[0], (bb[1] - c0[1]) / L[1], (bb[2] - c0[2]) / L[2], rb / L_bar,
                float(lobe),
            ])
    return np.asarray(segs, dtype=np.float32) if segs else np.zeros((0, 9), dtype=np.float32)


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    pop_json_path = os.path.join(os.path.dirname(__file__), "..", "results", "population_smpl_thorax.json")
    pop_per_case = json.load(open(pop_json_path)).get("per_case_lopo", {}) if os.path.exists(pop_json_path) else {}
    data = ensure_all_cached(max_workers=3)
    pids = [p["pid"] for p in PATIENTS]
    N = len(pids)

    W_exp = np.stack([data[pid]["vec_exp"].astype(np.float64) for pid in pids])
    W_insp = np.stack([data[pid]["vec_insp_in_exp"].astype(np.float64) for pid in pids])
    F6_all = np.stack([data[pid]["frame6_exp"].astype(np.float64) for pid in pids])
    P_meta = np.stack([data[pid]["pose_meta"].astype(np.float64) for pid in pids])

    # 1. Fit global 20-patient 3-subspace shape basis (6 ext + 6 cage + 3 mat = 15) + 2-DOF breathing pose basis
    mu, sc, wt, S_j, Vt_j, sub_models = fit_canonical_pca_fold(W_exp)
    k_ext, k_cage, k_mat = K_SPLITS[15]

    basis_rows = [np.nan_to_num(mu, 0.0).astype(np.float32)]
    sd_scales = []
    sub_slices = []
    idx_mode = 0
    for sname, k_cnt in (("ext", k_ext), ("cage", k_cage), ("mat", k_mat)):
        cols, S_s, Vt_s, n_tr = sub_models[sname]
        for k in range(k_cnt):
            sd_k = float(S_s[k] / np.sqrt(max(n_tr - 1, 1)))
            sd_scales.append(sd_k)
            row = np.zeros(TOTAL_CANONICAL_NUMBERS, dtype=np.float32)
            step_vec = (sd_k * Vt_s[k] / np.maximum(wt[cols], 1e-6)) * sc[cols]
            row[cols] = np.nan_to_num(step_vec, 0.0).astype(np.float32)
            basis_rows.append(row)
            sub_slices.append((sname, k, cols, sd_k, Vt_s[k]))
            idx_mode += 1

    # Zero-intercept 2-DOF respiratory pose basis P_vol, P_chest
    theta1 = np.log(np.maximum(P_meta[:, 1], 0.2) / np.maximum(P_meta[:, 0], 0.2))
    theta2 = P_meta[:, 2] / F6_all[:, 4]
    dW = np.where(~np.isnan(W_insp - W_exp), W_insp - W_exp, 0.0)
    X_pose = np.c_[theta1, theta2]
    P_basis = np.linalg.solve(X_pose.T @ X_pose + 0.08 * np.eye(2), X_pose.T @ dW)
    basis_rows.append(np.nan_to_num(P_basis[0], 0.0).astype(np.float32))
    basis_rows.append(np.nan_to_num(P_basis[1], 0.0).astype(np.float32))

    basis_mat = np.stack(basis_rows, axis=0)  # (18, 63912)
    basis_bin_path = os.path.join(OUT_DIR, "code_explorer_basis.bin")
    basis_mat.astype("<f4").tofile(basis_bin_path)
    print(f"Wrote {basis_bin_path} ({basis_mat.nbytes / 1e6:.2f} MB, shape={basis_mat.shape})", flush=True)

    # 2. Helper to project any vector onto the 15 global SD modes (without changing basis_mat!)
    def _project_to_global_sd(w_obs):
        _, beta_raw = project_canonical_pca(w_obs, mu, sc, wt, sub_models, 15)
        return [round(float(beta_raw[k] / max(sd_scales[k], 1e-9)), 3) for k in range(15)]

    skin_o = sum(BLOCK_SIZES[b] for b in BLOCK_ORDER[:BLOCK_ORDER.index("skin_sdf")])
    skin_sl = slice(skin_o, skin_o + BLOCK_SIZES["skin_sdf"])

    # For each of the 20 patients: compute fit, LOPO, and 0-mGy Skin->Internal codes + full 4D real CT volume!
    pat_records = []
    VIEW_NX, VIEW_NY, VIEW_NZ = 144, 128, 128
    zt_desc = np.linspace(DOM_TORSO[0, 1], DOM_TORSO[0, 0], VIEW_NZ, dtype=np.float32)
    yt_asc = np.linspace(DOM_TORSO[1, 0], DOM_TORSO[1, 1], VIEW_NY, dtype=np.float32)
    xt_asc = np.linspace(DOM_TORSO[2, 0], DOM_TORSO[2, 1], VIEW_NX, dtype=np.float32)
    ZZ_full, YY_full, XX_full = np.meshgrid(zt_desc, yt_asc, xt_asc, indexing="ij")

    def _resample_rectilinear_3d(vol, uz, uy, ux, cval=-1000.0):
        nz_i, ny_i, nx_i = vol.shape
        def _axis_idx(u, n_in):
            inb = (u >= 0.0) & (u <= n_in - 1.0)
            uc = np.clip(u, 0.0, max(n_in - 1.00001, 0.0))
            i0 = np.floor(uc).astype(np.intp)
            i1 = np.minimum(i0 + 1, n_in - 1)
            f = (uc - i0).astype(np.float32)
            return i0, i1, f, inb
        i0x, i1x, fx, inbx = _axis_idx(ux, nx_i)
        i0y, i1y, fy, inby = _axis_idx(uy, ny_i)
        i0z, i1z, fz, inbz = _axis_idx(uz, nz_i)
        v1 = (1.0 - fx[None, None, :]) * vol[:, :, i0x] + fx[None, None, :] * vol[:, :, i1x]
        v2 = (1.0 - fy[None, :, None]) * v1[:, i0y, :] + fy[None, :, None] * v1[:, i1y, :]
        out = (1.0 - fz[:, None, None]) * v2[i0z, :, :] + fz[:, None, None] * v2[i1z, :, :]
        if cval is not None:
            mask = inbz[:, None, None] & inby[None, :, None] & inbx[None, None, :]
            out = np.where(mask, out, np.float32(cval))
        return out

    def _extract_vol_at_mm(vol, sp_zyx, c0, L):
        uz = (c0[0] + L[0] * zt_desc) / float(sp_zyx[0])
        uy = (c0[1] + L[1] * yt_asc) / float(sp_zyx[1])
        ux = (c0[2] + L[2] * xt_asc) / float(sp_zyx[2])
        return hu_to_uint8(_resample_rectilinear_3d(vol.astype(np.float32, copy=False), uz, uy, ux, cval=-1000.0))

    for i, p in enumerate(PATIENTS):
        pid = p["pid"]
        f6 = F6_all[i]
        tr = [j for j in range(N) if j != i]
        mu_l, sc_l, wt_l, _, _, sub_l = fit_canonical_pca_fold(W_exp[tr])
        w_lopo, _ = project_canonical_pca(W_exp[i], mu_l, sc_l, wt_l, sub_l, 15)

        # Zero-dose 0-mGy Skin -> Internal prediction (LOPO)
        Sk_tr = W_exp[tr, skin_sl]
        mu_s, sc_s, Sk_imp = _fold_impute_and_scale(Sk_tr)
        _, _, Vt_s = np.linalg.svd((Sk_imp - mu_s[None, :]) / sc_s, full_matrices=False)
        Ks_dim = 8
        Vs = Vt_s[:Ks_dim]
        Z_tr = ((Sk_imp - mu_s[None, :]) / sc_s) @ Vs.T
        W_tr_imp = np.where(~np.isnan(W_exp[tr]), W_exp[tr], mu_l[None, :])
        Y_tr = (W_tr_imp - mu_l[None, :]) / sc_l[None, :]
        reg_B = np.linalg.solve(Z_tr.T @ Z_tr + 4.0 * np.eye(Ks_dim), Z_tr.T @ Y_tr)
        sk_i = W_exp[i, skin_sl]
        obs_si = ~np.isnan(sk_i)
        Vs_obs = Vs[:, obs_si]
        z_i = np.linalg.solve(Vs_obs @ Vs_obs.T + 1e-3 * np.eye(Ks_dim), Vs_obs @ ((sk_i[obs_si] - mu_s[obs_si]) / sc_s))
        w_skin0 = (mu_l + (z_i @ reg_B) * sc_l).astype(np.float32)
        w_skin0[skin_sl] = np.where(obs_si, sk_i.astype(np.float32), w_skin0[skin_sl])

        beta_fit = _project_to_global_sd(W_exp[i])
        beta_lopo = _project_to_global_sd(w_lopo)
        beta_skin = _project_to_global_sd(w_skin0)

        # Fast canonical LOPO Lung Dice & InBody R2 proxy (< 0.05s/case; exact LOPO metrics come from population_smpl_thorax.json)
        mc_e = preload_masks(p["exp_seg"], names=LOBE_NAMES)
        lobes_e = [clean_cc(mc_e[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES]
        if pid in pop_per_case and "Prog_K=15" in pop_per_case[pid]:
            k15_sc = pop_per_case[pid]["Prog_K=15"]
            sc_lopo = dict(
                r2_in_body=round(float(k15_sc["r2_in_body"]), 4),
                lung_dice=round(float(k15_sc["lung_dice"]), 4),
                lobe5_dice=round(float(k15_sc.get("lobe5_dice", 0.0)), 4),
            )
        else:
            lg_o = sum(BLOCK_SIZES[b] for b in BLOCK_ORDER[:BLOCK_ORDER.index("lungs_sdf")])
            lg_sz = BLOCK_SIZES["lungs_sdf"]
            lg_gt_m = W_exp[i, lg_o:lg_o + lg_sz] < 0.0
            lg_pr_m = w_lopo[lg_o:lg_o + lg_sz] < 0.0
            lung_dice_lopo = round(float(2 * (lg_gt_m & lg_pr_m).sum() / max(int(lg_gt_m.sum()) + int(lg_pr_m.sum()), 1)), 4)
            vox_e = data[pid]["vox_hu_exp"].astype(np.float32)
            vox_mu_tr = np.mean([data[pids[j]]["vox_hu_exp"].astype(np.float32) for j in tr], axis=0)
            in_b_can = vox_e > -950.0
            r2_can = round(float(1.0 - np.sum((vox_e[in_b_can] - vox_mu_tr[in_b_can]) ** 2) / max(np.sum((vox_e[in_b_can] - vox_e[in_b_can].mean()) ** 2), 1.0)), 4)
            sc_lopo = dict(r2_in_body=r2_can, lung_dice=lung_dice_lopo)

        # Extract full 4D breathing real-CT canonical volumes (n_frames, 128, 128, 144) in patient's Thoracic Frame F6
        c0, L = f6[:3], f6[3:6]
        real_phases = []
        if p["cohort"] == "4dct":
            PH_CYCLE_4DCT = ["T50", "T60", "T70", "T80", "T90", "T00", "T10", "T20", "T30", "T40"]
            m4 = json.load(open(os.path.join(OUT_DIR, f"case_{p['idx']:02d}_meta.json")))
            v_map = dict(zip(m4["phases"], m4["volumes_L"]))
            v50, v00 = float(v_map["T50"]), float(v_map["T00"])
            vol_frames = []
            for k, ph in enumerate(PH_CYCLE_4DCT):
                ct_raw, sp_raw = load_phase(p["idx"], ph)
                vol_frames.append(_extract_vol_at_mm(ct_raw[::-1], sp_raw, c0, L))
                f_ph = 0.0 if ph == "T50" else (1.0 if ph == "T00" else float(np.clip((float(v_map[ph]) - v50) / max(v00 - v50, 1e-4), 0.0, 1.0)))
                vol_ph = float(P_meta[i, 0] + f_ph * (P_meta[i, 1] - P_meta[i, 0]))
                th1_ph = 0.0 if ph == "T50" else (float(theta1[i]) if ph == "T00" else float(np.log(max(vol_ph, 0.2) / max(P_meta[i, 0], 0.2))))
                th2_ph = float(f_ph * theta2[i])
                lbl_tail = " · Exhale" if ph == "T50" else (" · Inhale" if ph == "T00" else (" · Insp" if ph in ("T60", "T70", "T80", "T90") else " · Exp"))
                real_phases.append(dict(
                    frame_idx=k, short=ph, label=f"Real 4DCT {ph}{lbl_tail}",
                    frac=round(f_ph, 4), vol_L=round(vol_ph, 3),
                    theta=[round(th1_ph, 4), round(th2_ph, 4)],
                ))
            vol_4d = np.stack(vol_frames, axis=0)
            ct_shape_zyx = ct_raw.shape
            sp_ct = np.asarray(sp_raw, dtype=float)
        else:
            ct_e = sitk.GetArrayFromImage(sitk.ReadImage(p["exp_ct"])).astype(np.float32)
            ct_i = sitk.GetArrayFromImage(sitk.ReadImage(p["insp_ct"])).astype(np.float32)
            dvf = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/copd_{p['idx']:02d}_dvf_ca3.npy").astype(np.float32)
            uz_mm = np.stack([dvf[..., 2], dvf[..., 1], dvf[..., 0]], axis=-1)
            ALPHAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            CZ, CY, CX = 32, 32, 36
            zt_c = np.linspace(DOM_TORSO[0, 1], DOM_TORSO[0, 0], CZ, dtype=np.float32)
            yt_c = np.linspace(DOM_TORSO[1, 0], DOM_TORSO[1, 1], CY, dtype=np.float32)
            xt_c = np.linspace(DOM_TORSO[2, 0], DOM_TORSO[2, 1], CX, dtype=np.float32)
            ZZc, YYc, XXc = np.meshgrid(zt_c, yt_c, xt_c, indexing="ij")
            x_c = np.stack([c0[0] + L[0] * ZZc, c0[1] + L[1] * YYc, c0[2] + L[2] * XXc], axis=0).reshape(3, -1).astype(np.float32)
            x_full_mm = np.stack([c0[0] + L[0] * ZZ_full, c0[1] + L[1] * YY_full, c0[2] + L[2] * XX_full], axis=0).reshape(3, -1).astype(np.float32)
            sp_col = np.asarray(SP_DEFAULT, dtype=np.float32)[:, None]
            uz_up = np.linspace(0, CZ - 1, VIEW_NZ, dtype=np.float32)
            uy_up = np.linspace(0, CY - 1, VIEW_NY, dtype=np.float32)
            ux_up = np.linspace(0, CX - 1, VIEW_NX, dtype=np.float32)

            def _copd_alpha_vol(alpha):
                if alpha <= 1e-6:
                    return _extract_vol_at_mm(ct_e, SP_DEFAULT, c0, L)
                if alpha >= 1.0 - 1e-6:
                    return _extract_vol_at_mm(ct_i, SP_DEFAULT, c0, L)
                xe_c = x_c.copy()
                for _ in range(4):
                    ve_c = xe_c / sp_col
                    u_c = np.stack([ndi.map_coordinates(uz_mm[..., ax], ve_c, order=1, mode="nearest") for ax in range(3)], axis=0)
                    xe_c = x_c - alpha * u_c
                u_pull_c = np.stack([ndi.map_coordinates(uz_mm[..., ax], xe_c / sp_col, order=1, mode="nearest") for ax in range(3)], axis=0).reshape(3, CZ, CY, CX)
                u_pull_full = np.stack([_resample_rectilinear_3d(u_pull_c[ax], uz_up, uy_up, ux_up, cval=None).reshape(-1) for ax in range(3)], axis=0)
                ve = (x_full_mm - alpha * u_pull_full) / sp_col
                vi = (x_full_mm + (1.0 - alpha) * u_pull_full) / sp_col
                sl_e = ndi.map_coordinates(ct_e, ve, order=1, mode="constant", cval=-1000.0)
                sl_i = ndi.map_coordinates(ct_i, vi, order=1, mode="constant", cval=-1000.0)
                return hu_to_uint8(((1.0 - alpha) * sl_e + alpha * sl_i).reshape(VIEW_NZ, VIEW_NY, VIEW_NX))

            with ThreadPoolExecutor(max_workers=4) as ex:
                vol_frames = list(ex.map(_copd_alpha_vol, ALPHAS))
            vol_4d = np.stack(vol_frames, axis=0)
            CYCLE_F = [0, 1, 2, 3, 4, 5, 4, 3, 2, 1]
            for step_k, f_idx in enumerate(CYCLE_F):
                alpha = ALPHAS[f_idx]
                vol_ph = float(P_meta[i, 0] * ((max(P_meta[i, 1], 0.2) / max(P_meta[i, 0], 0.2)) ** alpha))
                th1_ph = float(alpha * theta1[i])
                th2_ph = float(alpha * theta2[i])
                short = "Exhale" if f_idx == 0 else ("Inhale" if f_idx == 5 else f"{'Insp' if step_k < 5 else 'Exp'} {int(round(alpha * 100))}%")
                lbl = "Real Exhale CT" if f_idx == 0 else ("Real Inhale CT" if f_idx == 5 else f"DVF-Warped Real CT · {int(round(alpha * 100))}%")
                real_phases.append(dict(
                    frame_idx=f_idx, short=short, label=lbl,
                    frac=round(alpha, 4), vol_L=round(vol_ph, 3),
                    theta=[round(th1_ph, 4), round(th2_ph, 4)],
                ))
            ct_shape_zyx = ct_e.shape
            sp_ct = np.asarray(SP_DEFAULT, dtype=float)

        ves_segs = _load_cached_vessels_lobe_isolated(p, lobes_e, lobes_e[0].shape, f6, max_branches=220)

        ct_shape_mm = [round(float(ct_shape_zyx[ax] * sp_ct[ax]), 1) for ax in range(3)]
        fov_dom = [[round(float((0.0 - c0[ax]) / L[ax]), 4), round(float((ct_shape_mm[ax] - c0[ax]) / L[ax]), 4)] for ax in range(3)]

        pat_npz = os.path.join(OUT_DIR, f"explorer_pat_{pid}.npz")
        np.savez_compressed(pat_npz, vol_4d=vol_4d, ves_segs=ves_segs)

        # Also save a small LOPO delta check metric + semantic meta
        pat_records.append(dict(
            pid=pid,
            cohort=p["cohort"],
            idx=p["idx"],
            label=f"{'4DCT' if p['cohort']=='4dct' else 'COPD'} Case {p['idx']:02d}",
            frame6=[round(float(x), 2) for x in f6],
            ct_shape_mm=ct_shape_mm,
            fov_dom=fov_dom,
            beta_fit=beta_fit,
            beta_lopo=beta_lopo,
            beta_skin0mgy=beta_skin,
            theta_insp=[round(float(theta1[i]), 4), round(float(theta2[i]), 4)],
            vol_exp_L=round(float(P_meta[i, 0]), 3),
            vol_insp_L=round(float(P_meta[i, 1]), 3),
            dy_chest_mm=round(float(P_meta[i, 2]), 1),
            real_phases=real_phases,
            lopo_scores=sc_lopo,
            n_vessel_segs=int(len(ves_segs)),
        ))
        print(f"  Explorer pack {pid} ready ({time.time()-t0:.1f}s) | theta=({theta1[i]:+.3f}, {theta2[i]:+.3f}) | LOPO InBody R2={sc_lopo['r2_in_body']:.3f}", flush=True)

    # Describe all 23 parameters + ranges cleanly for the UI sliders
    block_offsets = {}
    o = 0
    for b in BLOCK_ORDER:
        block_offsets[b] = dict(offset=o, shape=list(SHAPES[b]), size=BLOCK_SIZES[b])
        o += BLOCK_SIZES[b]

    param_specs = [
        dict(key="f6_0", group="Frame (6)", label="Center Z (mm)", min=float(np.min(F6_all[:, 0]) - 15), max=float(np.max(F6_all[:, 0]) + 15), mean=float(np.mean(F6_all[:, 0])), step=1.0),
        dict(key="f6_1", group="Frame (6)", label="Center Y (mm)", min=float(np.min(F6_all[:, 1]) - 15), max=float(np.max(F6_all[:, 1]) + 15), mean=float(np.mean(F6_all[:, 1])), step=1.0),
        dict(key="f6_2", group="Frame (6)", label="Center X (mm)", min=float(np.min(F6_all[:, 2]) - 15), max=float(np.max(F6_all[:, 2]) + 15), mean=float(np.mean(F6_all[:, 2])), step=1.0),
        dict(key="f6_3", group="Frame (6)", label="Thorax Height Lz", min=float(np.min(F6_all[:, 3]) - 15), max=float(np.max(F6_all[:, 3]) + 15), mean=float(np.mean(F6_all[:, 3])), step=1.0),
        dict(key="f6_4", group="Frame (6)", label="Chest Depth Ly", min=float(np.min(F6_all[:, 4]) - 15), max=float(np.max(F6_all[:, 4]) + 15), mean=float(np.mean(F6_all[:, 4])), step=1.0),
        dict(key="f6_5", group="Frame (6)", label="Chest Width Lx", min=float(np.min(F6_all[:, 5]) - 15), max=float(np.max(F6_all[:, 5]) + 15), mean=float(np.mean(F6_all[:, 5])), step=1.0),
    ]
    beta_names = [
        ("Habitus / SubQ β_ext1", "Outer Habitus (6)"),
        ("Trunk Width β_ext2", "Outer Habitus (6)"),
        ("Shoulders / Arm β_ext3", "Outer Habitus (6)"),
        ("AP Soft Wall β_ext4", "Outer Habitus (6)"),
        ("Upper Fat Taper β_ext5", "Outer Habitus (6)"),
        ("Visc. Adiposity β_ext6", "Outer Habitus (6)"),
        ("Lung Inflation β_cage1", "5-Lobe & Rib Cage (6)"),
        ("Diaphragm Dome β_cage2", "5-Lobe & Rib Cage (6)"),
        ("AP/LR Rib Ratio β_cage3", "5-Lobe & Rib Cage (6)"),
        ("R/L Lobe Bal. β_cage4", "5-Lobe & Rib Cage (6)"),
        ("Fissure Slope β_cage5", "5-Lobe & Rib Cage (6)"),
        ("Rib Buckling β_cage6", "5-Lobe & Rib Cage (6)"),
        ("Lung vs Bone HU β_mat1", "Tissue & Parenchyma HU (3)"),
        ("Apex-Base Grad β_mat2", "Tissue & Parenchyma HU (3)"),
        ("Cortical vs Soft β_mat3", "Tissue & Parenchyma HU (3)"),
    ]
    for k, (nm, grp) in enumerate(beta_names):
        param_specs.append(dict(key=f"b_{k}", group=grp, label=nm, min=-2.6, max=2.6, mean=0.0, step=0.05))
    param_specs.append(dict(key="th_0", group="Breathing Pose (2)", label="Log Vol θ1=ln(V/V0)", min=-0.10, max=0.80, mean=0.0, step=0.01))
    param_specs.append(dict(key="th_1", group="Breathing Pose (2)", label="Chest Lift θ2=Δy/Ly", min=-0.05, max=0.22, mean=0.0, step=0.005))

    meta_out = dict(
        total_numbers_template=TOTAL_CANONICAL_NUMBERS,
        n_basis_rows=int(basis_mat.shape[0]),
        doms=dict(
            torso=DOM_TORSO.tolist(),
            lung_L=DOM_LUNG_L.tolist(),
            lung_R=DOM_LUNG_R.tolist(),
            cart=DOM_CART.tolist(),
        ),
        blocks=block_offsets,
        slice_coords=dict(
            nx=VIEW_NX, ny=VIEW_NY, nz=VIEW_NZ,
            default_ix=int(round(0.367 * (VIEW_NX - 1))),
            default_iy=int(round(0.508 * (VIEW_NY - 1))),
            default_iz=int(round(0.538 * (VIEW_NZ - 1))),
            hu_range=[-1024.0, 600.0],
        ),
        param_specs=param_specs,
        patients=pat_records,
    )
    meta_path = os.path.join(OUT_DIR, "code_explorer_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta_out, f, indent=1)
    print(f"Wrote {meta_path} ({len(pat_records)} patients) in {time.time() - t0:.1f}s total", flush=True)


if __name__ == "__main__":
    main()
