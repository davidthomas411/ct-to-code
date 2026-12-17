"""Render real-CT visual verification sheets for the 20-patient (40-scan) SMPL-Thorax population model.

Produces three visual verification figures (strict 20-fold LOPO — every test patient's PCA basis, mean,
and regression weights are trained strictly on the other 19 patients):
  1. check_smpl_lopo_k_sweep.png       : Real CT vs Voxel-HU PCA (K=3) vs SMPL-Thorax K=0, K=3, K=15, Full Program
  2. check_smpl_modes_and_pose.png     : Principal Human Thoracic Shape Modes (+/- 2 SD) & LOPO Exhale->Inhale Pose
  3. check_smpl_zero_dose_skin_to_ct.png: Zero-Dose (0 mGy) External 3D Skin -> Predicted Internal 3D CT & Overlays

Usage:
  python scripts/make_smpl_thorax_visuals.py OUT_DIR
"""
import os, sys
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from smpl_thorax_codec import (
    SP_DEFAULT, DOM_TORSO, SHAPES, BLOCK_ORDER, BLOCK_SIZES, LOBE_NAMES,
    render_canonical_ct, eval_canonical_grid_on_volume, compute_fov_and_body,
    clean_cc, preload_masks
)
from population_smpl_thorax import (
    PATIENTS, VOX_PCA_SHAPE, ensure_all_cached, fit_canonical_pca_fold,
    project_canonical_pca, _fold_impute_and_scale, _score_ct_and_masks, _uniform_tree
)

WIN_LO, WIN_HI = -1000.0, 450.0


def _norm_hu(sl):
    return np.clip((sl - WIN_LO) / (WIN_HI - WIN_LO), 0.0, 1.0)


def _coronal_and_axial_indices(lungs_mask, body_mask):
    pts = np.argwhere(lungs_mask) if lungs_mask.any() else np.argwhere(body_mask)
    zc = int(np.clip(round(np.median(pts[:, 0])), 5, body_mask.shape[0] - 6))
    yc = int(np.clip(round(np.median(pts[:, 1])), 10, body_mask.shape[1] - 11))
    return yc, zc


def _uniform_tree_5lobes(ct_path, seg_dir):
    """Extract vessel trees strictly isolated per lobe (1..5) so branches never cross fissures."""
    ct = sitk.GetArrayFromImage(sitk.ReadImage(ct_path)).astype(np.float32)
    mc = preload_masks(seg_dir, names=LOBE_NAMES)
    lobes = [clean_cc(mc[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES]
    from run_4dct_case import extract_vessels_ct
    out = {"left": [], "right": []}
    for lid, m_lobe in enumerate(lobes):
        if not np.any(m_lobe):
            continue
        side_nm = "left" if lid < 2 else "right"
        empty = np.zeros_like(m_lobe)
        raw = extract_vessels_ct(ct, m_lobe if lid < 2 else empty, m_lobe if lid >= 2 else empty, SP_DEFAULT, target_vox=1.5)
        out[side_nm].extend([b["pts"].astype(np.float32) for b in raw[side_nm]])
    return out


def make_sheet1_k_sweep(data, out_path):
    """6 held-out patients (3 COPDgene, 3 DIR-Lab 4DCT): Coronal + Axial real CT vs Voxel PCA vs SMPL-Thorax K=0,3,15,Full."""
    show_pids = ["copd_01", "copd_03", "copd_10", "4dct_02", "4dct_06", "4dct_08"]
    pid_to_idx = {p["pid"]: idx for idx, p in enumerate(PATIENTS)}
    N = len(PATIENTS)
    W_all = np.stack([data[p["pid"]]["vec_exp"].astype(np.float64) for p in PATIENTS])
    F6_all = np.stack([data[p["pid"]]["frame6_exp"].astype(np.float64) for p in PATIENTS])
    Vox_all = np.stack([data[p["pid"]]["vox_hu_exp"].astype(np.float32).ravel() for p in PATIENTS]).astype(np.float64)

    fig, axes = plt.subplots(len(show_pids), 6, figsize=(21.5, 3.3 * len(show_pids)), facecolor="#0e1117")
    col_titles = [
        "Real Patient CT\n(Ground Truth)",
        "Voxel-Space HU PCA\n(K=3, 9 nums — blurry ribs)",
        "CT Code K=0\n(Mean Human, 6 frame nums)",
        "CT Code K=3\n(6 + 3 = 9 nums, LOPO)",
        "CT Code K=15\n(6 + 15 = 21 nums, LOPO)",
        "Full Patient CT Code\n(Exact Code + 3D Vessels)",
    ]

    for row, pid in enumerate(show_pids):
        i = pid_to_idx[pid]
        p = PATIENTS[i]
        tr = [j for j in range(N) if j != i]
        mu, sc, wt, S, Vt, sub_models = fit_canonical_pca_fold(W_all[tr])

        ct_gt = sitk.GetArrayFromImage(sitk.ReadImage(p["exp_ct"])).astype(np.float32)
        mc = preload_masks(p["exp_seg"], names=LOBE_NAMES)
        lobes_gt = [clean_cc(mc[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES]
        lungs_gt = np.logical_or.reduce(lobes_gt)
        fov, body_gt = compute_fov_and_body(ct_gt, lungs_gt, SP_DEFAULT)
        f6 = F6_all[i]
        yc, zc = _coronal_and_axial_indices(lungs_gt, body_gt)

        # Voxel PCA K=3
        v_mu = Vox_all[tr].mean(0)
        _, _, V_vt = np.linalg.svd(Vox_all[tr] - v_mu[None, :], full_matrices=False)
        vi = Vox_all[i] - v_mu
        v_rec3 = (v_mu + V_vt[:3].T @ (V_vt[:3] @ vi)).reshape(VOX_PCA_SHAPE).astype(np.float32)
        ct_vpca3 = np.where(fov, eval_canonical_grid_on_volume(v_rec3, f6, DOM_TORSO, ct_gt.shape, SP_DEFAULT, mode="nearest"), -1000.0)
        b_vp = np.stack([ndi.binary_fill_holes(s) for s in ((ct_vpca3 > -500.0) & fov)])
        m_vpca3 = {"body": b_vp, "lungs": (ct_vpca3 < -450.0) & ndi.binary_erosion(b_vp, structure=np.ones((1, 3, 3), bool), iterations=2), "lobe_id": np.zeros(ct_gt.shape, np.uint8)}
        sc_vp3 = _score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_vpca3, m_vpca3)

        vols_show = [(ct_gt, None)]
        vols_show.append((ct_vpca3, f"InBody R²={sc_vp3['r2_in_body']:.3f} | LungDice={sc_vp3['lung_dice']:.3f}"))

        for K in (0, 3, 15):
            w_hat, _ = project_canonical_pca(W_all[i], mu, sc, wt, sub_models, K)
            ct_k, m_k = render_canonical_ct(f6, w_hat, ct_gt.shape, SP_DEFAULT, fov_interior=fov)
            sck = _score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_k, m_k)
            vols_show.append((ct_k, f"InBody R²={sck['r2_in_body']:.3f} | LungDice={sck['lung_dice']:.3f}"))

        tr_ves = _uniform_tree_5lobes(p["exp_ct"], p["exp_seg"])
        ct_full, m_full = render_canonical_ct(f6, W_all[i].astype(np.float32), ct_gt.shape, SP_DEFAULT, fov_interior=fov, vessel_branches=tr_ves)
        sc_f = _score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_full, m_full)
        vols_show.append((ct_full, f"InBody R²={sc_f['r2_in_body']:.3f} | LungDice={sc_f['lung_dice']:.3f}"))

        # Stack Coronal (top, aspect-matched) + Axial (bottom) inside each panel for instant 3D verification!
        for col, (vol, subtitle) in enumerate(vols_show):
            ax = axes[row, col]
            cor = vol[::-1, yc, :]  # superior at top!
            cor_res = ndi.zoom(cor, (2.0 / 1.5, 1.0), order=1)
            axi = vol[zc, :, :]
            # Crop lateral empty air on 496mm 4DCT scans so anatomy fills panel cleanly
            b_x = np.nonzero(body_gt.any(axis=(0, 1)))[0]
            b_y = np.nonzero(body_gt.any(axis=(0, 2)))[0]
            pad = 12
            x0, x1 = max(int(b_x[0]) - pad, 0), min(int(b_x[-1]) + pad + 1, vol.shape[2])
            y0, y1 = max(int(b_y[0]) - pad, 0), min(int(b_y[-1]) + pad + 1, vol.shape[1])
            cor_c = _norm_hu(cor_res[:, x0:x1])
            axi_c = _norm_hu(axi[y0:y1, x0:x1])
            # Match widths and stack vertically with a 2-px cyan divider
            div = np.ones((2, cor_c.shape[1]), dtype=np.float32) * 0.45
            combo = np.vstack([cor_c, div, axi_c])
            ax.imshow(combo, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([]); ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_color("#30363d")
            if row == 0:
                ax.set_title(col_titles[col], color="white", fontsize=10.5, fontweight="bold", pad=7)
            if col == 0:
                ax.set_ylabel(f"{pid}\n(Coronal + Axial)", color="#58a6ff", fontsize=10.5, fontweight="bold")
            if subtitle:
                ax.text(0.5, 0.02, subtitle, transform=ax.transAxes, color="#7ee787" if col >= 2 else "#ffa657",
                        fontsize=8.6, fontweight="bold", ha="center", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117cc", edgecolor="none"))

    fig.suptitle("Held-Out Patient 3D CT Synthesis from 6 + K Numbers (Strict 20-Fold LOPO: COPDgene + DIR-Lab 4DCT)",
                 color="white", fontsize=14, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.982])
    fig.savefig(out_path, dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Wrote", out_path, flush=True)


def make_sheet2_modes_and_pose(data, out_path):
    """Top: Principal Human Thorax Shape Modes (PC1, PC2, PC3 at -2SD, Mean, +2SD).
       Bottom: Held-Out Exhale -> Inhale SMPL Breathing Pose Prediction B_P(theta) on COPDgene & 4DCT.
    """
    N = len(PATIENTS)
    W_all = np.stack([data[p["pid"]]["vec_exp"].astype(np.float64) for p in PATIENTS])
    W_insp = np.stack([data[p["pid"]]["vec_insp_in_exp"].astype(np.float64) for p in PATIENTS])
    F6_all = np.stack([data[p["pid"]]["frame6_exp"].astype(np.float64) for p in PATIENTS])
    P_meta = np.stack([data[p["pid"]]["pose_meta"].astype(np.float64) for p in PATIENTS])

    mu, sc, wt, S, Vt, _ = fit_canonical_pca_fold(W_all)
    f6_mean = F6_all.mean(0)
    # Canonical grid shape around mean human frame
    ref_shape = (150, 224, 224)
    # Center mean human inside ref_shape
    f6_vis = f6_mean.copy()
    f6_vis[:3] = np.array([155.0, 168.0, 168.0])

    fig = plt.figure(figsize=(20.5, 13.5), facecolor="#0e1117")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.18)

    # Top: 3 rows (PC1, PC2, PC3) x 3 cols (-2 SD, Mean, +2 SD) coronal + axial side-by-side
    gs_top = gs[0].subgridspec(3, 3, wspace=0.06, hspace=0.12)
    sd_modes = S / np.sqrt(max(N - 1, 1))
    mode_labels = [
        "PC1: Body Habitus\n& SubQ Adiposity",
        "PC2: Lung Inflation\n& Diaphragm Dome",
        "PC3: Rib-Cage Aspect\n& Mediastinum",
    ]
    for m_idx in range(3):
        for c_idx, mult in enumerate([-2.0, 0.0, 2.0]):
            ax = fig.add_subplot(gs_top[m_idx, c_idx])
            rec_j = mult * sd_modes[m_idx] * Vt[m_idx]
            w_m = (mu + (rec_j / wt) * sc).astype(np.float32)
            ct_m, masks_m = render_canonical_ct(f6_vis, w_m, ref_shape, SP_DEFAULT)
            yc, zc = _coronal_and_axial_indices(masks_m["lungs"], masks_m["body"])
            cor = ndi.zoom(ct_m[::-1, yc, :], (2.0 / 1.5, 1.0), order=1)
            axi = ct_m[zc, :, :]
            # Side-by-side coronal + axial
            h = min(cor.shape[0], axi.shape[0])
            panel = np.hstack([_norm_hu(cor[:h, 16:-16]), np.ones((h, 2), np.float32) * 0.4, _norm_hu(axi[:h, 16:-16])])
            ax.imshow(panel, cmap="gray", vmin=0.0, vmax=1.0)
            # Overlay cyan lung contour on coronal half
            l_cor = ndi.zoom(masks_m["lungs"][::-1, yc, :].astype(np.float32), (2.0 / 1.5, 1.0), order=0)[:h, 16:-16]
            ax.contour(l_cor, levels=[0.5], colors=["#39d353"], linewidths=0.9)
            ax.set_xticks([]); ax.set_yticks([])
            if m_idx == 0:
                t_str = f"{mult:+.0f} SD" if mult != 0 else "Population Mean (K=0)"
                ax.set_title(t_str, color="white", fontsize=11, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(mode_labels[m_idx], color="#58a6ff", fontsize=9.5, fontweight="bold")

    # Bottom: Held-Out LOPO Breathing Pose Prediction on 2 patients (copd_01 deep breath + 4dct_08 large tidal breath)
    gs_bot = gs[1].subgridspec(2, 4, wspace=0.06, hspace=0.14)
    theta1 = np.log(np.maximum(P_meta[:, 1], 0.2) / np.maximum(P_meta[:, 0], 0.2))
    theta2 = P_meta[:, 2] / F6_all[:, 4]
    dW = W_insp - W_all
    pose_pids = ["copd_01", "4dct_08"]
    pid_to_idx = {p["pid"]: idx for idx, p in enumerate(PATIENTS)}
    bot_titles = [
        "Real Exhale CT\n(Input Reference Scan)",
        "Real Inhale CT\n(Held-Out Ground Truth)",
        "LOPO CT Code Inhale\n(Exhale Code + 2-DOF Pose θ)",
        "Inhale Contour & Rib Alignment\n(Green=Real Inhale, Cyan=Code, Gold=Exhale)",
    ]

    for r_i, pid in enumerate(pose_pids):
        i = pid_to_idx[pid]
        p = PATIENTS[i]
        tr = [j for j in range(N) if j != i]
        dw_tr = np.where(~np.isnan(dW[tr]), dW[tr], 0.0)
        X_tr = np.c_[theta1[tr], theta2[tr]]
        P_basis = np.linalg.solve(X_tr.T @ X_tr + 0.08 * np.eye(2), X_tr.T @ dw_tr)

        w_pred_insp = (W_all[i] + theta1[i] * P_basis[0] + theta2[i] * P_basis[1]).astype(np.float32)
        ct_exp = sitk.GetArrayFromImage(sitk.ReadImage(p["exp_ct"])).astype(np.float32)
        ct_insp = sitk.GetArrayFromImage(sitk.ReadImage(p["insp_ct"])).astype(np.float32)
        mc_e = preload_masks(p["exp_seg"], names=LOBE_NAMES)
        mc_i = preload_masks(p["insp_seg"], names=LOBE_NAMES)
        le = np.logical_or.reduce([clean_cc(mc_e[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES])
        lobes_i = [clean_cc(mc_i[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES]
        li = np.logical_or.reduce(lobes_i)
        fov_i, body_i = compute_fov_and_body(ct_insp, li, SP_DEFAULT)

        tr_ves_e = _uniform_tree(p["exp_ct"], p["exp_seg"])
        ct_pr, m_pr = render_canonical_ct(F6_all[i], w_pred_insp, ct_insp.shape, SP_DEFAULT, fov_interior=fov_i)
        sc_p = _score_ct_and_masks(ct_insp, fov_i, body_i, lobes_i, ct_pr, m_pr)

        yc, _ = _coronal_and_axial_indices(li, body_i)
        b_x = np.nonzero(body_i.any(axis=(0, 1)))[0]
        x0, x1 = max(int(b_x[0]) - 10, 0), min(int(b_x[-1]) + 11, ct_insp.shape[2])

        c_exp = _norm_hu(ndi.zoom(ct_exp[::-1, yc, x0:x1], (2.0 / 1.5, 1.0), order=1))
        c_ins = _norm_hu(ndi.zoom(ct_insp[::-1, yc, x0:x1], (2.0 / 1.5, 1.0), order=1))
        c_prd = _norm_hu(ndi.zoom(ct_pr[::-1, yc, x0:x1], (2.0 / 1.5, 1.0), order=1))

        le_c = ndi.zoom(le[::-1, yc, x0:x1].astype(np.float32), (2.0 / 1.5, 1.0), order=0)
        li_c = ndi.zoom(li[::-1, yc, x0:x1].astype(np.float32), (2.0 / 1.5, 1.0), order=0)
        lp_c = ndi.zoom(m_pr["lungs"][::-1, yc, x0:x1].astype(np.float32), (2.0 / 1.5, 1.0), order=0)

        for col_i, img in enumerate([c_exp, c_ins, c_prd, c_ins]):
            ax = fig.add_subplot(gs_bot[r_i, col_i])
            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            if col_i == 3:
                ax.contour(le_c, levels=[0.5], colors=["#ffd33d"], linewidths=1.0, linestyles="--")
                ax.contour(li_c, levels=[0.5], colors=["#39d353"], linewidths=1.2)
                ax.contour(lp_c, levels=[0.5], colors=["#58a6ff"], linewidths=1.2)
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(bot_titles[col_i], color="white", fontsize=10, fontweight="bold")
            if col_i == 0:
                dv = (P_meta[i, 1] - P_meta[i, 0]) * 1000.0
                ax.set_ylabel(f"{pid}\n(dV = +{dv:.0f} mL)", color="#7ee787", fontsize=10, fontweight="bold")
            if col_i == 2:
                ax.text(0.5, 0.03, f"Inhale R²={sc_p['r2']:.3f} | LungDice={sc_p['lung_dice']:.3f}",
                        transform=ax.transAxes, color="#7ee787", fontsize=8.8, fontweight="bold", ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117cc", edgecolor="none"))

    fig.suptitle("Learned Human Thoracic Shape Basis (+/- 2 SD) & Cross-Regime Breathing Pose Prediction B_P(theta)",
                 color="white", fontsize=14, fontweight="bold", y=0.985)
    fig.savefig(out_path, dpi=145, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out_path, flush=True)


def make_sheet3_zero_dose_skin(data, out_path):
    """Zero-Dose (0 mGy) External 3D Skin Surface -> Predicted Internal 3D Anatomy & Synthetic CT (20-Fold LOPO)."""
    show_pids = ["copd_01", "copd_05", "copd_09", "4dct_03", "4dct_07", "4dct_10"]
    pid_to_idx = {p["pid"]: idx for idx, p in enumerate(PATIENTS)}
    N = len(PATIENTS)
    W_all = np.stack([data[p["pid"]]["vec_exp"].astype(np.float64) for p in PATIENTS])
    F6_all = np.stack([data[p["pid"]]["frame6_exp"].astype(np.float64) for p in PATIENTS])
    skin_o = sum(BLOCK_SIZES[b] for b in BLOCK_ORDER[:BLOCK_ORDER.index("skin_sdf")])
    skin_sl = slice(skin_o, skin_o + BLOCK_SIZES["skin_sdf"])

    fig, axes = plt.subplots(len(show_pids), 4, figsize=(16.5, 3.2 * len(show_pids)), facecolor="#0e1117")
    titles = [
        "0 mGy Input Only:\nObserved Exterior 3D Skin Shell",
        "Predicted Internal 3D CT\n(0 mGy Skin -> Internal PCA, LOPO)",
        "Real Patient CT\n(Held-Out Ground Truth)",
        "Predicted Internal Anatomy on Real CT\n(Cyan=Pred Lungs, Green=True Lungs, Lime=Pred Ribs)",
    ]

    for row, pid in enumerate(show_pids):
        i = pid_to_idx[pid]
        p = PATIENTS[i]
        tr = [j for j in range(N) if j != i]
        mu, sc, wt, S, Vt, _ = fit_canonical_pca_fold(W_all[tr])

        Sk_tr = W_all[tr, skin_sl]
        mu_s, sc_s, Sk_imp = _fold_impute_and_scale(Sk_tr)
        _, _, Vt_s = np.linalg.svd((Sk_imp - mu_s[None, :]) / sc_s, full_matrices=False)
        Ks_dim = 8
        Vs = Vt_s[:Ks_dim]
        Z_tr = ((Sk_imp - mu_s[None, :]) / sc_s) @ Vs.T
        W_tr_imp = np.where(~np.isnan(W_all[tr]), W_all[tr], mu[None, :])
        Y_tr = (W_tr_imp - mu[None, :]) / sc[None, :]
        reg_B = np.linalg.solve(Z_tr.T @ Z_tr + 4.0 * np.eye(Ks_dim), Z_tr.T @ Y_tr)

        sk_i = W_all[i, skin_sl]
        obs_si = ~np.isnan(sk_i)
        Vs_obs = Vs[:, obs_si]
        z_i = np.linalg.solve(Vs_obs @ Vs_obs.T + 1e-3 * np.eye(Ks_dim), Vs_obs @ ((sk_i[obs_si] - mu_s[obs_si]) / sc_s))
        w_pred = (mu + (z_i @ reg_B) * sc).astype(np.float32)
        w_pred[skin_sl] = np.where(obs_si, sk_i.astype(np.float32), w_pred[skin_sl])

        ct_gt = sitk.GetArrayFromImage(sitk.ReadImage(p["exp_ct"])).astype(np.float32)
        mc = preload_masks(p["exp_seg"], names=LOBE_NAMES)
        lobes_gt = [clean_cc(mc[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES]
        lungs_gt = np.logical_or.reduce(lobes_gt)
        fov, body_gt = compute_fov_and_body(ct_gt, lungs_gt, SP_DEFAULT)
        ct_pr, m_pr = render_canonical_ct(F6_all[i], w_pred, ct_gt.shape, SP_DEFAULT, fov_interior=fov)
        sc_fr = _score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_pr, m_pr)

        yc, zc = _coronal_and_axial_indices(lungs_gt, body_gt)
        b_x = np.nonzero(body_gt.any(axis=(0, 1)))[0]
        b_y = np.nonzero(body_gt.any(axis=(0, 2)))[0]
        x0, x1 = max(int(b_x[0]) - 10, 0), min(int(b_x[-1]) + 11, ct_gt.shape[2])
        y0, y1 = max(int(b_y[0]) - 10, 0), min(int(b_y[-1]) + 11, ct_gt.shape[1])

        def _stack_ca(vol):
            c_s = _norm_hu(ndi.zoom(vol[::-1, yc, x0:x1], (2.0 / 1.5, 1.0), order=1))
            a_s = _norm_hu(vol[zc, y0:y1, x0:x1])
            return np.vstack([c_s, np.ones((2, c_s.shape[1]), np.float32) * 0.4, a_s])

        skin_shell = np.where(body_gt & fov, 40.0, -1000.0).astype(np.float32)
        panels = [_stack_ca(skin_shell), _stack_ca(ct_pr), _stack_ca(ct_gt), _stack_ca(ct_gt)]
        for col in range(4):
            ax = axes[row, col]
            ax.imshow(panels[col], cmap="gray", vmin=0.0, vmax=1.0)
            if col == 3:
                lg_t = np.vstack([ndi.zoom(lungs_gt[::-1, yc, x0:x1].astype(np.float32), (2.0 / 1.5, 1.0), order=0),
                                  np.zeros((2, x1 - x0), np.float32), lungs_gt[zc, y0:y1, x0:x1].astype(np.float32)])
                lg_p = np.vstack([ndi.zoom(m_pr["lungs"][::-1, yc, x0:x1].astype(np.float32), (2.0 / 1.5, 1.0), order=0),
                                  np.zeros((2, x1 - x0), np.float32), m_pr["lungs"][zc, y0:y1, x0:x1].astype(np.float32)])
                bn_p = np.vstack([ndi.zoom(m_pr["bone"][::-1, yc, x0:x1].astype(np.float32), (2.0 / 1.5, 1.0), order=0),
                                  np.zeros((2, x1 - x0), np.float32), m_pr["bone"][zc, y0:y1, x0:x1].astype(np.float32)])
                ax.contour(lg_t, levels=[0.5], colors=["#39d353"], linewidths=1.1)
                ax.contour(lg_p, levels=[0.5], colors=["#58a6ff"], linewidths=1.1)
                ax.contour(bn_p, levels=[0.5], colors=["#d2a8ff"], linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], color="white", fontsize=10.5, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{pid}", color="#58a6ff", fontsize=11, fontweight="bold")
            if col == 1:
                ax.text(0.5, 0.02, f"0 mGy -> CT R²={sc_fr['r2']:.3f} | LungDice={sc_fr['lung_dice']:.3f}",
                        transform=ax.transAxes, color="#7ee787", fontsize=8.8, fontweight="bold", ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117cc", edgecolor="none"))

    fig.suptitle("Zero-Dose (0 mGy) External 3D Skin Surface -> Predicted Internal 3D Anatomy & Synthetic CT (Strict 20-Fold LOPO)",
                 color="white", fontsize=13.5, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.982])
    fig.savefig(out_path, dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Wrote", out_path, flush=True)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(os.path.dirname(__file__), "..", "results")
    only = sys.argv[sys.argv.index("--sheet") + 1] if "--sheet" in sys.argv else "all"
    os.makedirs(out_dir, exist_ok=True)
    data = ensure_all_cached(max_workers=3)
    if only in ("all", "1"):
        make_sheet1_k_sweep(data, os.path.join(out_dir, "check_smpl_lopo_k_sweep.png"))
    if only in ("all", "2"):
        make_sheet2_modes_and_pose(data, os.path.join(out_dir, "check_smpl_modes_and_pose.png"))
    if only in ("all", "3"):
        make_sheet3_zero_dose_skin(data, os.path.join(out_dir, "check_smpl_zero_dose_skin_to_ct.png"))


if __name__ == "__main__":
    main()
