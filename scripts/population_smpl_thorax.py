"""20-patient (40-scan) renderable SMPL-Thorax population shape & breathing-pose model.

Pools all 10 COPDgene patients (Exhale & Inhale) and all 10 DIR-Lab 4DCT patients (T50 Exhale & T00 Inhale)
on the unified 2.0 x 1.5 x 1.5 mm superior-up coordinate frame:
  M(F6, beta, theta) = T_{F6}( W_mean + B_S * beta + B_P * theta ) -> 3D Synthetic CT Volume

Evaluates four strict Leave-One-Patient-Out (LOPO, zero test leakage into means, scales, or bases) benchmarks:
  1. Direct apple-to-apple diagnostic comparison on the 7-block metric (population_pca2.py baseline N=9 vs N=20,
     6-DOF thoracic similarity frame normalization, and geometry-weighted / block-factorized PCA).
  2. Full 3D Synthetic CT rendering & 3D anatomical Dice from 6 + K numbers (K = 0, 3, 8, 15) across all 20
     held-out patients, compared side-by-side against a Voxel-Space Canonical HU PCA baseline.
  3. Zero-dose (0 mGy) External 3D Skin Surface -> Internal 3D Anatomy & Synthetic CT completion (20-fold LOPO).
  4. SMPL Respiratory Pose B_P(theta) across all 20 paired Exhale -> Inhale scans (20-fold LOPO + strict
     cross-regime transfer between quiet tidal 4DCT and deep breath-hold COPDgene).

Usage:
  python scripts/population_smpl_thorax.py           # builds cache (if needed) & runs all 4 LOPO benchmarks
"""
import os, sys, ast, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from local_config import DIBH, TS4D
from run_4dct_case import extract_vessels_ct
from smpl_thorax_codec import (
    SP_DEFAULT, DOM_TORSO, SHAPES, BLOCK_ORDER, BLOCK_SIZES, TOTAL_CANONICAL_NUMBERS,
    LOBE_NAMES, encode_scan, pack_blocks, unpack_blocks, render_canonical_ct,
    sample_canonical_grid, eval_canonical_grid_on_volume, compute_fov_and_body,
    clean_cc, preload_masks
)

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "smpl_thorax_cache")
OUT_JSON = os.path.join(os.path.dirname(__file__), "..", "results", "population_smpl_thorax.json")
VOX_PCA_SHAPE = (28, 36, 36)

PATIENTS = (
    [dict(pid=f"copd_{c:02d}", cohort="copd", idx=c,
          exp_ct=f"{DIBH}/data/copd_ds/copd_{c:02d}_exp.nii.gz",
          exp_seg=f"{DIBH}/seg_copd/copd_{c:02d}_exp",
          insp_ct=f"{DIBH}/data/copd_ds/copd_{c:02d}_insp.nii.gz",
          insp_seg=f"{DIBH}/seg_copd/copd_{c:02d}_insp") for c in range(1, 11)]
    + [dict(pid=f"4dct_{c:02d}", cohort="4dct", idx=c,
            exp_ct=f"{TS4D}/ct/case{c:02d}_T50.nii.gz",
            exp_seg=f"{TS4D}/seg/case{c:02d}_T50",
            insp_ct=f"{TS4D}/ct/case{c:02d}_T00.nii.gz",
            insp_seg=f"{TS4D}/seg/case{c:02d}_T00") for c in range(1, 11)]
)


def _uniform_tree(ct_path, seg_dir):
    ct = sitk.GetArrayFromImage(sitk.ReadImage(ct_path)).astype(np.float32)
    mc = preload_masks(seg_dir, names=LOBE_NAMES)
    lobes = [clean_cc(mc[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES]
    L_m = lobes[0] | lobes[1]
    R_m = lobes[2] | lobes[3] | lobes[4]
    raw_tr = extract_vessels_ct(ct, L_m, R_m, SP_DEFAULT, target_vox=1.5)
    return {s: [b["pts"].astype(np.float32) for b in raw_tr[s]] for s in ("left", "right")}


def _encode_one_patient(p):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cp = os.path.join(CACHE_DIR, f"{p['pid']}.npz")
    if os.path.exists(cp):
        d = np.load(cp, allow_pickle=False)
        if int(d["vec_exp"].shape[0]) == TOTAL_CANONICAL_NUMBERS:
            return p["pid"], False

    t0 = time.time()
    tr_exp = _uniform_tree(p["exp_ct"], p["exp_seg"])
    f6_exp, org_exp, blk_exp, leg_exp = encode_scan(p["exp_ct"], p["exp_seg"], tr_exp, fixed_frame6=None)

    tr_insp = _uniform_tree(p["insp_ct"], p["insp_seg"])
    # Encode Inhale BOTH in fixed Exhale frame (for SMPL breathing pose delta_w!) and its own frame
    _, _, blk_insp_in_exp, _ = encode_scan(p["insp_ct"], p["insp_seg"], tr_insp, fixed_frame6=f6_exp)
    f6_insp, org_insp, blk_insp_own, _ = encode_scan(p["insp_ct"], p["insp_seg"], tr_insp, fixed_frame6=None)

    # Also sample raw CT HU in canonical torso frame for the Voxel-Space HU PCA baseline!
    ct_e = sitk.GetArrayFromImage(sitk.ReadImage(p["exp_ct"])).astype(np.float32)
    ct_i = sitk.GetArrayFromImage(sitk.ReadImage(p["insp_ct"])).astype(np.float32)
    vox_hu_exp = sample_canonical_grid(ct_e, f6_exp, DOM_TORSO, VOX_PCA_SHAPE, SP_DEFAULT, fov_interior=None)
    vox_hu_insp_in_exp = sample_canonical_grid(ct_i, f6_exp, DOM_TORSO, VOX_PCA_SHAPE, SP_DEFAULT, fov_interior=None)

    # Exact lung volumes (Liters) & anterior chest skin shift (mm) for breathing pose surrogates
    mc_e = preload_masks(p["exp_seg"], names=LOBE_NAMES)
    mc_i = preload_masks(p["insp_seg"], names=LOBE_NAMES)
    le = np.logical_or.reduce([clean_cc(mc_e[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES])
    li = np.logical_or.reduce([clean_cc(mc_i[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES])
    vox_L = float(np.prod(SP_DEFAULT)) / 1e6
    vol_exp_L = float(le.sum() * vox_L)
    vol_insp_L = float(li.sum() * vox_L)

    # External torso bounding statistics (observable by 0 mGy optical surface scan!)
    _, body_e = compute_fov_and_body(ct_e, le, SP_DEFAULT)
    _, body_i = compute_fov_and_body(ct_i, li, SP_DEFAULT)
    b_pts_e = np.argwhere(body_e) * SP_DEFAULT[None, :]
    # Anterior chest wall y at mid-thorax (small y = anterior)
    z_mid_e = f6_exp[0]
    band_e = np.abs(b_pts_e[:, 0] - z_mid_e) < 30.0
    y_ant_e = float(np.percentile(b_pts_e[band_e, 1], 3.0)) if band_e.any() else float(np.percentile(b_pts_e[:, 1], 3.0))
    b_pts_i = np.argwhere(body_i) * SP_DEFAULT[None, :]
    band_i = np.abs(b_pts_i[:, 0] - z_mid_e) < 30.0
    y_ant_i = float(np.percentile(b_pts_i[band_i, 1], 3.0)) if band_i.any() else float(np.percentile(b_pts_i[:, 1], 3.0))
    dy_ant_chest_mm = float(y_ant_e - y_ant_i)  # positive when anterior chest expands forward (-y)!

    # Pure external optical descriptors (in scan frame, without knowing internal spine/lungs):
    ext_z05, ext_y03, ext_x03 = np.percentile(b_pts_e, [5.0, 3.0, 3.0], axis=0)
    ext_z95, ext_y97, ext_x97 = np.percentile(b_pts_e, [95.0, 97.0, 97.0], axis=0)
    ext_box6 = np.array([
        0.5 * (ext_z05[0] + ext_z95[0]),
        0.5 * (ext_y03[1] + ext_y97[1]),
        0.5 * (ext_x03[2] + ext_x97[2]),
        ext_z95[0] - ext_z05[0],
        ext_y97[1] - ext_y03[1],
        ext_x97[2] - ext_x03[2],
    ], dtype=np.float32)

    save_kw = dict(
        frame6_exp=f6_exp, org_exp=org_exp,
        frame6_insp=f6_insp, org_insp=org_insp,
        vec_exp=pack_blocks(blk_exp),
        vec_insp_in_exp=pack_blocks(blk_insp_in_exp),
        vec_insp_own=pack_blocks(blk_insp_own),
        vox_hu_exp=vox_hu_exp.astype(np.float16),
        vox_hu_insp_in_exp=vox_hu_insp_in_exp.astype(np.float16),
        pose_meta=np.array([vol_exp_L, vol_insp_L, dy_ant_chest_mm], dtype=np.float32),
        ext_box6=ext_box6,
    )
    for k, v in leg_exp.items():
        save_kw[f"leg_{k}"] = v
    np.savez(cp, **save_kw)
    print(f"Encoded {p['pid']} (exp+insp) in {time.time()-t0:.1f}s | V_exp={vol_exp_L:.2f}L -> V_insp={vol_insp_L:.2f}L (d_chest={dy_ant_chest_mm:+.1f}mm)", flush=True)
    return p["pid"], True


def ensure_all_cached(max_workers=3):
    os.makedirs(CACHE_DIR, exist_ok=True)
    todo = []
    for p in PATIENTS:
        cp = os.path.join(CACHE_DIR, f"{p['pid']}.npz")
        if os.path.exists(cp):
            try:
                d = np.load(cp, allow_pickle=False)
                if int(d["vec_exp"].shape[0]) == TOTAL_CANONICAL_NUMBERS:
                    continue
            except Exception:
                pass
        todo.append(p)
    if todo:
        print(f"Encoding {len(todo)} patients across {max_workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            list(ex.map(_encode_one_patient, todo))
    data = {}
    for p in PATIENTS:
        d = np.load(os.path.join(CACHE_DIR, f"{p['pid']}.npz"), allow_pickle=False)
        data[p["pid"]] = {k: d[k] for k in d.files}
    return data


def _fold_impute_and_scale(X_tr):
    """Strictly fold-internal mean imputation and RMS block scale."""
    obs = ~np.isnan(X_tr)
    mu = np.zeros(X_tr.shape[1], dtype=np.float64)
    for j in range(X_tr.shape[1]):
        if obs[:, j].any():
            mu[j] = float(X_tr[obs[:, j], j].mean())
    Y = np.where(obs, X_tr, mu[None, :])
    dif = Y - mu[None, :]
    rms = float(np.sqrt(np.maximum((dif ** 2).sum() / len(X_tr), 1e-12)))
    return mu, rms, Y


def run_benchmark1_legacy7(data):
    """Benchmark 1: Direct apple-to-apple diagnostic comparison on the 7-block program."""
    leg_blocks = ["ribs", "vert", "bones", "skin", "lungs", "vessels", "mat"]

    def _eval_subset(pids, mode="trans_joint", Ks=(0, 1, 3, 5, 7)):
        N = len(pids)
        F6 = np.stack([data[p]["frame6_exp"].astype(np.float64) for p in pids])
        L_all = F6[:, 3:6]
        L_bar_all = (L_all[:, 0] * L_all[:, 1] * L_all[:, 2]) ** (1.0 / 3.0)

        X_raw = {b: np.stack([data[p][f"leg_{b}"].astype(np.float64) for p in pids]) for b in leg_blocks}

        # Build similarity-normalized representation for mode in ("sim_joint", "sim_block")
        def _to_norm(Xb, b, idx):
            Lb = L_bar_all[idx]
            L3 = L_all[idx]
            if b in ("ribs", "vert", "bones", "skin", "lungs"):
                # Pure isotropic thoracic scale normalization (/ L_bar) preserves SH orthogonality & angle metrics!
                return Xb / Lb[:, None]
            return Xb.copy()

        def _from_norm(Zn, b, i_single):
            Lb = L_bar_all[i_single]
            if b in ("ribs", "vert", "bones", "skin", "lungs"):
                return Zn * Lb
            return Zn

        # Geometry-prioritized block weights (prevents 10 HU numbers from dominating 3,800 3D geometry numbers)
        w_blk = {"ribs": 1.0, "vert": 1.0, "bones": 0.8, "skin": 1.0, "lungs": 1.2, "vessels": 0.6, "mat": 0.25}

        res_K = {}
        for K in Ks:
            if K >= N:
                continue
            errs = {b: [] for b in leg_blocks}
            for i in range(N):
                tr = [j for j in range(N) if j != i]
                if mode == "trans_joint":
                    imp, mu, sc = {}, {}, {}
                    for b in leg_blocks:
                        mu[b], sc[b], imp[b] = _fold_impute_and_scale(X_raw[b][tr])
                    Jt = np.concatenate([(imp[b] - mu[b][None, :]) / sc[b] for b in leg_blocks], axis=1)
                    _, _, Vt = np.linalg.svd(Jt, full_matrices=False)
                    Vk = Vt[:K]
                    obs_i = {b: ~np.isnan(X_raw[b][i]) for b in leg_blocks}
                    xi = {b: np.where(obs_i[b], X_raw[b][i], mu[b]) for b in leg_blocks}
                    ji = np.concatenate([(xi[b] - mu[b]) / sc[b] for b in leg_blocks])
                    rec = Vk.T @ (Vk @ ji) if K > 0 else np.zeros_like(ji)
                    o = 0
                    for b in leg_blocks:
                        w = X_raw[b].shape[1]
                        pred_b = mu[b] + rec[o:o + w] * sc[b]
                        e = (pred_b - X_raw[b][i])[obs_i[b]]
                        if len(e):
                            errs[b].append(float(np.sqrt(np.mean(e ** 2))))
                        o += w
                elif mode == "sim_joint":
                    Xn = {b: _to_norm(X_raw[b], b, np.arange(N)) for b in leg_blocks}
                    imp, mu, sc = {}, {}, {}
                    for b in leg_blocks:
                        mu[b], sc[b], imp[b] = _fold_impute_and_scale(Xn[b][tr])
                    Jt = np.concatenate([w_blk[b] * (imp[b] - mu[b][None, :]) / sc[b] for b in leg_blocks], axis=1)
                    _, _, Vt = np.linalg.svd(Jt, full_matrices=False)
                    Vk = Vt[:K]
                    obs_i = {b: ~np.isnan(Xn[b][i]) for b in leg_blocks}
                    xi = {b: np.where(obs_i[b], Xn[b][i], mu[b]) for b in leg_blocks}
                    ji = np.concatenate([w_blk[b] * (xi[b] - mu[b]) / sc[b] for b in leg_blocks])
                    rec = Vk.T @ (Vk @ ji) if K > 0 else np.zeros_like(ji)
                    o = 0
                    for b in leg_blocks:
                        w = Xn[b].shape[1]
                        pred_norm = mu[b] + (rec[o:o + w] / w_blk[b]) * sc[b]
                        pred_mm = _from_norm(pred_norm, b, i)
                        e = (pred_mm - X_raw[b][i])[obs_i[b]]
                        if len(e):
                            errs[b].append(float(np.sqrt(np.mean(e ** 2))))
                        o += w
                elif mode == "sim_block":
                    Xn = {b: _to_norm(X_raw[b], b, np.arange(N)) for b in leg_blocks}
                    for b in leg_blocks:
                        mu_b, sc_b, imp_b = _fold_impute_and_scale(Xn[b][tr])
                        Kb = min(K, imp_b.shape[0] - 1, imp_b.shape[1])
                        _, _, Vt = np.linalg.svd(imp_b - mu_b[None, :], full_matrices=False)
                        Vk = Vt[:Kb]
                        obs_ib = ~np.isnan(Xn[b][i])
                        xib = np.where(obs_ib, Xn[b][i], mu_b) - mu_b
                        rec_b = Vk.T @ (Vk @ xib) if Kb > 0 else np.zeros_like(xib)
                        pred_mm = _from_norm(mu_b + rec_b, b, i)
                        e = (pred_mm - X_raw[b][i])[obs_ib]
                        if len(e):
                            errs[b].append(float(np.sqrt(np.mean(e ** 2))))
            res_K[f"K={K}"] = {b: round(float(np.mean(errs[b])), 3) for b in leg_blocks}
        return res_K

    pids_9 = [f"copd_{c:02d}" for c in range(1, 10)]
    pids_20 = [p["pid"] for p in PATIENTS]

    m0_9 = _eval_subset(pids_9, mode="trans_joint", Ks=(0, 1, 3, 5, 7))
    m1_20 = _eval_subset(pids_20, mode="trans_joint", Ks=(0, 1, 3, 5, 7, 10, 15))
    m2_20 = _eval_subset(pids_20, mode="sim_joint", Ks=(0, 1, 3, 5, 7, 10, 15))
    m3_20 = _eval_subset(pids_20, mode="sim_block", Ks=(0, 1, 3, 5, 7, 10, 15))

    def _ratios(tbl, ref_k0):
        return {k: {b: round(v[b] / ref_k0[b], 2) for b in leg_blocks} for k, v in tbl.items()}

    return dict(
        M0_N9_trans_joint=dict(rmse=m0_9, ratio_to_unscaled_K0=_ratios(m0_9, m0_9["K=0"])),
        M1_N20_trans_joint=dict(rmse=m1_20, ratio_to_unscaled_K0=_ratios(m1_20, m1_20["K=0"])),
        M2_N20_frame6_sim_joint=dict(rmse=m2_20, ratio_to_unscaled_K0=_ratios(m2_20, m1_20["K=0"])),
        M3_N20_frame6_sim_block=dict(rmse=m3_20, ratio_to_unscaled_K0=_ratios(m3_20, m1_20["K=0"])),
    )


# Canonical block weights for unified K-number SMPL-Thorax latent vector beta_K
CAN_WEIGHTS = {
    "lungs_sdf": 1.35,
    "lobes_sdf": 1.00,
    "skin_sdf": 1.35,
    "d_fat": 0.90,
    "f_visc": 0.55,
    "ribs": 1.10,
    "vert": 0.80,
    "long_bones": 0.65,
    "scapulae": 0.55,
    "cartilages": 0.50,
    "airways": 0.65,
    "gi_gas": 0.55,
    "organ_hu": 0.65,
    "lung_density": 0.85,
    "vessels_stat": 0.35,
    "mat": 0.35,
}


# 3-Subspace Factorized SMPL-Thorax Latent Architecture (same total K = K_ext + K_cage + K_mat numbers per patient,
# preventing p >> N spurious cross-block coupling between outer arm/fat habitus, internal rib/lung cage, and HU materials!)
SUBSPACE_BLOCKS = {
    "ext": ["skin_sdf", "d_fat", "f_visc"],
    "cage": ["lungs_sdf", "lobes_sdf", "ribs", "vert", "long_bones", "scapulae", "cartilages", "airways"],
    "mat": ["lung_density", "organ_hu", "gi_gas", "vessels_stat", "mat"],
}
K_SPLITS = {
    0: (0, 0, 0),
    3: (1, 1, 1),
    8: (3, 3, 2),
    15: (6, 6, 3),
}


def _block_slice(b):
    o = sum(BLOCK_SIZES[k] for k in BLOCK_ORDER[:BLOCK_ORDER.index(b)])
    return slice(o, o + BLOCK_SIZES[b])


def fit_canonical_pca_fold(W_tr):
    """Fit both unified joint PCA and 3-subspace factorized PCA strictly on training rows W_tr (N_tr, D)."""
    N_tr, D = W_tr.shape
    mu = np.zeros(D, dtype=np.float64)
    sc = np.ones(D, dtype=np.float64)
    wt = np.ones(D, dtype=np.float64)
    obs_freq = np.mean(~np.isnan(W_tr), axis=0)
    J_full = np.zeros((N_tr, D), dtype=np.float64)

    for b in BLOCK_ORDER:
        sl = _block_slice(b)
        Xb = W_tr[:, sl]
        mu_b, sc_b, Yb = _fold_impute_and_scale(Xb)
        # Downweight rarely-observed outer-FOV arm corners (< 45% observed across training cohort)
        freq_w = np.where(obs_freq[sl] >= 0.45, 1.0, 0.20)
        wb = CAN_WEIGHTS[b] * freq_w
        mu[sl] = mu_b
        sc[sl] = sc_b
        wt[sl] = wb
        J_full[:, sl] = wb[None, :] * (Yb - mu_b[None, :]) / sc_b

    _, S_joint, Vt_joint = np.linalg.svd(J_full, full_matrices=False)

    sub_models = {}
    for sname, blist in SUBSPACE_BLOCKS.items():
        cols = np.concatenate([np.arange(_block_slice(b).start, _block_slice(b).stop) for b in blist])
        _, S_s, Vt_s = np.linalg.svd(J_full[:, cols], full_matrices=False)
        sub_models[sname] = (cols, S_s, Vt_s, N_tr)

    return mu, sc, wt, S_joint, Vt_joint, sub_models


def project_canonical_pca(w_obs, mu, sc, wt, Vt_or_sub, K, S_joint=None, N_tr=19):
    """Project unseen w_obs onto K total shape numbers (using 3-subspace factorized MAP if dict, else joint MAP)."""
    if K == 0:
        return mu.astype(np.float32), np.zeros(0, dtype=np.float64)

    if isinstance(Vt_or_sub, dict):
        sub_models = Vt_or_sub
        k_ext, k_cage, k_mat = K_SPLITS[K]
        w_hat = mu.copy()
        betas = []
        for sname, ks in (("ext", k_ext), ("cage", k_cage), ("mat", k_mat)):
            if ks <= 0:
                continue
            cols, S_s, Vt_s, n_tr = sub_models[sname]
            Vk = Vt_s[:ks]
            Sk = S_s[:ks]
            w_sub = w_obs[cols]
            obs = ~np.isnan(w_sub)
            y_obs = wt[cols][obs] * (w_sub[obs] - mu[cols][obs]) / sc[cols][obs]
            Vk_obs = Vk[:, obs]
            # Empirical-Bayes MAP prior shrinkage proportional to (n_tr - 1) / S_k^2 prevents high-mode blowup
            obs_ratio = max(float(obs.mean()), 0.15)
            prior_prec = 0.06 * obs_ratio * float(max(n_tr - 1, 1)) / np.maximum(Sk ** 2, 1e-6)
            A = Vk_obs @ Vk_obs.T + np.diag(prior_prec)
            b_s = np.linalg.solve(A, Vk_obs @ y_obs)
            rec_s = Vk.T @ b_s
            w_hat[cols] = mu[cols] + (rec_s / np.maximum(wt[cols], 1e-6)) * sc[cols]
            betas.append(b_s)
        return w_hat.astype(np.float32), np.concatenate(betas) if betas else np.zeros(0)

    Vk = Vt_or_sub[:K]
    obs = ~np.isnan(w_obs)
    y_obs = (wt[obs] * (w_obs[obs] - mu[obs]) / sc[obs])
    Vk_obs = Vk[:, obs]
    if S_joint is not None:
        Sk = S_joint[:K]
        prior_prec = 0.06 * float(max(N_tr - 1, 1)) / np.maximum(Sk ** 2, 1e-6)
        A = Vk_obs @ Vk_obs.T + np.diag(prior_prec)
    else:
        A = Vk_obs @ Vk_obs.T + 1e-3 * np.eye(K)
    beta = np.linalg.solve(A, Vk_obs @ y_obs)
    rec_j = Vk.T @ beta
    w_hat = mu + (rec_j / np.maximum(wt, 1e-6)) * sc
    return w_hat.astype(np.float32), beta


def _dice(a, b):
    inter = int(np.logical_and(a, b).sum())
    den = int(a.sum()) + int(b.sum())
    return float(2.0 * inter / max(den, 1))


def _score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_syn, m_out):
    lungs_gt = np.logical_or.reduce(lobes_gt)
    eval_m = (body_gt | m_out["body"]) & fov
    dif = ct_gt[eval_m] - ct_syn[eval_m]
    ss_res = float(np.sum(dif ** 2))
    ss_tot = float(np.sum((ct_gt[eval_m] - ct_gt[eval_m].mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-9)
    rmse = float(np.sqrt(ss_res / max(int(eval_m.sum()), 1)))

    # Interior anatomy R2 inside true patient body_gt & fov (decouples internal organ accuracy from air edge)
    in_b = body_gt & fov
    dif_in = ct_gt[in_b] - ct_syn[in_b]
    r2_in = 1.0 - float(np.sum(dif_in ** 2)) / max(float(np.sum((ct_gt[in_b] - ct_gt[in_b].mean()) ** 2)), 1e-9)
    rmse_in = float(np.sqrt(np.mean(dif_in ** 2)))

    d_body = _dice(body_gt & fov, m_out["body"] & fov)
    d_lung = _dice(lungs_gt, m_out["lungs"])
    d_5lobe = float(np.mean([_dice(lobes_gt[k], m_out["lobe_id"] == (k + 1)) for k in range(5)]))
    return dict(
        r2=round(r2, 4), rmse_hu=round(rmse, 1),
        r2_in_body=round(r2_in, 4), rmse_in_body_hu=round(rmse_in, 1),
        body_dice=round(d_body, 4), lung_dice=round(d_lung, 4), lobe5_dice=round(d_5lobe, 4)
    )


def run_benchmark2_and_3_lopo_ct(data):
    """Benchmarks 2 & 3 across all 20 held-out patients (strict 20-fold LOPO):
       - Benchmark 2: Full 3D Synthetic CT & 3D Dice at K = 0, 3, 8, 15, Full Program, vs Voxel-HU PCA (K = 0, 3, 8, 15)
       - Benchmark 3: Zero-Dose External 3D Skin Surface -> Internal 3D Anatomy & Synthetic CT (pure 0 mGy & framed)
    """
    pids = [p["pid"] for p in PATIENTS]
    N = len(pids)
    W_all = np.stack([data[pid]["vec_exp"].astype(np.float64) for pid in pids])
    F6_all = np.stack([data[pid]["frame6_exp"].astype(np.float64) for pid in pids])
    Ext_all = np.stack([data[pid]["ext_box6"].astype(np.float64) for pid in pids])
    Vox_all = np.stack([data[pid]["vox_hu_exp"].astype(np.float32).ravel() for pid in pids]).astype(np.float64)

    # Identify slice indices of skin_sdf vs internal blocks
    skin_o = sum(BLOCK_SIZES[b] for b in BLOCK_ORDER[:BLOCK_ORDER.index("skin_sdf")])
    skin_sz = BLOCK_SIZES["skin_sdf"]
    skin_sl = slice(skin_o, skin_o + skin_sz)
    ribs_o = sum(BLOCK_SIZES[b] for b in BLOCK_ORDER[:BLOCK_ORDER.index("ribs")])
    ribs_sl = slice(ribs_o, ribs_o + BLOCK_SIZES["ribs"])

    Ks = (0, 3, 8, 15)
    prog_scores = {f"K={K}": [] for K in Ks}
    prog_scores["Full_Program"] = []
    vox_scores = {f"K={K}": [] for K in Ks}
    skin2int_scores = {"Mean_Uninformed": [], "Pure_0mGy_Optical_Skin": [], "Framed_Optical_Skin": []}
    per_case_summary = {}

    for i, p in enumerate(PATIENTS):
        t_c = time.time()
        pid = p["pid"]
        tr = [j for j in range(N) if j != i]
        mu, sc, wt, S, Vt, sub_models = fit_canonical_pca_fold(W_all[tr])

        # Load ground-truth CT & masks once for held-out patient i
        ct_gt = sitk.GetArrayFromImage(sitk.ReadImage(p["exp_ct"])).astype(np.float32)
        mc = preload_masks(p["exp_seg"], names=LOBE_NAMES)
        lobes_gt = [clean_cc(mc[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES]
        lungs_gt = np.logical_or.reduce(lobes_gt)
        fov, body_gt = compute_fov_and_body(ct_gt, lungs_gt, SP_DEFAULT)
        f6_true = F6_all[i]

        # 1. Program-Space 3-Subspace Factorized SMPL-Thorax PCA at K = 0, 3, 8, 15 + Full Program
        case_rec = {}
        for K in Ks:
            w_hat, _ = project_canonical_pca(W_all[i], mu, sc, wt, sub_models, K)
            ct_syn, m_out = render_canonical_ct(f6_true, w_hat, ct_gt.shape, SP_DEFAULT, fov_interior=fov)
            sc_k = _score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_syn, m_out)
            # Rib centerline physical RMSE in mm
            r_gt = W_all[i, ribs_sl].reshape(24, 20, 5)
            r_pr = w_hat[ribs_sl].reshape(24, 20, 5)
            valid_r = ~np.isnan(r_gt[:, :, 0])
            if valid_r.any():
                d_mm = (r_pr[:, :, :3] - r_gt[:, :, :3]) * f6_true[None, None, 3:6]
                rib_rmse = float(np.sqrt(np.mean(np.sum(d_mm[valid_r] ** 2, axis=-1))))
            else:
                rib_rmse = np.nan
            sc_k["rib_3d_rmse_mm"] = round(rib_rmse, 2)
            prog_scores[f"K={K}"].append(sc_k)
            case_rec[f"Prog_K={K}"] = sc_k

        # Full patient canonical program
        ct_full, m_full = render_canonical_ct(f6_true, W_all[i].astype(np.float32), ct_gt.shape, SP_DEFAULT, fov_interior=fov)
        sc_full = _score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_full, m_full)
        sc_full["rib_3d_rmse_mm"] = 0.0
        prog_scores["Full_Program"].append(sc_full)
        case_rec["Full_Program"] = sc_full

        # 2. Voxel-Space Canonical HU PCA baseline at K = 0, 3, 8, 15 (with fair 2D slice hole-filled body mask!)
        v_mu = Vox_all[tr].mean(0)
        V_cent = Vox_all[tr] - v_mu[None, :]
        _, _, V_vt = np.linalg.svd(V_cent, full_matrices=False)
        vi = Vox_all[i] - v_mu
        for K in Ks:
            v_rec = (v_mu + (V_vt[:K].T @ (V_vt[:K] @ vi) if K > 0 else 0.0)).reshape(VOX_PCA_SHAPE).astype(np.float32)
            ct_vpca = eval_canonical_grid_on_volume(v_rec, f6_true, DOM_TORSO, ct_gt.shape, SP_DEFAULT, mode="nearest")
            ct_vpca = np.where(fov, ct_vpca, -1000.0)
            b_vpca_raw = (ct_vpca > -500.0) & fov
            b_vpca = np.stack([ndi.binary_fill_holes(s) for s in b_vpca_raw])
            b_vpca_in = ndi.binary_erosion(b_vpca, structure=np.ones((1, 3, 3), bool), iterations=2)
            m_vpca = {
                "body": b_vpca,
                "lungs": (ct_vpca < -450.0) & b_vpca_in,
                "lobe_id": np.zeros(ct_gt.shape, dtype=np.uint8),
            }
            sc_v = _score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_vpca, m_vpca)
            vox_scores[f"K={K}"].append(sc_v)

        # 3. Benchmark 3: Zero-Dose External 3D Skin Surface -> Internal 3D Anatomy & CT
        # Fit Skin-only PCA basis (K_s = 8) on training fold skin_sdf, ridge-regress full canonical vector W from skin PCs!
        Sk_tr = W_all[tr, skin_sl]
        mu_s, sc_s, Sk_imp = _fold_impute_and_scale(Sk_tr)
        _, _, Vt_s = np.linalg.svd((Sk_imp - mu_s[None, :]) / sc_s, full_matrices=False)
        Ks_dim = 8
        Vs = Vt_s[:Ks_dim]  # (Ks_dim, skin_sz)
        Z_tr = ((Sk_imp - mu_s[None, :]) / sc_s) @ Vs.T  # (N_tr, Ks_dim)

        # Imputed centered full canonical targets on training fold
        W_tr_imp = np.where(~np.isnan(W_all[tr]), W_all[tr], mu[None, :])
        Y_tr = (W_tr_imp - mu[None, :]) / sc[None, :]
        # Ridge regression Z_skin -> Y_all (lambda = 4.0 prevents overfitting with N=19!)
        reg_B = np.linalg.solve(Z_tr.T @ Z_tr + 4.0 * np.eye(Ks_dim), Z_tr.T @ Y_tr)  # (Ks_dim, D)

        # Observe held-out patient's exterior skin SDF only!
        sk_i = W_all[i, skin_sl]
        obs_si = ~np.isnan(sk_i)
        Vs_obs = Vs[:, obs_si]
        z_i = np.linalg.solve(Vs_obs @ Vs_obs.T + 1e-3 * np.eye(Ks_dim), Vs_obs @ ((sk_i[obs_si] - mu_s[obs_si]) / sc_s))
        w_pred_from_skin = (mu + (z_i @ reg_B) * sc).astype(np.float32)
        # Keep observed exterior skin exact where observed!
        w_pred_framed = w_pred_from_skin.copy()
        w_pred_framed[skin_sl] = np.where(obs_si, sk_i.astype(np.float32), w_pred_from_skin[skin_sl])

        # (a) Uninformed population mean (even frame6 uses training mean frame shifted only by volume center!)
        f6_uninf = F6_all[tr].mean(0).copy()
        f6_uninf[:3] = Ext_all[i, :3]  # only coarse center of scan box
        ct_uninf, m_uninf = render_canonical_ct(f6_uninf, mu.astype(np.float32), ct_gt.shape, SP_DEFAULT, fov_interior=fov)
        skin2int_scores["Mean_Uninformed"].append(_score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_uninf, m_uninf))

        # (b) Pure 0 mGy Optical Surface (predicts internal frame6 from ext_box6 + predicts internal anatomy from skin!)
        X_ext_tr = np.c_[np.ones(len(tr)), Ext_all[tr]]
        B_f6 = np.linalg.solve(X_ext_tr.T @ X_ext_tr + 1e-2 * np.eye(7), X_ext_tr.T @ F6_all[tr])
        f6_pred_ext = np.r_[1.0, Ext_all[i]] @ B_f6
        # Re-sample observed body skin SDF in predicted frame f6_pred_ext (strictly 0 mGy, zero internal landmarks!)
        ext_air_i = (~body_gt) & fov
        d_in_b = ndi.distance_transform_edt(~ext_air_i, sampling=SP_DEFAULT)
        d_out_b = ndi.distance_transform_edt(~body_gt, sampling=SP_DEFAULT)
        sd_body_i = np.where(body_gt, -(d_in_b - 0.75), d_out_b - 0.75).astype(np.float32)
        L_bar_pe = float((f6_pred_ext[3] * f6_pred_ext[4] * f6_pred_ext[5]) ** (1.0 / 3.0))
        sk_pe = (sample_canonical_grid(sd_body_i, f6_pred_ext, DOM_TORSO, SHAPES["skin_sdf"], SP_DEFAULT, fov_interior=fov) / L_bar_pe).ravel()
        obs_pe = ~np.isnan(sk_pe)
        Vs_pe = Vs[:, obs_pe]
        z_pe = np.linalg.solve(Vs_pe @ Vs_pe.T + 1e-3 * np.eye(Ks_dim), Vs_pe @ ((sk_pe[obs_pe] - mu_s[obs_pe]) / sc_s))
        w_pe = (mu + (z_pe @ reg_B) * sc).astype(np.float32)
        w_pe[skin_sl] = np.where(obs_pe, sk_pe.astype(np.float32), w_pe[skin_sl])
        ct_pure0, m_pure0 = render_canonical_ct(f6_pred_ext, w_pe, ct_gt.shape, SP_DEFAULT, fov_interior=fov)
        sc_p0 = _score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_pure0, m_pure0)
        skin2int_scores["Pure_0mGy_Optical_Skin"].append(sc_p0)

        # (c) Framed Optical Skin (suprasternal/xiphoid thoracic frame + 0 mGy optical skin -> internal organs/ribs/lungs)
        ct_fr0, m_fr0 = render_canonical_ct(f6_true, w_pred_framed, ct_gt.shape, SP_DEFAULT, fov_interior=fov)
        sc_fr0 = _score_ct_and_masks(ct_gt, fov, body_gt, lobes_gt, ct_fr0, m_fr0)
        r_pr_s = w_pred_framed[ribs_sl].reshape(24, 20, 5)
        if valid_r.any():
            d_mm_s = (r_pr_s[:, :, :3] - r_gt[:, :, :3]) * f6_true[None, None, 3:6]
            sc_fr0["rib_3d_rmse_mm"] = round(float(np.sqrt(np.mean(np.sum(d_mm_s[valid_r] ** 2, axis=-1)))), 2)
        skin2int_scores["Framed_Optical_Skin"].append(sc_fr0)
        case_rec["Framed_Optical_Skin"] = sc_fr0

        per_case_summary[pid] = case_rec
        print(f"LOPO [{i+1:2d}/20] {pid}: K=0 R2={case_rec['Prog_K=0']['r2']:.3f} (LungDice {case_rec['Prog_K=0']['lung_dice']:.3f}) -> K=15 R2={case_rec['Prog_K=15']['r2']:.3f} (LungDice {case_rec['Prog_K=15']['lung_dice']:.3f}) | Skin->CT R2={sc_fr0['r2']:.3f} ({time.time()-t_c:.1f}s)", flush=True)

    def _agg(lst):
        keys = lst[0].keys()
        return {
            "mean": {k: round(float(np.nanmean([x[k] for x in lst])), 4) for k in keys},
            "median": {k: round(float(np.nanmedian([x[k] for x in lst])), 4) for k in keys},
        }

    return (
        {k: _agg(v) for k, v in prog_scores.items()},
        {k: _agg(v) for k, v in vox_scores.items()},
        {k: _agg(v) for k, v in skin2int_scores.items()},
        per_case_summary,
    )


def run_benchmark4_breathing_pose(data):
    """Benchmark 4: Homogeneous SMPL Respiratory Pose B_P(theta) across all 20 Exhale->Inhale pairs
       (strict 20-fold LOPO + strict cross-cohort transfer 4DCT <-> COPDgene!).
    """
    pids = [p["pid"] for p in PATIENTS]
    N = len(pids)
    W_exp = np.stack([data[pid]["vec_exp"].astype(np.float64) for pid in pids])
    W_insp = np.stack([data[pid]["vec_insp_in_exp"].astype(np.float64) for pid in pids])
    F6_exp = np.stack([data[pid]["frame6_exp"].astype(np.float64) for pid in pids])
    P_meta = np.stack([data[pid]["pose_meta"].astype(np.float64) for pid in pids])  # [V_exp, V_insp, dy_chest_mm]

    dW = W_insp - W_exp  # Physical canonical breathing deformation (0 at zero breath!)
    # Dimensionless breathing pose coordinates theta:
    # theta_1 = ln(V_insp / V_exp)  (exact logarithmic Jacobian integral: additive & valid from 0.2L tidal to 2.5L deep!)
    # theta_2 = dy_ant_chest_mm / Ly (dimensionless anterior chest-wall pump-handle excursion!)
    theta1 = np.log(np.maximum(P_meta[:, 1], 0.2) / np.maximum(P_meta[:, 0], 0.2))
    theta2 = P_meta[:, 2] / F6_exp[:, 4]

    ribs_o = sum(BLOCK_SIZES[b] for b in BLOCK_ORDER[:BLOCK_ORDER.index("ribs")])
    ribs_sl = slice(ribs_o, ribs_o + BLOCK_SIZES["ribs"])

    def _fit_homogeneous_pose(tr_idx, use_2dof=False):
        dw_tr = np.where(~np.isnan(dW[tr_idx]), dW[tr_idx], 0.0)
        if not use_2dof:
            X = theta1[tr_idx][:, None]
            P_basis = (X.T @ dw_tr) / max(float(np.sum(X ** 2)), 1e-6)  # (1, D), zero intercept!
            return P_basis
        else:
            X = np.c_[theta1[tr_idx], theta2[tr_idx]]
            P_basis = np.linalg.solve(X.T @ X + 0.08 * np.eye(2), X.T @ dw_tr)  # (2, D), zero intercept!
            return P_basis

    regimes = {
        "Static_Exhale": [],
        "LOPO20_1DOF_LogVol": [],
        "LOPO20_2DOF_Vol_Chest": [],
        "CrossRegime_TrainOtherCohort_1DOF": [],
    }

    for i, p in enumerate(PATIENTS):
        tr_lopo = [j for j in range(N) if j != i]
        tr_cross = [j for j in range(N) if PATIENTS[j]["cohort"] != p["cohort"]]

        P1_lopo = _fit_homogeneous_pose(tr_lopo, use_2dof=False)
        P2_lopo = _fit_homogeneous_pose(tr_lopo, use_2dof=True)
        P1_cross = _fit_homogeneous_pose(tr_cross, use_2dof=False)

        ct_insp_gt = sitk.GetArrayFromImage(sitk.ReadImage(p["insp_ct"])).astype(np.float32)
        mc_i = preload_masks(p["insp_seg"], names=LOBE_NAMES)
        lobes_i = [clean_cc(mc_i[lb], min_vox=80, rel_min=0.04) for lb in LOBE_NAMES]
        lungs_i = np.logical_or.reduce(lobes_i)
        fov_i, body_i = compute_fov_and_body(ct_insp_gt, lungs_i, SP_DEFAULT)
        f6_e = F6_exp[i]

        preds = {
            "Static_Exhale": W_exp[i],
            "LOPO20_1DOF_LogVol": W_exp[i] + theta1[i] * P1_lopo[0],
            "LOPO20_2DOF_Vol_Chest": W_exp[i] + theta1[i] * P2_lopo[0] + theta2[i] * P2_lopo[1],
            "CrossRegime_TrainOtherCohort_1DOF": W_exp[i] + theta1[i] * P1_cross[0],
        }
        r_gt_i = W_insp[i, ribs_sl].reshape(24, 20, 5)
        valid_ri = ~np.isnan(r_gt_i[:, :, 0]) & ~np.isnan(W_exp[i, ribs_sl].reshape(24, 20, 5)[:, :, 0])

        for mname, w_pr in preds.items():
            ct_pr, m_pr = render_canonical_ct(f6_e, w_pr.astype(np.float32), ct_insp_gt.shape, SP_DEFAULT, fov_interior=fov_i)
            sc = _score_ct_and_masks(ct_insp_gt, fov_i, body_i, lobes_i, ct_pr, m_pr)
            r_pr_i = w_pr[ribs_sl].reshape(24, 20, 5)
            if valid_ri.any():
                d_mm = (r_pr_i[:, :, :3] - r_gt_i[:, :, :3]) * f6_e[None, None, 3:6]
                sc["rib_3d_rmse_mm"] = round(float(np.sqrt(np.mean(np.sum(d_mm[valid_ri] ** 2, axis=-1)))), 2)
            else:
                sc["rib_3d_rmse_mm"] = np.nan
            sc["cohort"] = p["cohort"]
            regimes[mname].append(sc)

    out_pose = {}
    for mname, lst in regimes.items():
        num_keys = ["r2", "rmse_hu", "body_dice", "lung_dice", "lobe5_dice", "rib_3d_rmse_mm"]
        out_pose[mname] = {
            "all20_mean": {k: round(float(np.nanmean([x[k] for x in lst])), 4) for k in num_keys},
            "all20_median": {k: round(float(np.nanmedian([x[k] for x in lst])), 4) for k in num_keys},
            "copd10_median": {k: round(float(np.nanmedian([x[k] for x in lst if x["cohort"] == "copd"])), 4) for k in num_keys},
            "4dct10_median": {k: round(float(np.nanmedian([x[k] for x in lst if x["cohort"] == "4dct"])), 4) for k in num_keys},
        }
    return out_pose


def main():
    t0 = time.time()
    data = ensure_all_cached(max_workers=3)
    print("\n--- Running Benchmark 1: 7-Block Apple-to-Apple Diagnostic (N=9 vs N=20 & Similarity Frame) ---", flush=True)
    b1 = run_benchmark1_legacy7(data)
    print("M0 (N=9 trans joint) K=7 ratios:", b1["M0_N9_trans_joint"]["ratio_to_unscaled_K0"]["K=7"], flush=True)
    print("M2 (N=20 frame6 sim joint) K=7 ratios:", b1["M2_N20_frame6_sim_joint"]["ratio_to_unscaled_K0"]["K=7"], flush=True)
    print("M2 (N=20 frame6 sim joint) K=15 ratios:", b1["M2_N20_frame6_sim_joint"]["ratio_to_unscaled_K0"]["K=15"], flush=True)

    print("\n--- Running Benchmarks 2 & 3: 20-Fold LOPO 3D Synthetic CT Rendering, Voxel PCA Baseline, & 0 mGy Skin->CT ---", flush=True)
    b2_prog, b2_vox, b3_skin, per_case = run_benchmark2_and_3_lopo_ct(data)

    print("\n--- Running Benchmark 4: 20-Patient / 40-Scan SMPL Respiratory Pose B_P(theta) & Cross-Regime Transfer ---", flush=True)
    b4_pose = run_benchmark4_breathing_pose(data)

    summary = dict(
        patients=[p["pid"] for p in PATIENTS],
        n_patients=len(PATIENTS),
        n_scans=2 * len(PATIENTS),
        canonical_template_numbers=TOTAL_CANONICAL_NUMBERS,
        block_sizes=BLOCK_SIZES,
        benchmark1_legacy7_diagnostic=b1,
        benchmark2_program_pca_3d_ct_lopo=b2_prog,
        benchmark2_voxel_hu_pca_baseline_lopo=b2_vox,
        benchmark3_zero_dose_skin_to_internal_ct_lopo=b3_skin,
        benchmark4_breathing_pose_40scans_lopo=b4_pose,
        per_case_lopo=per_case,
        total_runtime_s=round(time.time() - t0, 1),
    )
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
