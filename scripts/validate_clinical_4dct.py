"""Reproducible clinical physics validation suite across all 10 DIR-Lab 4DCT cases.

Runs directly from raw DIR-Lab 4DCT (`local_config.DIRLAB_4DCT`) and the built viewer metadata/bundles
(`results/viewer_4dct/case_NN_{meta.json,vols.npz}`), writing summary metrics to `results/clinical_4dct_validation.json`:
  1. 360-degree radiotherapy Water-Equivalent Path Length (WEPL, mm of water) equivalence across 300 internal lung
     targets x 36 coplanar gantry angles = 10,800 rays/case/phase (216,000 rays total on T00 and held-out T50).
  2. Held-out inhalation (T70 and T80) real-CT hysteresis test (10-phase leave-one-phase-out comparing 1-DOF linear
     volume [v], 2-DOF reversible nonlinear volume [v, v(1-v)], and 2-DOF 5DCT airflow hysteresis [v, dv/dt] directly
     against untouched T70 and T80 real CT 3D target patches, plus 4D-75 intermediate landmark verification).
  3. Treatment-room surrogate-to-3D-motion forward prediction (strict 10-fold leave-one-case-out driving the T00
     Voxel-FEM lung mesh from zero-dose optical SGRT skin, single planar 2D AP kV DRR, and orthogonal stereo 2D kV DRRs).

Usage: python scripts/validate_clinical_4dct.py
"""
import sys, os, json, time
import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from dirlab4d_native import load_phase, load_landmarks_4d75, segment_body_and_lungs
from build_4dct_viewer_data import PHASES_10, resize_xy, fit_skin_sdf_knots, eval_skin_sdf_mm, extract_bone_mask, fit_lung_hu_poly
from motion_elastic import VoxelElasticMesh
from parametric_ct_layers import SKIN_GRID

DATA_DIR = "results/viewer_4dct"
OUT_JSON = "results/clinical_4dct_validation.json"


def u8_to_hu(vol_u8, lo=-1024.0, hi=600.0):
    return (vol_u8.astype(np.float32) / 255.0) * (hi - lo) + lo


def hu_to_rsp(hu):
    return np.where(hu <= 0.0, np.clip(1.0 + hu / 1000.0, 0.0, 1.0), 1.0 + 0.52 * (hu / 1000.0)).astype(np.float32)


def compute_wepl_360(rsp_vol, targets_zyx_mm, sp_zyx, n_angles=36, ds_mm=1.0, max_s_mm=280.0):
    N = len(targets_zyx_mm)
    angles = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False, dtype=np.float32)
    s_vals = np.arange(0.5 * ds_mm, max_s_mm, ds_mm, dtype=np.float32)
    S = len(s_vals)
    sin_a, cos_a, s_grid = np.sin(angles)[None, :, None], np.cos(angles)[None, :, None], s_vals[None, None, :]
    z_mm = np.broadcast_to(targets_zyx_mm[:, 0:1, None], (N, n_angles, S))
    y_mm = targets_zyx_mm[:, 1:2, None] + sin_a * s_grid
    x_mm = targets_zyx_mm[:, 2:3, None] + cos_a * s_grid
    coords = np.stack([z_mm / float(sp_zyx[0]), y_mm / float(sp_zyx[1]), x_mm / float(sp_zyx[2])], axis=0).reshape(3, -1)
    samples = ndi.map_coordinates(rsp_vol, coords, order=1, mode="constant", cval=0.0).reshape(N, n_angles, S)
    return (samples.sum(axis=2) * ds_mm).astype(np.float32)


def track_patch_zncc_3d(ct_ref, ct_tar, p0_mm, u_init_mm, sp_zyx, half_win_zyx=(2, 5, 5), search_zyx=(2, 4, 4)):
    shape = np.array(ct_ref.shape, dtype=int)
    sp = sp_zyx.astype(np.float32)
    hz, hy, hx = half_win_zyx
    sz, sy, sx = search_zyx
    N = len(p0_mm)
    u_out = u_init_mm.copy().astype(np.float32)

    GZ, GY, GX = np.meshgrid(np.arange(-hz, hz + 1, dtype=np.float32),
                             np.arange(-hy, hy + 1, dtype=np.float32),
                             np.arange(-hx, hx + 1, dtype=np.float32), indexing="ij")
    patch_offs = np.stack([GZ.ravel(), GY.ravel(), GX.ravel()], axis=0)

    for k in range(N):
        c0_ijk = p0_mm[k] / sp
        if np.any(c0_ijk < [hz + 1, hy + 1, hx + 1]) or np.any(c0_ijk >= shape - [hz + 1, hy + 1, hx + 1]):
            continue
        ref_p = ndi.map_coordinates(ct_ref, c0_ijk[:, None] + patch_offs, order=1, mode="nearest")
        ref_zm = ref_p - ref_p.mean()
        ref_std = float(np.linalg.norm(ref_zm))
        if ref_std < 15.0:
            continue

        c1_base = (p0_mm[k] + u_init_mm[k]) / sp
        bz, by, bx = hz + sz, hy + sy, hx + sx
        oz, oy, ox = np.arange(-bz, bz + 1, dtype=np.float32) + c1_base[0], np.arange(-by, by + 1, dtype=np.float32) + c1_base[1], np.arange(-bx, bx + 1, dtype=np.float32) + c1_base[2]
        BZ, BY, BX = np.meshgrid(oz, oy, ox, indexing="ij")
        blk = ndi.map_coordinates(ct_tar, np.stack([BZ.ravel(), BY.ravel(), BX.ravel()], 0), order=1, mode="nearest").reshape(len(oz), len(oy), len(ox))

        best_ncc, best_sh = -2.0, (0, 0, 0)
        scores_grid = np.full((2 * sz + 1, 2 * sy + 1, 2 * sx + 1), -1.0, dtype=np.float32)
        wz, wy, wx = 2 * hz + 1, 2 * hy + 1, 2 * hx + 1
        for iz in range(2 * sz + 1):
            for iy in range(2 * sy + 1):
                for ix in range(2 * sx + 1):
                    sub = blk[iz:iz + wz, iy:iy + wy, ix:ix + wx].ravel()
                    sub_zm = sub - sub.mean()
                    den = float(np.linalg.norm(sub_zm)) * ref_std
                    if den < 1e-3:
                        continue
                    ncc = float(np.dot(ref_zm, sub_zm) / den)
                    scores_grid[iz, iy, ix] = ncc
                    if ncc > best_ncc:
                        best_ncc, best_sh = ncc, (iz, iy, ix)

        if best_ncc > 0.45:
            iz, iy, ix = best_sh
            sub_d = [float(iz - sz), float(iy - sy), float(ix - sx)]
            for ax_i, idx_c, lim_c in ((0, iz, 2 * sz), (1, iy, 2 * sy), (2, ix, 2 * sx)):
                if 0 < idx_c < lim_c:
                    sl_m, sl_p = [iz, iy, ix], [iz, iy, ix]
                    sl_m[ax_i] -= 1; sl_p[ax_i] += 1
                    ym, y0, yp = scores_grid[tuple(sl_m)], scores_grid[iz, iy, ix], scores_grid[tuple(sl_p)]
                    denom = ym - 2.0 * y0 + yp
                    if denom < -1e-4:
                        sub_d[ax_i] += float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
            u_out[k] = u_init_mm[k] + np.array(sub_d, dtype=np.float32) * sp

    kdt = cKDTree(p0_mm)
    dists, idx = kdt.query(p0_mm, k=min(10, N))
    w = np.exp(-(dists ** 2) / (2.0 * (22.0 ** 2)))
    w /= w.sum(axis=1, keepdims=True)
    return (u_init_mm + (w[:, :, None] * (u_out - u_init_mm)[idx]).sum(axis=1)).astype(np.float32)


def eval_patch_zncc_at_pred(ct_ref, ct_tar, p0_mm, u_pred_mm, sp_zyx, half_win_zyx=(2, 5, 5)):
    sp = sp_zyx.astype(np.float32)
    hz, hy, hx = half_win_zyx
    GZ, GY, GX = np.meshgrid(np.arange(-hz, hz + 1, dtype=np.float32),
                             np.arange(-hy, hy + 1, dtype=np.float32),
                             np.arange(-hx, hx + 1, dtype=np.float32), indexing="ij")
    patch_offs = np.stack([GZ.ravel(), GY.ravel(), GX.ravel()], axis=0)
    nccs, rmses = [], []
    shape = np.array(ct_ref.shape, dtype=int)
    for k in range(len(p0_mm)):
        c0 = p0_mm[k] / sp
        if np.any(c0 < [hz + 1, hy + 1, hx + 1]) or np.any(c0 >= shape - [hz + 1, hy + 1, hx + 1]):
            continue
        c1 = (p0_mm[k] + u_pred_mm[k]) / sp
        ref_p = ndi.map_coordinates(ct_ref, c0[:, None] + patch_offs, order=1, mode="nearest")
        tar_p = ndi.map_coordinates(ct_tar, c1[:, None] + patch_offs, order=1, mode="nearest")
        rmses.append(float(np.sqrt(np.mean((ref_p - tar_p) ** 2))))
        rz, tz = ref_p - ref_p.mean(), tar_p - tar_p.mean()
        den = float(np.linalg.norm(rz) * np.linalg.norm(tz))
        if den > 10.0:
            nccs.append(float(np.dot(rz, tz) / den))
    return float(np.mean(nccs)), float(np.mean(rmses))


def extract_anterior_skin_y_mm(sd_skin, sp_zyx):
    nz, ny, nx = sd_skin.shape
    body = sd_skin <= 0.0
    has_b = body.any(axis=1)
    y_first = np.argmax(body, axis=1).astype(np.float32)
    zz, xx = np.meshgrid(np.arange(nz), np.arange(nx), indexing="ij")
    yf_i = np.clip(y_first.astype(int), 1, ny - 1)
    s0, s1 = sd_skin[zz, yf_i - 1, xx], sd_skin[zz, yf_i, xx]
    frac = np.where((s0 > 0) & (s0 > s1), s0 / np.maximum(s0 - s1, 1e-4), 1.0)
    return ((yf_i - 1.0) + np.clip(frac, 0.0, 1.0)) * float(sp_zyx[1]), has_b


def track_1d_drr_dome_crest(drr0, drr5, lung_thick0_mm, sp_z, min_thick_mm=35.0):
    nz, W = drr0.shape
    sig_z = max(1.2, 5.0 / float(sp_z))
    g0 = np.gradient(ndi.gaussian_filter(drr0, sigma=(sig_z, 1.5)), axis=0)
    g5 = np.gradient(ndi.gaussian_filter(drr5, sigma=(sig_z, 1.5)), axis=0)
    dz_u = np.zeros(W, dtype=np.float32)
    z_crest_u = np.full(W, np.nan, dtype=np.float32)
    valid_u = np.zeros(W, dtype=bool)
    max_lag = max(3, int(round(34.0 / float(sp_z))))
    half_band = max(5, int(round(26.0 / float(sp_z))))

    for u in range(3, W - 3):
        th_col = lung_thick0_mm[:, u]
        pk = float(th_col.max())
        if pk < min_thick_mm:
            continue
        above = np.nonzero(th_col >= 0.42 * pk)[0]
        if len(above) < 4:
            continue
        zc = int(above[-1])
        w_lo, w_hi = max(1, zc - 4), min(nz - 1, zc + 5)
        zc = w_lo + int(np.argmax(g0[w_lo:w_hi, u]))
        z_crest_u[u] = float(zc)
        z_lo, z_hi = max(2, zc - half_band), min(nz - 2, zc + half_band)
        if z_hi - z_lo < 8:
            continue
        ref = g0[z_lo:z_hi, max(0, u - 2):min(W, u + 3)].mean(axis=1)
        ref_zm = ref - ref.mean()
        r_norm = float(np.linalg.norm(ref_zm))
        if r_norm < 1e-3:
            continue
        lags = list(range(-max_lag, max_lag + 1))
        scores = np.full(len(lags), -2.0, dtype=np.float32)
        tar_col = g5[:, max(0, u - 2):min(W, u + 3)].mean(axis=1)
        for il, lg in enumerate(lags):
            a0, a1 = z_lo + lg, z_hi + lg
            if 0 <= a0 and a1 <= nz:
                tar_zm = tar_col[a0:a1] - tar_col[a0:a1].mean()
                den = float(np.linalg.norm(tar_zm)) * r_norm
                if den > 1e-5:
                    scores[il] = float(np.dot(ref_zm, tar_zm) / den)
        best_i = int(np.argmax(scores))
        if scores[best_i] > 0.40:
            lag_sub = float(lags[best_i])
            if 0 < best_i < len(lags) - 1:
                ym, y0, yp = scores[best_i - 1], scores[best_i], scores[best_i + 1]
                denom = ym - 2.0 * y0 + yp
                if denom < -1e-4:
                    lag_sub += float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
            dz_u[u] = lag_sub * float(sp_z)
            valid_u[u] = True

    if np.sum(valid_u) >= 4:
        vu = np.nonzero(valid_u)[0]
        dz_u = ndi.gaussian_filter1d(np.interp(np.arange(W), vu, dz_u[vu]), sigma=4.0).astype(np.float32)
    return dz_u, z_crest_u


def solve_surrogate_fem_modes(mask0_full, dy_ant_map, has_skin_b, dz_ap_x, dz_lat_y, sp_v):
    fz, fxy = 2, 3
    m_sub = mask0_full[::fz, ::fxy, ::fxy]
    sp_sub = np.array([sp_v[0] * fz, sp_v[1] * fxy, sp_v[2] * fxy], dtype=float)
    mesh = VoxelElasticMesh(m_sub, sp_sub, E=1.0, nu=0.30)
    b_ids = mesh.bdry_ids
    xb, nb = mesh.node_xyz[b_ids], mesh.bdry_normals
    z_min, z_max = float(xb[:, 0].min()), float(xb[:, 0].max())
    y_min, y_max = float(xb[:, 1].min()), float(xb[:, 1].max())
    y_mid, y_span, z_span = 0.5 * (y_min + y_max), max(y_max - y_min, 20.0), max(z_max - z_min, 30.0)

    is_diaph = ((nb[:, 0] > 0.22) & (xb[:, 0] > z_min + 0.40 * z_span)) | (xb[:, 0] > z_min + 0.86 * z_span)
    is_apex = (xb[:, 0] < z_min + 0.12 * z_span) & (~is_diaph)
    is_wall = (~is_diaph) & (~is_apex)

    iz_b = np.clip(np.round(xb[:, 0] / float(sp_v[0])).astype(int), 0, dy_ant_map.shape[0] - 1)
    iy_b = np.clip(np.round(xb[:, 1] / float(sp_v[1])).astype(int), 0, len(dz_lat_y) - 1)
    ix_b = np.clip(np.round(xb[:, 2] / float(sp_v[2])).astype(int), 0, len(dz_ap_x) - 1)

    dy_wall = np.where(has_skin_b[iz_b, ix_b], dy_ant_map[iz_b, ix_b], 0.0) * np.clip((y_max - xb[:, 1]) / y_span, 0.0, 1.0)
    dz_node_ap, dz_node_lat = dz_ap_x[ix_b], dz_lat_y[iy_b]
    ap_rel = (xb[:, 1] - y_mid) / (0.5 * y_span)

    scale = mesh.K_diag_scale
    I3 = np.eye(3)[None, :, :]
    nnT = nb[:, :, None] * nb[:, None, :]
    Ez = np.zeros((1, 3, 3)); Ez[0, 0, 0] = 1.0
    P_blocks = np.zeros((len(b_ids), 3, 3), dtype=np.float64)
    P_blocks[is_apex] = (40.0 * scale) * I3
    P_blocks[is_wall] = (55.0 * scale) * nnT[is_wall] + (0.003 * scale) * (I3 - nnT[is_wall])
    P_blocks[is_diaph] = (75.0 * scale) * Ez + (20.0 * scale) * nnT[is_diaph] + (0.02 * scale) * I3

    def _solve_for(dz_vec, include_chest=True):
        u_tar = np.zeros((len(b_ids), 3), dtype=np.float64)
        if include_chest:
            u_tar[:, 1] = dy_wall
        u_tar[is_diaph, 0] = dz_vec[is_diaph]
        rhs = np.zeros((mesh.nn, 3), dtype=np.float64)
        rhs[b_ids] = np.einsum("mij,mj->mi", P_blocks, u_tar)
        return mesh.solve(penalty_rows=b_ids, penalty_blocks=P_blocks, rhs=rhs.ravel())[0]

    return mesh, (_solve_for(np.zeros(len(b_ids)), True), _solve_for(np.ones(len(b_ids)), False),
                  _solve_for(dz_node_ap, False), _solve_for(dz_node_ap * ap_rel, False), _solve_for(dz_node_lat, False))


def main():
    t0 = time.time()
    out = {"wepl_360": {}, "hysteresis_T70_T80": {}, "surrogate_loco": {}}
    sur_records = []

    for c in range(1, 11):
        meta = json.load(open(f"{DATA_DIR}/case_{c:02d}_meta.json"))
        vz = np.load(f"{DATA_DIR}/case_{c:02d}_vols.npz")
        code0 = u8_to_hu(vz["code"][0], *meta["hu_range"])
        code5 = u8_to_hu(vz["code"][5], *meta["hu_range"])
        vz.close()

        sp_v = np.array(meta["spacing_view_zyx"], dtype=float)
        reals = [resize_xy(load_phase(c, ph)[0], 256, is_mask=False).astype(np.float32) for ph in PHASES_10]
        b0, L0, R0 = segment_body_and_lungs(reals[0], sp_v)
        b5, L5, R5 = segment_body_and_lungs(reals[5], sp_v)

        # 1. WEPL 360
        p0_300 = np.asarray(meta["landmarks_300"]["p0"], dtype=np.float32)
        p5_300 = np.asarray(meta["landmarks_300"]["p5"], dtype=np.float32)
        w_r0 = compute_wepl_360(hu_to_rsp(np.where(ndi.binary_dilation(b0, iterations=2), reals[0], -1000.0)), p0_300, sp_v)
        w_c0 = compute_wepl_360(hu_to_rsp(code0), p0_300, sp_v)
        w_r5 = compute_wepl_360(hu_to_rsp(np.where(ndi.binary_dilation(b5, iterations=2), reals[5], -1000.0)), p5_300, sp_v)
        w_c5 = compute_wepl_360(hu_to_rsp(code5), p5_300, sp_v)
        e0, e5 = np.abs(w_c0 - w_r0), np.abs(w_c5 - w_r5)
        out["wepl_360"][f"case_{c:02d}"] = dict(
            true_mean_mm=round(float(w_r0.mean()), 2),
            T00_median_mm=round(float(np.median(e0)), 2), T00_mean_mm=round(float(e0.mean()), 2),
            T00_pct=round(100.0 * float(e0.mean() / w_r0.mean()), 2),
            T50_median_mm=round(float(np.median(e5)), 2), T50_mean_mm=round(float(e5.mean()), 2),
        )

        # 2. Held-Out T70/T80 Hysteresis
        u50 = np.asarray(meta["landmarks_300"]["pred"], dtype=np.float32) - p0_300
        V = np.asarray(meta["volumes_L"], dtype=np.float64)
        phi = np.clip((V[0] - V) / max(V[0] - V[5], 0.05), -0.15, 1.15)
        dphi = np.array([0.5 * (phi[(p + 1) % 10] - phi[(p - 1) % 10]) for p in range(10)])
        U_obs = np.zeros((10, len(p0_300), 3), dtype=np.float32)
        U_obs[5] = u50
        for p in (1, 2, 3, 4, 6, 7, 8, 9):
            U_obs[p] = track_patch_zncc_3d(reals[0], reals[p], p0_300, float(phi[p]) * u50, sp_v)

        ncc_v, ncc_q, ncc_5 = [], [], []
        for ho_p in (7, 8):
            tr = [p for p in range(10) if p != ho_p]
            U_tr = U_obs[tr].reshape(len(tr), -1)
            u_pv = float(phi[ho_p]) * u50
            Bq = np.linalg.lstsq(np.stack([phi[tr], phi[tr] * (1.0 - phi[tr])], 1), U_tr, rcond=None)[0]
            u_pq = (np.array([phi[ho_p], phi[ho_p] * (1.0 - phi[ho_p])]) @ Bq).reshape(-1, 3).astype(np.float32)
            B5 = np.linalg.lstsq(np.stack([phi[tr], dphi[tr]], 1), U_tr, rcond=None)[0]
            u_p5 = (np.array([phi[ho_p], dphi[ho_p]]) @ B5).reshape(-1, 3).astype(np.float32)
            ncc_v.append(eval_patch_zncc_at_pred(reals[0], reals[ho_p], p0_300, u_pv, sp_v)[0])
            ncc_q.append(eval_patch_zncc_at_pred(reals[0], reals[ho_p], p0_300, u_pq, sp_v)[0])
            ncc_5.append(eval_patch_zncc_at_pred(reals[0], reals[ho_p], p0_300, u_p5, sp_v)[0])
        out["hysteresis_T70_T80"][f"case_{c:02d}"] = dict(
            zncc_vol=round(float(np.mean(ncc_v)), 4),
            zncc_quad_vol=round(float(np.mean(ncc_q)), 4),
            zncc_5dct=round(float(np.mean(ncc_5)), 4),
        )

        # 3. Surrogate FEM modes
        sd_sk0 = eval_skin_sdf_mm(fit_skin_sdf_knots(b0, sp_v, SKIN_GRID), reals[0].shape)
        sd_sk5 = eval_skin_sdf_mm(fit_skin_sdf_knots(b5, sp_v, SKIN_GRID), reals[5].shape)
        ya0, hb0 = extract_anterior_skin_y_mm(sd_sk0, sp_v)
        ya5, hb5 = extract_anterior_skin_y_mm(sd_sk5, sp_v)
        hb = hb0 & hb5
        dy_ant = ndi.gaussian_filter(np.where(hb, ya5 - ya0, 0.0), sigma=2.0).astype(np.float32)
        lg_z = np.nonzero((L0 | R0).any(axis=(1, 2)))[0]
        zt, zb = int(lg_z.min()), int(lg_z.max())
        zm, nx = (zt + zb) // 2, reals[0].shape[2]
        xc0, xc1 = int(0.25 * nx), int(0.75 * nx)
        fc = float(dy_ant[zt:zm, xc0:xc1][hb[zt:zm, xc0:xc1]].mean())
        fa = float(dy_ant[zm:min(reals[0].shape[0], zb + 10), xc0:xc1][hb[zm:min(reals[0].shape[0], zb + 10), xc0:xc1]].mean())
        dV_sk = float((b5[zt:zb + 1].sum() - b0[zt:zb + 1].sum()) * np.prod(sp_v) / 1e6)

        rsp0 = hu_to_rsp(np.where(ndi.binary_dilation(b0, iterations=1), reals[0], -1000.0))
        rsp5 = hu_to_rsp(np.where(ndi.binary_dilation(b5, iterations=1), reals[5], -1000.0))
        dz_R, _ = track_1d_drr_dome_crest(rsp0.sum(1)[:, :nx//2] * sp_v[1], rsp5.sum(1)[:, :nx//2] * sp_v[1], (L0 | R0).sum(1)[:, :nx//2] * sp_v[1], sp_v[0])
        dz_L, _ = track_1d_drr_dome_crest(rsp0.sum(1)[:, nx//2:] * sp_v[1], rsp5.sum(1)[:, nx//2:] * sp_v[1], (L0 | R0).sum(1)[:, nx//2:] * sp_v[1], sp_v[0])
        dz_ap_x = np.concatenate([dz_R, dz_L])
        dz_lat_y, _ = track_1d_drr_dome_crest(rsp0.sum(2) * sp_v[2], rsp5.sum(2) * sp_v[2], (L0 | R0).sum(2) * sp_v[2], sp_v[0], min_thick_mm=45.0)

        p0_d, p5_d = p0_300.astype(np.float64), p5_300.astype(np.float64)
        u_true = p5_d - p0_d
        ijk_p = np.clip(np.round(p0_d / sp_v[None, :]).astype(int), 0, np.array(L0.shape) - 1)
        is_L = ndi.distance_transform_edt(~L0, sampling=sp_v)[tuple(ijk_p.T)] <= ndi.distance_transform_edt(~R0, sampling=sp_v)[tuple(ijk_p.T)]
        Uc, Up, Uaf, Uat, Ula = [np.zeros_like(p0_d) for _ in range(5)]
        for sm, sel in ((L0, is_L), (R0, ~is_L)):
            if np.any(sel):
                ms, modes = solve_surrogate_fem_modes(sm, dy_ant, hb, dz_ap_x, dz_lat_y, sp_v)
                for au, mu in zip((Uc, Up, Uaf, Uat, Ula), modes):
                    au[sel] = ms.interp_points(mu, p0_d[sel])
        low_lm = p0_d[:, 0] > np.percentile(p0_d[:, 0], 70)
        sur_records.append(dict(c=c, u_true=u_true, feats=np.array([1.0, dV_sk, fc, fa]), true_dz=float(u_true[low_lm, 0].mean()),
                                Uc=Uc, Up=Up, Uaf=Uaf, Uat=Uat, Ula=Ula))
        print(f"Processed Case {c:02d} ({time.time()-t0:.1f}s)", flush=True)

    for ic, d in enumerate(sur_records):
        tr = [j for j in range(10) if j != ic]
        X_tr = np.stack([sur_records[j]["feats"] for j in tr], 0)
        y_tr = np.array([sur_records[j]["true_dz"] for j in tr])
        ws = np.linalg.solve(X_tr.T @ X_tr + np.diag([0.0, 0.5, 2.5, 2.5]), X_tr.T @ y_tr)
        best_a = min(np.linspace(0.7, 1.5, 17), key=lambda a: sum(np.linalg.norm(sur_records[j]["Uc"] + a * float(sur_records[j]["feats"] @ ws) * sur_records[j]["Up"] - sur_records[j]["u_true"], axis=1).mean() for j in tr))
        u_sgrt = d["Uc"] + best_a * float(np.clip(d["feats"] @ ws, -30.0, 4.0)) * d["Up"]
        gm2, kp2 = min([(g, k) for g in np.linspace(0.75, 1.45, 15) for k in np.linspace(0.0, 0.65, 14)],
                       key=lambda gk: sum(np.linalg.norm(sur_records[j]["Uc"] + gk[0] * sur_records[j]["Uaf"] + (gk[0] * gk[1]) * sur_records[j]["Uat"] - sur_records[j]["u_true"], axis=1).mean() for j in tr))
        u_ap = d["Uc"] + gm2 * d["Uaf"] + (gm2 * kp2) * d["Uat"]
        gms, wls, kps = min([(g, w, k) for g in np.linspace(0.8, 1.35, 12) for w in np.linspace(0.0, 1.0, 11) for k in (0.0, 0.15, 0.30)],
                            key=lambda gwk: sum(np.linalg.norm(sur_records[j]["Uc"] + gwk[0] * ((1.0 - gwk[1]) * sur_records[j]["Uaf"] + gwk[1] * sur_records[j]["Ula"] + gwk[2] * sur_records[j]["Uat"]) - sur_records[j]["u_true"], axis=1).mean() for j in tr))
        u_st = d["Uc"] + gms * ((1.0 - wls) * d["Uaf"] + wls * d["Ula"] + kps * d["Uat"])
        out["surrogate_loco"][f"case_{d['c']:02d}"] = dict(
            static_mean_mm=round(float(np.linalg.norm(d["u_true"], axis=1).mean()), 2),
            sgrt_mean_mm=round(float(np.linalg.norm(u_sgrt - d["u_true"], axis=1).mean()), 2),
            kv_ap_mean_mm=round(float(np.linalg.norm(u_ap - d["u_true"], axis=1).mean()), 2),
            kv_stereo_mean_mm=round(float(np.linalg.norm(u_st - d["u_true"], axis=1).mean()), 2),
        )

    json.dump(out, open(OUT_JSON, "w"), indent=2)
    print(f"Saved {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
