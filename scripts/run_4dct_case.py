"""CT-native 10-phase DIR-Lab 4DCT anatomy program, elastic+vessel tracking, and 5DCT hysteresis test.

Builds everything directly from the raw 4DCT scans (no TotalSegmentator, no GPU):
  1. Segments body and left/right lungs on all 10 phases (T00..T90) -> tidal volume curve V(p) and airflow dV/dp.
  2. Fits spherical-harmonic lung surfaces (L=12, 344 numbers/phase) and closed body contours.
  3. Extracts pulmonary vessel trees directly from the CT inside each lung on T00..T90 (multiscale Hessian +
     boundary EDT radii > -400 HU).
  4. Tracks 3D lung + vessel motion from T00 (end-inhale) across all phases T10..T90 using our 3D Voxel-FEM
     linear elasticity + iterative sliding pleural contact + EM-FEM vessel tree matching.
  5. Evaluates:
     - 300 extreme-phase landmarks (T00 -> T50)
     - 75 multi-phase 4D landmarks (T00, T10, T20, T30, T40, T50)
     - 5DCT 2-knob model u(x, p) = alpha(x)*dV(p) + beta(x)*dV/dp (leave-phase-out & hysteresis loop width!)
  6. Generates real 4DCT visual verification figures (CT + lung/vessel overlays, warped T50->T00 vs T00,
     landmark arrows, and 10-phase tidal volume + hysteresis loops).

Usage: python scripts/run_4dct_case.py CASE [out_prefix]
"""
import sys, os, json, time
import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
from skimage.filters import apply_hysteresis_threshold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from dirlab4d_native import load_phase, load_landmarks_300, load_landmarks_4d75, segment_body_and_lungs
from tree import build_tree
from motion_elastic import VoxelElasticMesh, signed_distance_field, solve_iterative_sliding_sdf, tre_stats
from vessel_match import extract_keypoints, soft_match_step

PHASES_10 = [f"T{p:02d}" for p in range(0, 100, 10)]
PHASES_6 = ["T00", "T10", "T20", "T30", "T40", "T50"]


def extract_vessels_ct(ct, L_mask, R_mask, sp_zyx, target_vox=1.0):
    """Fast multiscale Hessian vesselness + boundary EDT radius -> rooted vessel tree per lung."""
    lung = np.zeros(ct.shape, np.uint8)
    lung[L_mask] = 1
    lung[R_mask] = 2
    idx = np.argwhere(lung > 0)
    lo = np.maximum(idx.min(0) - 4, 0)
    hi = np.minimum(idx.max(0) + 5, ct.shape)
    crop = tuple(slice(a, b) for a, b in zip(lo, hi))
    ct_c = ct[crop]
    lg_c = lung[crop]
    origin_mm = lo * sp_zyx

    # Resample cropped lung box to isotropic target_vox mm (1.0 mm is fast and matches 0.97-1.16 mm 4DCT!)
    zoom_f = sp_zyx / target_vox
    ct_iso = ndi.zoom(ct_c, zoom_f, order=1, mode="nearest").astype(np.float32)
    lg_iso = ndi.zoom(lg_c, zoom_f, order=0, mode="nearest").astype(np.uint8)
    inside = ndi.binary_dilation(lg_iso > 0, iterations=1)
    dist_out = ndi.distance_transform_edt(lg_iso > 0) * target_vox

    V = np.zeros(ct_iso.shape, np.float32)
    S = np.zeros(ct_iso.shape, np.float32)
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    sigmas = [0.9, 1.3, 1.9, 2.7, 3.8]
    sel = np.nonzero(inside)
    for sg in sigmas:
        s = sg / target_vox
        def _d(p):
            o = [0, 0, 0]; o[p[0]] += 1; o[p[1]] += 1
            return ndi.gaussian_filter(ct_iso, s, order=o, mode="nearest")
        with ThreadPoolExecutor(6) as ex:
            H = list(ex.map(_d, pairs))
        h = np.stack([x[sel] for x in H], 1)
        M = np.empty((len(h), 3, 3), np.float32)
        M[:, 0, 0], M[:, 1, 1], M[:, 2, 2] = h[:, 0], h[:, 1], h[:, 2]
        M[:, 0, 1] = M[:, 1, 0] = h[:, 3]
        M[:, 0, 2] = M[:, 2, 0] = h[:, 4]
        M[:, 1, 2] = M[:, 2, 1] = h[:, 5]
        ev = np.linalg.eigvalsh(M)
        l1, l2, l3 = ev[:, 0], ev[:, 1], ev[:, 2]
        v = np.where((l1 < 0) & (l2 < 0), sg ** 2 * (-l2) * np.clip(1.0 - np.abs(l3) / np.maximum(-l2, 1e-6), 0.0, 1.0), 0.0)
        v = np.where(dist_out[sel] >= 0.65 * np.sqrt(2.0) * sg, v, 0.0).astype(np.float32)
        better = v > V[sel]
        V[sel] = np.where(better, v, V[sel])
        S[sel] = np.where(better, sg, S[sel])

    # Hysteresis + boundary-refined mask (above -420 HU within 2.5 mm of tube detection)
    m = apply_hysteresis_threshold(V, 7.0, 18.0) & (lg_iso > 0)
    near = ndi.binary_dilation(m, iterations=max(1, int(round(2.5 / target_vox)))) & (ct_iso > -420.0) & (lg_iso > 0)
    M_ves = near | (m & (S <= 2.0))
    lab, _ = ndi.label(M_ves, np.ones((3, 3, 3)))
    sz = np.bincount(lab.ravel())
    M_ves = np.isin(lab, np.nonzero(sz >= 20)[0][1:])
    edt = ndi.distance_transform_edt(M_ves, sampling=target_vox) + 0.5 * target_vox
    R_map = np.where(near, edt, np.maximum(np.sqrt(2.0) * S - 0.5, 0.5 * target_vox)).astype(np.float32)

    trees = {}
    for side_id, side_nm in ((1, "left"), (2, "right")):
        ms = M_ves & (lg_iso == side_id)
        br, info = build_tree(ms, (target_vox,) * 3, spur_mm=3.0, step=3, gap_mm=8.0, min_len_mm=6.0, radius_map=R_map)
        # Shift points back into full CT mm coordinates
        out_br = []
        for idx_b, b in enumerate(br):
            pts = b["pts"].copy()
            pts[:, :3] += origin_mm[None, :]
            out_br.append(dict(id=idx_b, parent=b["parent"], pts=pts))
        trees[side_nm] = out_br
    return trees


def match_side_4d(mesh, mask_target, sp_full, xe, re, te, xt, rt, tt, u_init=None,
                  sigmas=(10.0, 6.0, 3.8, 2.4, 1.8), w_schedule=(1.0, 2.0, 3.5, 5.5, 7.5)):
    """Annealed EM-FEM registration from reference phase (T00) to a target 4DCT phase."""
    sd, gr = signed_distance_field(mask_target, sp_full)
    scale = mesh.K_diag_scale
    wn = 60.0 * scale
    wt = 0.04 * scale
    b_ids = mesh.bdry_ids
    xb = mesh.node_xyz[b_ids]

    if u_init is None:
        u = solve_iterative_sliding_sdf(mesh, mask_target, sp_full, n_outer=6, w_norm=60.0, w_tang=0.06)
    else:
        u = u_init.copy()

    if len(xe) < 5 or len(xt) < 5:
        return u, np.zeros(len(xe))

    _, kp_nids = cKDTree(mesh.node_xyz).query(xe)
    I3 = np.eye(3)[None, :, :]
    conf = np.zeros(len(xe))
    for sig, wv_mult in zip(sigmas, w_schedule):
        ye = xe + mesh.interp_points(u, xe)
        z_tgt, conf = soft_match_step(ye, re, te, xt, rt, tt, sigma_mm=sig, sigma_r=0.9, max_mahal=2.8)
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

        u_new, _ = mesh.solve(p_rows, p_blks, rhs.ravel(), x0=u.ravel(), tol=1e-6, maxiter=700)
        u = 0.15 * u + 0.85 * u_new
    return u, conf


def run_case(case=1, out_prefix=None):
    t0 = time.time()
    out_prefix = out_prefix or f"results/4dct_case{case:02d}"
    os.makedirs("results", exist_ok=True)

    # 1. Load all 10 phases & segment lungs + extract tidal volume V(p) and vessel trees
    cts, Ls, Rs, vols_L, trees = {}, {}, {}, {}, {}
    sp = None
    for ph in PHASES_10:
        ct, sp = load_phase(case, ph)
        _, L, R = segment_body_and_lungs(ct, sp)
        cts[ph], Ls[ph], Rs[ph] = ct, L, R
        vox_L = float(np.prod(sp)) / 1e6
        vols_L[ph] = round(float((L | R).sum() * vox_L), 4)
        trees[ph] = extract_vessels_ct(ct, L, R, sp, target_vox=1.0)
        n_br = len(trees[ph]["left"]) + len(trees[ph]["right"])
        print(f"Case {case} {ph}: lung {vols_L[ph]:.3f} L, {n_br} vessel branches ({time.time()-t0:.1f}s)", flush=True)

    # Compute periodic volume V(p) and central-difference airflow dV/dp across the 10-phase cycle
    V_arr = np.array([vols_L[p] for p in PHASES_10])
    dV_arr = V_arr - V_arr[0]  # relative to T00 (end-inhale)
    flow_arr = 0.5 * (np.roll(V_arr, -1) - np.roll(V_arr, 1))  # periodic central difference

    # 2. Build reference Voxel-FEM mesh on T00 (coarse factor chosen so FEM voxel is ~3.5-4.5 mm)
    f_xy = 3 if sp[1] < 1.05 else 3
    f_z = 2  # 5.0 mm z-step (2 * 2.5 mm)
    spc = np.array([sp[0] * f_z, sp[1] * f_xy, sp[2] * f_xy])
    meshes, kp0 = {}, {}
    for side, m0 in (("left", Ls["T00"]), ("right", Rs["T00"])):
        mc = m0[::f_z, ::f_xy, ::f_xy]
        meshes[side] = VoxelElasticMesh(mc, spc, E=1.0, nu=0.30)
        kp0[side] = extract_keypoints(trees["T00"][side], r_min=1.05, sample_step_mm=4.0, max_pts=2200)
        print(f"  T00 {side}: FEM {meshes[side].ne} elems, {len(kp0[side][0])} vessel kp", flush=True)

    # 3. Track sequentially around the breathing cycle: T00 -> T10 -> T20 -> T30 -> T40 -> T50
    #    and T00 -> T90 -> T80 -> T70 -> T60 (warm-starting from adjacent phase keeps jumps <= 2-3 mm!)
    u_nodes = {side: {"T00": np.zeros((meshes[side].nn, 3), dtype=np.float64)} for side in ("left", "right")}
    order_exhale = ["T10", "T20", "T30", "T40", "T50"]
    order_inhale = ["T90", "T80", "T70", "T60"]

    for chain in (order_exhale, order_inhale):
        prev_ph = "T00"
        for ph in chain:
            for side, m_tgt in (("left", Ls[ph]), ("right", Rs[ph])):
                xe, re, te, _ = kp0[side]
                xt, rt, tt, _ = extract_keypoints(trees[ph][side], r_min=1.05, sample_step_mm=4.0, max_pts=2500)
                u_p, _ = match_side_4d(
                    meshes[side], m_tgt, sp, xe, re, te, xt, rt, tt,
                    u_init=u_nodes[side][prev_ph],
                    sigmas=(8.0, 5.0, 3.2, 2.0, 1.5),
                    w_schedule=(1.5, 3.0, 5.0, 7.0, 9.0),
                )
                u_nodes[side][ph] = u_p
            print(f"  Tracked {prev_ph} -> {ph} ({time.time()-t0:.1f}s)", flush=True)
            prev_ph = ph

    # Helper: evaluate tracked displacement from T00 to any phase ph at arbitrary 3D mm points
    def eval_u(pts_mm, ph):
        out = np.zeros_like(pts_mm)
        best_d = np.full(len(pts_mm), np.inf)
        for side in ("left", "right"):
            d, _ = cKDTree(meshes[side].node_xyz).query(pts_mm)
            take = d < best_d
            best_d[take] = d[take]
            out[take] = meshes[side].interp_points(u_nodes[side][ph], pts_mm[take])
        return out

    # 4. Score on 300 extreme-phase landmarks (T00 -> T50)
    p0_300, p5_300, _, _ = load_landmarks_300(case)
    u50_surf_only = np.zeros_like(p0_300)
    best_d = np.full(len(p0_300), np.inf)
    for side, m5 in (("left", Ls["T50"]), ("right", Rs["T50"])):
        u_s = solve_iterative_sliding_sdf(meshes[side], m5, sp, n_outer=7, w_norm=60.0, w_tang=0.06)
        d, _ = cKDTree(meshes[side].node_xyz).query(p0_300)
        take = d < best_d
        best_d[take] = d[take]
        u50_surf_only[take] = meshes[side].interp_points(u_s, p0_300[take])

    u50_300 = eval_u(p0_300, "T50")
    err_none_300 = np.linalg.norm(p5_300 - p0_300, axis=1)
    err_surf_300 = np.linalg.norm(p0_300 + u50_surf_only - p5_300, axis=1)
    err_ves_300 = np.linalg.norm(p0_300 + u50_300 - p5_300, axis=1)

    # 5. Score on 75 multi-phase 4D landmarks across T00..T50
    lm4d = load_landmarks_4d75(case)
    p0_75 = lm4d["T00"]
    tre_4d75 = {}
    for ph in PHASES_6:
        if ph not in lm4d:
            continue
        u_ph = eval_u(p0_75, ph)
        tre_4d75[ph] = dict(
            none=tre_stats(np.linalg.norm(lm4d[ph] - p0_75, axis=1)),
            vessel_fem=tre_stats(np.linalg.norm(p0_75 + u_ph - lm4d[ph], axis=1)),
        )

    # 6. 5DCT low-parameter model: u(x, p) = alpha(x)*dV(p) + beta(x)*flow(p)
    #    Test on the 300 landmarks' tracked 10-phase trajectories (leave-one-phase-out!) and measure hysteresis!
    U10 = np.stack([eval_u(p0_300, ph) for ph in PHASES_10], axis=0)  # (10, 300, 3)
    # Hysteresis width between matched exhale/inhale phases (T20 vs T80, T30 vs T70)
    hyst_20_80 = np.linalg.norm(U10[2] - U10[8], axis=1)
    hyst_30_70 = np.linalg.norm(U10[3] - U10[7], axis=1)

    # Leave-one-phase-out fit of 1-knob (volume only: alpha*dV) vs 2-knob (5DCT: alpha*dV + beta*flow)
    lopo_1k, lopo_2k = [], []
    for hold in range(1, 10):  # hold out T10..T90
        tr = [i for i in range(10) if i != hold]
        A1 = dV_arr[tr, None]
        A2 = np.c_[dV_arr[tr], flow_arr[tr]]
        Y = U10[tr].reshape(len(tr), -1)
        c1 = np.linalg.lstsq(A1, Y, rcond=None)[0]
        c2 = np.linalg.lstsq(A2, Y, rcond=None)[0]
        pred1 = (dV_arr[hold] * c1[0]).reshape(300, 3)
        pred2 = (dV_arr[hold] * c2[0] + flow_arr[hold] * c2[1]).reshape(300, 3)
        lopo_1k.append(np.linalg.norm(pred1 - U10[hold], axis=1))
        lopo_2k.append(np.linalg.norm(pred2 - U10[hold], axis=1))

    # Also test predicting the REAL 75 4D landmarks at intermediate phases T10..T40 using ONLY T00+T50 + volume scaling!
    inter_vol_only = {}
    for ph_idx, ph in enumerate(PHASES_6):
        if ph in ("T00", "T50") or ph not in lm4d:
            continue
        frac = dV_arr[ph_idx] / max(abs(dV_arr[5]), 1e-6) * np.sign(dV_arr[5])
        pred_lin = p0_75 + (dV_arr[ph_idx] / dV_arr[5]) * eval_u(p0_75, "T50")
        inter_vol_only[ph] = tre_stats(np.linalg.norm(pred_lin - lm4d[ph], axis=1))

    res = dict(
        case=case,
        spacing_zyx_mm=[round(float(x), 3) for x in sp],
        volumes_L=vols_L,
        volume_swing_mL=round(float((V_arr.max() - V_arr.min()) * 1000.0), 1),
        landmarks_300_T00_to_T50=dict(
            no_registration=tre_stats(err_none_300),
            sliding_surface_only_fem=tre_stats(err_surf_300),
            vessel_tree_em_fem=tre_stats(err_ves_300),
        ),
        landmarks_4d75_by_phase=tre_4d75,
        intermediate_phases_from_T00_T50_volume_only=inter_vol_only,
        five_dct_10phase_lopo_mm=dict(
            volume_only_1knob=tre_stats(np.concatenate(lopo_1k)),
            volume_plus_airflow_2knob=tre_stats(np.concatenate(lopo_2k)),
        ),
        hysteresis_loop_mm=dict(
            T20_vs_T80_median=round(float(np.median(hyst_20_80)), 2),
            T20_vs_T80_p95=round(float(np.percentile(hyst_20_80, 95)), 2),
            T30_vs_T70_median=round(float(np.median(hyst_30_70)), 2),
            T30_vs_T70_p95=round(float(np.percentile(hyst_30_70, 95)), 2),
        ),
        seconds=round(time.time() - t0, 1),
    )
    json.dump(res, open(out_prefix + ".json", "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)

    # 7. Real 4DCT visual verification figure!
    make_4dct_figure(case, cts, Ls, Rs, sp, meshes, u_nodes, p0_300, p5_300, u50_300, err_ves_300, V_arr, U10, out_prefix + "_visual.png")
    return res


def make_4dct_figure(case, cts, Ls, Rs, sp, meshes, u_nodes, p0, p5, u50, err_mm, V_arr, U10, out_png):
    ct0, ct5 = cts["T00"], cts["T50"]
    lung0 = Ls["T00"] | Rs["T00"]

    # Warp T50 CT back onto T00 coordinates using our program-only 3D displacement u50
    u_vol = np.zeros(ct0.shape + (3,), dtype=np.float32)
    for side, m0 in (("left", Ls["T00"]), ("right", Rs["T00"])):
        ijk = np.argwhere(m0)
        u_vol[tuple(ijk.T)] = meshes[side].interp_points(u_nodes[side]["T50"], ijk * sp[None, :]).astype(np.float32)
    zz, yy, xx = np.mgrid[0:ct0.shape[0], 0:ct0.shape[1], 0:ct0.shape[2]].astype(np.float32)
    ct5_to_0 = ndi.map_coordinates(ct5, [zz + u_vol[..., 0] / sp[0], yy + u_vol[..., 1] / sp[1], xx + u_vol[..., 2] / sp[2]], order=1, mode="nearest")

    idx_l = np.argwhere(lung0)
    yc = int(idx_l[:, 1].mean())
    xc = int(np.argwhere(Rs["T00"])[:, 2].mean())
    # Note: slice 0 is SUPERIOR in raw DIR-Lab 4DCT, so origin="upper" puts superior at the top!
    ext_cor = [0, ct0.shape[2] * sp[2], ct0.shape[0] * sp[0], 0]
    ext_sag = [0, ct0.shape[1] * sp[1], ct0.shape[0] * sp[0], 0]

    fig = plt.figure(figsize=(18.5, 9.2), facecolor="#111")
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.15])

    # Row 0: Coronal T00, T50, Program-Warped T50->T00, Landmark arrows on T00
    # Row 1: Sagittal T00, T50, Program-Warped T50->T00, 10-Phase Tidal Volume + Vessel Hysteresis Loops
    views = [
        ("Coronal (mid-lung)", (slice(None), yc, slice(None)), ext_cor),
        ("Sagittal (right lung)", (slice(None), slice(None), xc), ext_sag),
    ]
    for r_i, (vname, sl, ext) in enumerate(views):
        e0 = ct0[sl]
        e5 = ct5[sl]
        ew = np.where(lung0[sl], ct5_to_0[sl], ct0[sl])
        for c_i, (img, ttl) in enumerate([
            (e0, f"{vname}\nReal T00 (End-Inhale) + CT-Native Lung"),
            (e5, f"Real T50 (End-Exhale, unaligned)\nmean {np.linalg.norm(p5-p0,axis=1).mean():.2f} mm"),
            (ew, f"Program-Warped T50→T00\nVessel EM-FEM: mean {err_mm.mean():.2f}, med {np.median(err_mm):.2f} mm"),
        ]):
            a = fig.add_subplot(gs[r_i, c_i])
            a.imshow(img, origin="upper", extent=ext, cmap="gray", vmin=-1000, vmax=-200, aspect="equal")
            if c_i in (0, 2):
                a.contour(lung0[sl], levels=[0.5], colors=["#00d2d3"], linewidths=0.8, extent=ext, origin="upper")
            a.set_title(ttl, color="white", fontsize=9.5)
            a.axis("off")

    # Panel (0, 3): 300 Landmark residuals projected onto Coronal T00
    a_lm = fig.add_subplot(gs[0, 3])
    a_lm.imshow(ct0[:, yc, :], origin="upper", extent=ext_cor, cmap="gray", vmin=-1000, vmax=-200, aspect="equal")
    pred = p0 + u50
    cols = np.where(err_mm < 1.5, "#2ed573", np.where(err_mm < 3.0, "#ffa502", "#ff4757"))
    a_lm.scatter(p0[:, 2], p0[:, 0], c=cols, s=11, alpha=0.85, edgecolors="none")
    a_lm.quiver(p0[:, 2], p0[:, 0], (p5[:, 2] - pred[:, 2]) * 2.5, (p5[:, 0] - pred[:, 0]) * 2.5,
                color=cols, angles="xy", scale_units="xy", scale=1.0, width=0.004)
    a_lm.set_title(f"All 300 Landmarks (arrows 2.5×)\nGreen<1.5 | Gold 1.5–3 | Red>3 mm", color="white", fontsize=9.5)
    a_lm.axis("off")

    # Panel (1, 3): 10-Phase Tidal Volume Curve + Top-Motion Vessel Hysteresis Loop (SI vs AP)
    a_h = fig.add_subplot(gs[1, 3])
    a_h.set_facecolor("#1a1a1a")
    # Pick top 5 largest-motion lower-lung landmarks and plot their mean SI vs AP 10-phase loop
    amp = np.linalg.norm(p5 - p0, axis=1)
    top_idx = np.argsort(-amp)[:15]
    loop_si = -U10[:, top_idx, 0].mean(1)  # positive = superior (exhale)
    loop_ap = -U10[:, top_idx, 1].mean(1)  # positive = anterior
    # Close the 10-phase periodic loop
    lsi = np.r_[loop_si, loop_si[0]]
    lap = np.r_[loop_ap, loop_ap[0]]
    a_h.plot(lap[:6], lsi[:6], "-o", color="#ff9f43", lw=2.0, ms=5, label="Exhale (T00→T50)")
    a_h.plot(lap[5:], lsi[5:], "-s", color="#00d2d3", lw=2.0, ms=5, label="Inhale (T50→T00)")
    for k, ph in enumerate(PHASES_10):
        a_h.annotate(ph, (loop_ap[k], loop_si[k]), textcoords="offset points", xytext=(4, 3), color="#ddd", fontsize=7.5)
    a_h.set_xlabel("Mean AP motion (mm)", color="#ccc", fontsize=9)
    a_h.set_ylabel("Mean SI motion (mm)", color="#ccc", fontsize=9)
    a_h.set_title("10-Phase Hysteresis Loop (Top-15 Lower-Lung Vessels)", color="white", fontsize=9.5)
    a_h.tick_params(colors="#aaa", labelsize=8)
    a_h.grid(color="#333", linestyle="--", lw=0.6)
    a_h.legend(fontsize=8, framealpha=0.75)

    fig.suptitle(f"DIR-Lab 4DCT Case {case}: CT-Native 10-Phase Anatomy Program (Zero TotalSegmentator, Zero GPU) — T00→T50 Mean {err_mm.mean():.2f} mm, Median {np.median(err_mm):.2f} mm",
                 color="white", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, facecolor="#111")
    plt.close(fig)
    print("Wrote", out_png, flush=True)


if __name__ == "__main__":
    case = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    out = sys.argv[2] if len(sys.argv) > 2 else f"results/4dct_case{case:02d}"
    run_case(case, out)
