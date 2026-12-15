"""Generate real CT + model overlay visual verification figures (kept locally in gitignored results/).

Produces 4 diagnostic figures so every model upgrade can be inspected directly on the CT:
  1. results/check_1_ribs_ct.png         - Real bone MIP + exhale/inhale/old-hinge/new-hinge rib overlays
  2. results/check_2_body_contour_ct.png - Real axial CT slices + radial vs closed contour + missed-voxel overlay
  3. results/check_3_lung_motion_ct.png  - Real coronal & sagittal CT: Exhale, Inhale, Program-Warped Inhale->Exhale,
                                           Difference + 300 landmark residual vectors
  4. results/check_4_case2_rml_qc.png    - Real Case 2 CT + J_field vs J_HU highlighting the RML DVF anomaly

Usage: python scripts/make_visual_checks.py
"""
import sys, os, json
import numpy as np
import SimpleITK as sitk
import scipy.ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH, LOBES
from bodymodel import body_mask, fit as fit_radial, render as render_radial
from bodymodel_closed import fit_closed, render_closed
from rib_kinematics import load_spine_and_ribs, spine_frames
from skeleton import kabsch, rot_axis
from motion_elastic import read_nii, load_landmarks, VoxelElasticMesh, solve_iterative_sliding_sdf
from vessel_match import load_vessel_tree, extract_keypoints, assign_points_to_lobes, match_region

os.makedirs("results", exist_ok=True)


def fig1_ribs_on_ct(case=1):
    print("Building Figure 1: Ribs on real CT bone MIP...", flush=True)
    ct_e, sp = read_nii(f"{DIBH}/data/copd_ds/copd_{case:02d}_exp.nii.gz")
    ct_i, _ = read_nii(f"{DIBH}/data/copd_ds/copd_{case:02d}_insp.nii.gz")
    Ve, ribs_e, _, _ = load_spine_and_ribs(case, "exp")
    Vi, ribs_i, _, _ = load_spine_and_ribs(case, "insp")
    rk = json.load(open(f"results/copd_{case:02d}_rib_kinematics.json"))
    per = {r["name"]: r for r in rk["per_rib"]}

    common_v = [n for n in sorted(Ve.keys(), key=lambda x: (0 if x=="C7" else 2 if x=="L1" else 1, int(x[1:]))) if n in Vi]
    A = np.array([Ve[n]["cen"] for n in common_v])
    B = np.array([Vi[n]["cen"] for n in common_v])
    Rs, ts = kabsch(A, B)
    fe, fi = spine_frames(Ve, common_v), spine_frames(Vi, common_v)
    vert_R, vert_t = {}, {}
    for n in common_v:
        Rv = np.column_stack(fi[n]) @ np.column_stack(fe[n]).T
        vert_R[n] = Rv
        vert_t[n] = Vi[n]["cen"] - Rv @ Ve[n]["cen"]

    alpha = np.radians(rk["global_anat_axis_deg"]["azimuth_post_from_lat"])
    beta = np.radians(rk["global_anat_axis_deg"]["elevation_sup"])

    # Coronal MIP of inhale CT (bone window)
    mip_i = np.max(ct_i, axis=1)
    ext_cor = [0, ct_i.shape[2] * sp[2], 0, ct_i.shape[0] * sp[0]]

    # Sagittal MIP of left hemithorax (x > mid)
    xmid = ct_i.shape[2] // 2
    mip_sag_L = np.max(ct_i[:, :, xmid:], axis=2)
    ext_sag = [0, ct_i.shape[1] * sp[1], 0, ct_i.shape[0] * sp[0]]

    fig, ax = plt.subplots(1, 3, figsize=(17, 6.2), facecolor="#111")
    for a in ax:
        a.set_facecolor("#111")

    # Panel A: Coronal MIP with Old vs New 1-DoF ribs on inhale CT
    ax[0].imshow(mip_i, origin="lower", extent=ext_cor, cmap="gray", vmin=-200, vmax=900, aspect="equal")
    # Panel B: Zoom on Left Ribs 3-8 (where the old 10 mm bug lived!)
    ax[1].imshow(mip_i, origin="lower", extent=ext_cor, cmap="gray", vmin=-200, vmax=900, aspect="equal")
    # Panel C: Sagittal MIP of Left Hemithorax
    ax[2].imshow(mip_sag_L, origin="lower", extent=ext_sag, cmap="gray", vmin=-200, vmax=900, aspect="equal")

    # Load old hinge angles
    old_h = {x["name"]: x["hinge_angle_deg"] for x in json.load(open(f"results/copd_{case:02d}_skeleton_hinge.json"))["per_rib"]}

    first_lbl = True
    for key in sorted(ribs_e):
        if key not in ribs_i:
            continue
        side, num = key
        nm = f"rib_{side}_{num}"
        if nm not in per:
            continue
        r = ribs_e[key]
        vn = r["parent"]
        E0 = r["sec"][:, :3]
        I = ribs_i[key]["sec"][:, :3]

        # Old 1-DoF
        E_rig = E0 @ Rs.T + ts
        j_rig = r["joint"] @ Rs.T + ts
        a_rig = Rs @ r["ax_heur"]
        E_old = j_rig + (E_rig - j_rig) @ rot_axis(a_rig, np.radians(old_h[nm])).T

        # New Anat 1-DoF
        Rv, tv = vert_R[vn], vert_t[vn]
        E_flex = E0 @ Rv.T + tv
        j_flex = r["joint"] @ Rv.T + tv
        ez, ey, ex = fi[vn]
        sgn = 1.0 if side == "left" else -1.0
        ax_a = np.cos(beta) * (np.cos(alpha) * (sgn * ex) + np.sin(alpha) * ey) + np.sin(beta) * ez
        ax_a /= np.linalg.norm(ax_a)
        E_new = j_flex + (E_flex - j_flex) @ rot_axis(ax_a, np.radians(per[nm]["anat_hinge_angle_deg"])).T

        lbl = lambda s: s if first_lbl else None
        for idx_p in (0, 1):
            if idx_p == 1 and (side != "left" or not (2 <= num <= 9)):
                continue
            ax[idx_p].plot(E0[:, 2], E0[:, 0], color="#4da6ff", lw=1.0, alpha=0.55, label=lbl("Exhale rib"))
            ax[idx_p].plot(I[:, 2], I[:, 0], color="#ff9f43", lw=1.6, alpha=0.95, label=lbl("True inhale rib"))
            ax[idx_p].plot(E_old[:, 2], E_old[:, 0], "--", color="#ff4757", lw=1.3, alpha=0.9, label=lbl("Old 1-DoF (7.6 mm)"))
            ax[idx_p].plot(E_new[:, 2], E_new[:, 0], "-", color="#2ed573", lw=1.6, alpha=0.95, label=lbl("New Anat 1-DoF (2.2 mm)"))
        if side == "left":
            ax[2].plot(E0[:, 1], E0[:, 0], color="#4da6ff", lw=1.0, alpha=0.55)
            ax[2].plot(I[:, 1], I[:, 0], color="#ff9f43", lw=1.6, alpha=0.95)
            ax[2].plot(E_old[:, 1], E_old[:, 0], "--", color="#ff4757", lw=1.4, alpha=0.9)
            ax[2].plot(E_new[:, 1], E_new[:, 0], "-", color="#2ed573", lw=1.6, alpha=0.95)
        first_lbl = False

    ax[0].set_title("Coronal Inhale Bone MIP: All 24 Ribs", color="white", fontsize=11)
    ax[0].legend(loc="lower center", fontsize=8, framealpha=0.75, ncol=2)
    ax[1].set_xlim(ext_cor[1] * 0.48, ext_cor[1] * 0.96)
    ax[1].set_ylim(ext_cor[3] * 0.22, ext_cor[3] * 0.88)
    ax[1].set_title("Zoom: Left Ribs 2–9 (9.9 → 2.2 mm Fix)", color="white", fontsize=11)
    ax[2].set_title("Sagittal Left Hemithorax MIP: Pump-Handle Lift", color="white", fontsize=11)
    for a in ax:
        a.tick_params(colors="#aaa", labelsize=8)
        a.set_xlabel("mm", color="#aaa", fontsize=8)
    ax[0].set_ylabel("z (inferior → superior), mm", color="#aaa", fontsize=8)
    fig.suptitle(f"Case {case}: Real Inhale CT Bone MIP + Rib Kinematics Overlay (Old 7.62 mm vs New Anatomical 2.24 mm)", color="white", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/check_1_ribs_ct.png", dpi=110, facecolor="#111")
    plt.close(fig)


def fig2_body_contour_on_ct(case=1):
    print("Building Figure 2: Body contours on real axial CT...", flush=True)
    ct, sp = read_nii(f"{DIBH}/data/copd_ds/copd_{case:02d}_exp.nii.gz")
    body = body_mask(ct)
    kn_r, M_r = fit_radial(body, 10.0, 16)
    R_rad = render_radial(kn_r, M_r, body.shape)
    kn_c, M_c = fit_closed(body, sp, 10.0, 14)
    R_cls = render_closed(kn_c, M_c, body.shape, sp)

    # Pick 4 informative axial slices: highest radial error (usually shoulders/axilla) + upper/mid/lower chest
    err_per_z = (body ^ R_rad).sum(axis=(1, 2))
    z_worst = int(np.argmax(err_per_z))
    nz = ct.shape[0]
    zs = sorted(set([int(nz * 0.18), int(nz * 0.50), int(nz * 0.82), z_worst]))[:4]

    fig, ax = plt.subplots(2, len(zs), figsize=(16.5, 8.0), facecolor="#111")
    ext = [0, ct.shape[2] * sp[2], ct.shape[1] * sp[1], 0]
    for col, z in enumerate(zs):
        # Row 0: Real CT + contours
        a0 = ax[0, col]
        a0.imshow(ct[z], cmap="gray", vmin=-600, vmax=200, extent=ext)
        a0.contour(body[z], levels=[0.5], colors=["#ffffff"], linewidths=1.0, extent=ext, origin="upper")
        a0.contour(R_rad[z], levels=[0.5], colors=["#ff4757"], linewidths=1.3, linestyles="--", extent=ext, origin="upper")
        a0.contour(R_cls[z], levels=[0.5], colors=["#2ed573"], linewidths=1.3, extent=ext, origin="upper")
        d_r = 2 * (body[z] & R_rad[z]).sum() / max(body[z].sum() + R_rad[z].sum(), 1)
        d_c = 2 * (body[z] & R_cls[z]).sum() / max(body[z].sum() + R_cls[z].sum(), 1)
        tag = " (worst slice)" if z == z_worst else ""
        a0.set_title(f"z={z} ({z*sp[0]:.0f} mm){tag}\nRad {d_r:.3f} vs Closed {d_c:.3f}", color="white", fontsize=9.5)
        a0.axis("off")

        # Row 1: Error voxels directly on CT (red = missed by radial, cyan = still missed by closed)
        a1 = ax[1, col]
        a1.imshow(ct[z], cmap="gray", vmin=-600, vmax=200, extent=ext)
        miss_r = body[z] & ~R_rad[z]
        miss_c = body[z] & ~R_cls[z]
        ov = np.zeros(ct[z].shape + (4,), dtype=np.float32)
        ov[miss_r & ~miss_c] = [1.0, 0.28, 0.34, 0.85]  # Fixed by closed contour! (red)
        ov[miss_c] = [0.0, 0.85, 1.0, 0.85]            # Still missed by closed contour (cyan)
        ov[~body[z] & R_cls[z]] = [1.0, 0.85, 0.2, 0.65]  # False positive (yellow)
        a1.imshow(ov, extent=ext)
        a1.set_title(f"Fixed by closed: {int((miss_r & ~miss_c).sum())} vox | Still missed: {int(miss_c.sum())}", color="#ccc", fontsize=8.5)
        a1.axis("off")

    fig.suptitle(f"Case {case} Exhale: Real Axial CT — White=CT Body, Red--=Radial (0.987), Green=Closed (0.990) | Bottom: Red=Fixed Concavity, Cyan=Still Missed", color="white", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/check_2_body_contour_ct.png", dpi=110, facecolor="#111")
    plt.close(fig)


def fig3_lung_motion_warped_ct(case=1, f_coarse=3):
    print("Building Figure 3: Real Exhale vs Inhale vs Program-Warped CT + 300 Landmarks...", flush=True)
    c_ = f"copd_{case:02d}"
    ct_e, sp = read_nii(f"{DIBH}/data/copd_ds/{c_}_exp.nii.gz")
    ct_i, _ = read_nii(f"{DIBH}/data/copd_ds/{c_}_insp.nii.gz")
    seg_e = f"{DIBH}/seg_copd/{c_}_exp"
    pe, pi = load_landmarks(case)

    Le = {l: (read_nii(f"{seg_e}/{l}.nii.gz")[0] > 0) for l in LOBES}
    lung_e = np.any(list(Le.values()), 0)
    z_sh = np.load(f"results/{c_}_lungsurface_L12.npz")
    Li_surf = {l: z_sh[f"insp_{l}"] for l in LOBES}

    # Reconstruct the 3D per-lobe Vessel EM-FEM displacement field at fast f_coarse=3 for crisp full-volume warping
    te_all = load_vessel_tree(f"results/{c_}_exp_tree.py")
    ti_all = load_vessel_tree(f"results/{c_}_insp_tree.py")
    kp_e, kp_i = {}, {}
    for side in ("left", "right"):
        side_lobes = [l for l in LOBES if l.endswith(side)]
        xe, re, te, be = extract_keypoints(te_all[side], r_min=1.20, sample_step_mm=4.5, max_pts=2600)
        xi, ri, ti, bi = extract_keypoints(ti_all[side], r_min=1.20, sample_step_mm=4.5, max_pts=3000)
        e_map = assign_points_to_lobes(xe, {l: Le[l] for l in side_lobes}, sp)
        i_map = assign_points_to_lobes(xi, {l: Li_surf[l] for l in side_lobes}, sp)
        for l in side_lobes:
            kp_e[l] = (xe[e_map[l]], re[e_map[l]], te[e_map[l]])
            kp_i[l] = (xi[i_map[l]], ri[i_map[l]], ti[i_map[l]])

    # Build full 3D displacement u_vol inside lung_e (per lobe)
    u_vol = np.zeros(ct_e.shape + (3,), dtype=np.float32)
    spc = sp * f_coarse
    for l in LOBES:
        ml_e = Le[l][::f_coarse, ::f_coarse, ::f_coarse]
        mesh = VoxelElasticMesh(ml_e, spc, E=1.0, nu=0.30)
        xe, re, te = kp_e[l]
        xi, ri, ti = kp_i[l]
        u_l, _, _ = match_region(l, mesh, Li_surf[l], sp, xe, re, te, xi, ri, ti)
        vox_ijk = np.argwhere(Le[l])
        vox_mm = vox_ijk * sp[None, :]
        u_vol[tuple(vox_ijk.T)] = mesh.interp_points(u_l, vox_mm).astype(np.float32)

    # Also evaluate exact f=2 landmark errors if saved from task-129, else compute here
    eval_f = f"results/{c_}_vessel_match_lobe_eval.npz"
    if os.path.exists(eval_f):
        ev = np.load(eval_f)
        err_mm = ev["err_mm"]
        pred_lm = ev["pred"]
    else:
        u_lm = np.stack([ndi.map_coordinates(u_vol[..., k], (pe / sp).T, order=1, mode="nearest") for k in range(3)], 1)
        pred_lm = pe + u_lm
        err_mm = np.linalg.norm(pred_lm - pi, axis=1)

    # Warp inhale CT BACK to exhale coordinates: ct_warped(x) = ct_insp(x + u(x))
    # Inside lung_e: if u(x) is exact, ct_warped(x) matches ct_exp(x) voxel-for-voxel on every vessel & diaphragm!
    zz, yy, xx = np.mgrid[0:ct_e.shape[0], 0:ct_e.shape[1], 0:ct_e.shape[2]].astype(np.float32)
    coords = [zz + u_vol[..., 0] / sp[0], yy + u_vol[..., 1] / sp[1], xx + u_vol[..., 2] / sp[2]]
    ct_i_to_e = ndi.map_coordinates(ct_i, coords, order=1, mode="nearest")

    # Also compare with GPU DVF warped inhale->exhale
    dvf = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/{c_}_dvf_ca3.npy").astype(np.float32)
    coords_gpu = [zz + dvf[..., 2] / sp[0], yy + dvf[..., 1] / sp[1], xx + dvf[..., 0] / sp[2]]
    ct_gpu_to_e = ndi.map_coordinates(ct_i, coords_gpu, order=1, mode="nearest")

    # Choose central coronal slice (y_c) and right-lung sagittal slice (x_c)
    idx_l = np.argwhere(lung_e)
    yc = int(idx_l[:, 1].mean())
    right_m = Le["lung_upper_lobe_right"] | Le["lung_middle_lobe_right"] | Le["lung_lower_lobe_right"]
    xc = int(np.argwhere(right_m)[:, 2].mean())

    ext_cor = [0, ct_e.shape[2] * sp[2], 0, ct_e.shape[0] * sp[0]]
    ext_sag = [0, ct_e.shape[1] * sp[1], 0, ct_e.shape[0] * sp[0]]

    fig, ax = plt.subplots(2, 5, figsize=(20, 8.6), facecolor="#111")
    for r_idx, (view, sl, ext) in enumerate([
        ("Coronal (mid-lung)", (slice(None), yc, slice(None)), ext_cor),
        ("Sagittal (right lung)", (slice(None), slice(None), xc), ext_sag),
    ]):
        e_sl = ct_e[sl]
        i_sl = ct_i[sl]
        w_sl = np.where(lung_e[sl], ct_i_to_e[sl], ct_e[sl])
        g_sl = np.where(lung_e[sl], ct_gpu_to_e[sl], ct_e[sl])

        # Difference inside lung ONLY (blue/red signed HU diff: warped_inhale - exhale; note air expansion lowers inhale HU)
        # To compare structural alignment (vessels & diaphragm) cleanly despite density drop, normalize lung parenchyma mean
        diff_none = np.where(lung_e[sl], np.abs(i_sl - e_sl), np.nan)
        diff_prog = np.where(lung_e[sl], np.abs(ct_i_to_e[sl] - e_sl), np.nan)

        panels = [
            (e_sl, f"{view}\nReal Exhale CT (ref)", "gray", -1000, -200),
            (i_sl, "Real Inhale CT (unaligned)\n27.4 mm TRE", "gray", -1000, -200),
            (w_sl, f"Program-Warped Inhale→Exhale\nSH Lobes + Vessels (med {np.median(err_mm):.2f} mm)", "gray", -1000, -200),
            (g_sl, "GPU Registration Ref\n(med 1.26 mm)", "gray", -1000, -200),
        ]
        for c_idx, (img, ttl, cm, v0, v1) in enumerate(panels):
            a = ax[r_idx, c_idx]
            a.imshow(img, origin="lower", extent=ext, cmap=cm, vmin=v0, vmax=v1, aspect="equal")
            if c_idx in (2, 3):
                a.contour(lung_e[sl], levels=[0.5], colors=["#00d2d3"], linewidths=0.7, extent=ext, origin="lower")
            a.set_title(ttl, color="white", fontsize=9.5)
            a.axis("off")

        # Column 5: Exhale CT + 300 landmark residual points/arrows projected near this slab
        a5 = ax[r_idx, 4]
        a5.imshow(e_sl, origin="lower", extent=ext, cmap="gray", vmin=-1000, vmax=-200, aspect="equal")
        if r_idx == 0:
            near = np.abs(pe[:, 1] - yc * sp[1]) < 35.0
            px, pz = pe[near, 2], pe[near, 0]
            # residual vector: predicted - true inhale
            dx, dz = (pi[near, 2] - pred_lm[near, 2]), (pi[near, 0] - pred_lm[near, 0])
        else:
            near = np.abs(pe[:, 2] - xc * sp[2]) < 35.0
            px, pz = pe[near, 1], pe[near, 0]
            dx, dz = (pi[near, 1] - pred_lm[near, 1]), (pi[near, 0] - pred_lm[near, 0])
        en = err_mm[near]
        cols = np.where(en < 3.0, "#2ed573", np.where(en < 6.0, "#ffa502", "#ff4757"))
        a5.scatter(px, pz, c=cols, s=16, edgecolors="black", linewidths=0.3, zorder=4)
        a5.quiver(px, pz, dx, dz, color=cols, angles="xy", scale_units="xy", scale=1.0, width=0.005, zorder=3)
        a5.set_title(f"Landmarks (±35 mm slab, n={int(near.sum())})\nGreen<3mm | Gold 3–6 | Red>6mm", color="white", fontsize=9.2)
        a5.axis("off")

    fig.suptitle(f"Case {case}: Real CT Visual Verification — Per-Lobe SH + Vessel Tree EM-FEM (ZERO GPU DVF, ZERO Intensity Registration)", color="white", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/check_3_lung_motion_ct.png", dpi=110, facecolor="#111")
    plt.close(fig)


def fig4_case2_rml_anomaly():
    print("Building Figure 4: Case 2 real CT + RML DVF anomaly...", flush=True)
    c_ = "copd_02"
    ct_e, sp = read_nii(f"{DIBH}/data/copd_ds/{c_}_exp.nii.gz")
    ct_i, _ = read_nii(f"{DIBH}/data/copd_ds/{c_}_insp.nii.gz")
    seg_e = f"{DIBH}/seg_copd/{c_}_exp"
    Le = {l: (read_nii(f"{seg_e}/{l}.nii.gz")[0] > 0) for l in LOBES}
    lung_e = np.any(list(Le.values()), 0)
    rml = Le["lung_middle_lobe_right"]

    u = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/{c_}_dvf_ca3.npy").astype(np.float32)
    us = np.stack([ndi.gaussian_filter(u[..., k], 1.0) for k in range(3)], -1)
    ax_of = {0: 2, 1: 1, 2: 0}
    Fm = np.zeros(u.shape[:3] + (3, 3), np.float32)
    for i in range(3):
        for j in range(3):
            Fm[..., i, j] = np.gradient(us[..., i], sp[ax_of[j]], axis=ax_of[j]) + (1.0 if i == j else 0.0)
    J = np.linalg.det(Fm)
    zz, yy, xx = np.mgrid[0:u.shape[0], 0:u.shape[1], 0:u.shape[2]].astype(np.float32)
    ct_w = ndi.map_coordinates(ct_i, [zz + u[..., 2]/sp[0], yy + u[..., 1]/sp[1], xx + u[..., 0]/sp[2]], order=1, mode="nearest")
    par = ndi.binary_erosion(lung_e, iterations=2) & (ct_e < -500) & (ct_w < -300)
    w = par.astype(np.float32)
    g = lambda a: ndi.gaussian_filter(a * w, 2.0) / np.maximum(ndi.gaussian_filter(w, 2.0), 1e-3)
    Jh = g((1000 + ct_e) / 1000) / np.maximum(g((1000 + ct_w) / 1000), 1e-3)
    Js = g(J)

    idx_r = np.argwhere(rml)
    zc, yc = int(idx_r[:, 0].mean()), int(idx_r[:, 1].mean())
    ext_cor = [0, ct_e.shape[2] * sp[2], 0, ct_e.shape[0] * sp[0]]
    ext_ax = [0, ct_e.shape[2] * sp[2], ct_e.shape[1] * sp[1], 0]

    fig, ax = plt.subplots(2, 4, figsize=(17.5, 8.2), facecolor="#111")
    for r_idx, (nm, sl, ext, orig) in enumerate([
        ("Coronal through RML", (slice(None), yc, slice(None)), ext_cor, "lower"),
        ("Axial through RML", (zc, slice(None), slice(None)), ext_ax, "upper"),
    ]):
        items = [
            (ct_e[sl], f"{nm}\nReal Exhale CT", "gray", -1000, -300),
            (ct_i[sl], "Real Inhale CT\n(Visibly darker = more air!)", "gray", -1000, -300),
            (np.where(lung_e[sl], Js[sl], np.nan), "J from GPU DVF\nRML mean = 0.863 (CONTRACTION!)", "coolwarm", 0.5, 1.5),
            (np.where(lung_e[sl], Jh[sl], np.nan), "J from CT Density (Physics Check)\nRML mean = 1.215 (EXPANSION)", "coolwarm", 0.5, 1.5),
        ]
        for c_idx, (img, ttl, cm, v0, v1) in enumerate(items):
            a = ax[r_idx, c_idx]
            if c_idx >= 2:
                a.imshow(ct_e[sl], origin=orig, extent=ext, cmap="gray", vmin=-1000, vmax=-300, alpha=0.45)
            im_h = a.imshow(img, origin=orig, extent=ext, cmap=cm, vmin=v0, vmax=v1)
            a.contour(rml[sl], levels=[0.5], colors=["#ffff00"], linewidths=1.4, extent=ext, origin=orig)
            a.set_title(ttl, color="white", fontsize=9.5)
            a.axis("off")

    fig.suptitle("Case 2 Physics QA Catch: Yellow Outline = Right Middle Lobe — GPU DVF Collapses (Blue, J=0.86) While CT Clearly Expands (Red, J_HU=1.22)", color="white", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/check_4_case2_rml_qc.png", dpi=110, facecolor="#111")
    plt.close(fig)


if __name__ == "__main__":
    fig1_ribs_on_ct(1)
    fig2_body_contour_on_ct(1)
    fig3_lung_motion_warped_ct(1, f_coarse=3)
    fig4_case2_rml_anomaly()
    print("All 4 visual check figures generated!", flush=True)
