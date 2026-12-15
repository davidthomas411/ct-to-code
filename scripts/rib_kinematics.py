"""Improved articulated spine and rib kinematics (exhale -> inhale).

Fixes three issues in skeleton_program.py:
1. Reads voxel spacing from the NIfTI header instead of hardcoding [2.0, 1.5, 1.5] mm.
2. Accounts for thoracic spine flexion (per-vertebra centroid + smooth local spine frame)
   instead of forcing all 14 vertebrae (C7-L1) to move rigidly.
3. Replaces the noisy first-25mm rib-neck axis heuristic (which caused ~10 mm left-rib error
   vs ~2.5 mm right-rib error on Case 1) with:
   - a bilaterally symmetric anatomical costovertebral axis (2 global angles in the vertebra frame)
   - a 2-DoF biomechanical pump-handle + bucket-handle model (lateral + AP axes in the vertebra frame).

Usage: python scripts/rib_kinematics.py CASE [out_prefix]
"""
import sys, os, json, time
import numpy as np
import SimpleITK as sitk
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH
from skeleton import rib_sections, kabsch, rot_axis

VERT = ["C7"] + [f"T{i}" for i in range(1, 13)] + ["L1"]


def read_mask_and_spacing(path):
    if not os.path.exists(path):
        return None, None
    im = sitk.ReadImage(path)
    sp_zyx = np.array(im.GetSpacing()[::-1], dtype=float)
    return (sitk.GetArrayFromImage(im) > 0), sp_zyx


def load_spine_and_ribs(case, phase):
    seg = f"{DIBH}/seg_copd/copd_{case:02d}_{phase}"
    V, ribs = {}, {}
    sp_ref, shape_ref = None, None
    for n in VERT:
        m, sp = read_mask_and_spacing(f"{seg}/vertebrae_{n}.nii.gz")
        if m is None or m.sum() < 100:
            continue
        sp_ref, shape_ref = sp, m.shape
        V[n] = dict(mask=m, cen=np.argwhere(m).mean(0) * sp)
    for side in ("left", "right"):
        for i in range(1, 13):
            vn = f"T{i}"
            m, sp = read_mask_and_spacing(f"{seg}/rib_{side}_{i}.nii.gz")
            if m is None or m.sum() < 100 or vn not in V:
                continue
            sec = rib_sections(m, sp, V[vn]["cen"])
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sec[:, :3], axis=0), axis=1))]
            k = max(2, int(np.searchsorted(s, 25.0)))
            ax_heur = sec[min(k, len(sec) - 1), :3] - sec[0, :3]
            ax_heur /= np.maximum(np.linalg.norm(ax_heur), 1e-9)
            ribs[(side, i)] = dict(
                sec=sec,
                joint=sec[0, :3].copy(),
                ax_heur=ax_heur,
                parent=vn,
                side=side,
                num=i,
            )
    return V, ribs, sp_ref, shape_ref


def spine_frames(V, order):
    """Build local orthonormal vertebra frame (e_sup, e_post, e_left) along the spine curve."""
    pts = np.array([V[n]["cen"] for n in order])
    # order goes C7 -> T1 -> ... -> L1 (superior to inferior in anatomy), so tangent from inferior to superior:
    tang = np.zeros_like(pts)
    for idx in range(len(pts)):
        lo = max(0, idx - 1)
        hi = min(len(pts) - 1, idx + 1)
        v = pts[lo] - pts[hi]  # superior direction (+z)
        if np.linalg.norm(v) < 1e-6:
            v = np.array([1.0, 0.0, 0.0])
        tang[idx] = v / np.linalg.norm(v)
    frames = {}
    for idx, n in enumerate(order):
        ez = tang[idx]  # superior
        # approximate left (+x in CT array) made orthogonal to spine tangent
        ex_raw = np.array([0.0, 0.0, 1.0])
        ex = ex_raw - np.dot(ex_raw, ez) * ez
        ex /= np.linalg.norm(ex)
        ey = np.cross(ex, ez)  # posterior (+y in CT array: x cross z = -y? check: z=[1,0,0], x=[0,0,1] -> x cross z = [0,1,0])
        ey /= np.linalg.norm(ey)
        # Ensure ey points posterior (+y)
        if ey[1] < 0:
            ey = -ey
        frames[n] = (ez, ey, ex)  # (superior, posterior, patient_left)
    return frames


def sym_cost(E, I, tI):
    tE = cKDTree(E)
    return 0.5 * (float(np.median(tI.query(E)[0])) + float(np.median(tE.query(I)[0])))


def fit_case(case, out_prefix=None):
    t0 = time.time()
    Ve, ribs_e, sp, shape = load_spine_and_ribs(case, "exp")
    Vi, ribs_i, _, _ = load_spine_and_ribs(case, "insp")
    common_v = [n for n in VERT if n in Ve and n in Vi]
    A = np.array([Ve[n]["cen"] for n in common_v])
    B = np.array([Vi[n]["cen"] for n in common_v])
    Rs, ts = kabsch(A, B)

    # Local vertebra transforms: translation from exact vertebra centroid + local spine-tangent rotation
    fe = spine_frames(Ve, common_v)
    fi = spine_frames(Vi, common_v)
    vert_R, vert_t = {}, {}
    for n in common_v:
        Me = np.column_stack(fe[n])
        Mi = np.column_stack(fi[n])
        Rv = Mi @ Me.T
        vert_R[n] = Rv
        vert_t[n] = Vi[n]["cen"] - Rv @ Ve[n]["cen"]

    common_ribs = sorted(k for k in ribs_e if k in ribs_i and ribs_e[k]["parent"] in vert_R)

    # Precompute target trees and spine-moved ribs
    pre = {}
    for key in common_ribs:
        r = ribs_e[key]
        vn = r["parent"]
        E0 = r["sec"][:, :3]
        I = ribs_i[key]["sec"][:, :3]
        tI = cKDTree(I)
        # Global rigid spine move (baseline)
        E_rig = E0 @ Rs.T + ts
        j_rig = r["joint"] @ Rs.T + ts
        a_rig = Rs @ r["ax_heur"]
        # Local articulated vertebra move (flexing spine)
        Rv, tv = vert_R[vn], vert_t[vn]
        # Anchor pivot at the rib's costovertebral head (moved with parent vertebra)
        E_flex = E0 @ Rv.T + tv
        j_flex = r["joint"] @ Rv.T + tv
        ez, ey, ex = fi[vn]  # inhale vertebra frame (sup, post, left)
        pre[key] = dict(
            E0=E0, I=I, tI=tI,
            E_rig=E_rig, j_rig=j_rig, a_rig=a_rig,
            E_flex=E_flex, j_flex=j_flex,
            ez=ez, ey=ey, ex=ex, side=r["side"], num=r["num"],
        )

    def fit_1dof_axis(p, axis):
        E1, j1, I, tI = p["E_flex"], p["j_flex"], p["I"], p["tI"]
        def f(th):
            return sym_cost(j1 + (E1 - j1) @ rot_axis(axis, th).T, I, tI)
        grid = np.linspace(-0.55, 0.55, 35)
        vals = [f(t) for t in grid]
        t0_ = grid[int(np.argmin(vals))]
        o = minimize_scalar(f, bounds=(t0_ - 0.04, t0_ + 0.04), method="bounded")
        return float(o.x), float(o.fun)

    # Optimize 2 global bilateral anatomical axis angles (azim in posterior-lateral plane, elev toward superior)
    # In vertebra frame: for left rib, outward lateral = +ex; for right rib, outward lateral = -ex.
    def anat_axis(p, alpha, beta):
        sgn = 1.0 if p["side"] == "left" else -1.0
        # alpha: azimuth from lateral toward posterior; beta: elevation toward superior
        v = np.cos(beta) * (np.cos(alpha) * (sgn * p["ex"]) + np.sin(alpha) * p["ey"]) + np.sin(beta) * p["ez"]
        return v / np.linalg.norm(v)

    # Coarse grid search for bilateral (alpha, beta) using ribs 2..10 (true/false ribs)
    fit_keys = [k for k in common_ribs if 2 <= k[1] <= 10]
    best_ab = (1e9, 0.5, 0.0)
    for alpha in np.linspace(-0.3, 1.3, 9):
        for beta in np.linspace(-0.5, 0.5, 5):
            errs = [fit_1dof_axis(pre[k], anat_axis(pre[k], alpha, beta))[1] for k in fit_keys]
            med = float(np.median(errs))
            if med < best_ab[0]:
                best_ab = (med, float(alpha), float(beta))
    # Refine (alpha, beta) with Nelder-Mead
    def ab_obj(ab):
        return float(np.median([fit_1dof_axis(pre[k], anat_axis(pre[k], ab[0], ab[1]))[1] for k in fit_keys]))
    o_ab = minimize(ab_obj, [best_ab[1], best_ab[2]], method="Nelder-Mead", options=dict(xatol=0.02, fatol=0.02, maxiter=40))
    alpha_opt, beta_opt = float(o_ab.x[0]), float(o_ab.x[1])

    rows = []
    rib_disps = {}
    for key in common_ribs:
        p = pre[key]
        I, tI = p["I"], p["tI"]
        c_none = sym_cost(p["E0"], I, tI)
        c_rig = sym_cost(p["E_rig"], I, tI)
        c_flex = sym_cost(p["E_flex"], I, tI)

        # Baseline old 1-DoF (rigid spine + 25 mm heuristic axis)
        def f_old(th):
            return sym_cost(p["j_rig"] + (p["E_rig"] - p["j_rig"]) @ rot_axis(p["a_rig"], th).T, I, tI)
        g = np.linspace(-0.5, 0.5, 41)
        t0_ = g[int(np.argmin([f_old(t) for t in g]))]
        o_old = minimize_scalar(f_old, bounds=(t0_ - 0.03, t0_ + 0.03), method="bounded")

        # New 1-DoF (flexing spine + shared bilateral anatomical hinge axis)
        ax_a = anat_axis(p, alpha_opt, beta_opt)
        th_a, c_a1 = fit_1dof_axis(p, ax_a)

        # New 2-DoF (flexing spine + pump-handle [lateral ex] + bucket-handle [posterior ey])
        def f_2dof(ab):
            R1 = rot_axis(p["ex"], ab[0])  # pump-handle (sagittal elevation)
            R2 = rot_axis(p["ey"], ab[1])  # bucket-handle (coronal elevation)
            E = p["j_flex"] + (p["E_flex"] - p["j_flex"]) @ (R2 @ R1).T
            return sym_cost(E, I, tI)
        # Initialize 2-DoF from the 1-DoF solution projected onto (ex, ey)
        init2 = [th_a * float(np.dot(ax_a, p["ex"])), th_a * float(np.dot(ax_a, p["ey"]))]
        o_2 = minimize(f_2dof, init2, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=300))
        R1 = rot_axis(p["ex"], o_2.x[0]); R2 = rot_axis(p["ey"], o_2.x[1])
        E_2dof = p["j_flex"] + (p["E_flex"] - p["j_flex"]) @ (R2 @ R1).T

        # 3-DoF rotation about flexing parent joint
        def f_3dof(w):
            ang = float(np.linalg.norm(w))
            Rm = np.eye(3) if ang < 1e-9 else rot_axis(w, ang)
            return sym_cost(p["j_flex"] + (p["E_flex"] - p["j_flex"]) @ Rm.T, I, tI)
        o_3 = minimize(f_3dof, [o_2.x[0] * p["ex"][k] + o_2.x[1] * p["ey"][k] for k in range(3)],
                       method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=400))

        E_1dof = p["j_flex"] + (p["E_flex"] - p["j_flex"]) @ rot_axis(ax_a, th_a).T
        nm = f"rib_{key[0]}_{key[1]}"
        rib_disps[nm] = dict(
            exp=p["E0"],
            disp_1dof=E_1dof - p["E0"],
            disp_2dof=E_2dof - p["E0"],
        )
        rows.append(dict(
            name=nm, side=key[0], num=key[1],
            none_mm=round(c_none, 2),
            spine_rigid_mm=round(c_rig, 2),
            spine_flex_mm=round(c_flex, 2),
            old_hinge_1dof_mm=round(float(o_old.fun), 2),
            anat_hinge_1dof_mm=round(c_a1, 2),
            anat_hinge_angle_deg=round(float(np.degrees(th_a)), 1),
            pump_bucket_2dof_mm=round(float(o_2.fun), 2),
            pump_deg=round(float(np.degrees(o_2.x[0])), 1),
            bucket_deg=round(float(np.degrees(o_2.x[1])), 1),
            rotation_3dof_mm=round(float(o_3.fun), 2),
        ))

    def med(k, side=None):
        vals = [r[k] for r in rows if side is None or r["side"] == side]
        return round(float(np.median(vals)), 2)

    res = dict(
        case=case,
        spacing_mm=[round(float(x), 3) for x in sp],
        vertebrae=len(common_v),
        spine_rigid_rms_before_mm=round(float(np.sqrt(((A - B) ** 2).sum(1).mean())), 2),
        spine_rigid_rms_after_mm=round(float(np.sqrt(((A @ Rs.T + ts - B) ** 2).sum(1).mean())), 2),
        ribs=len(rows),
        global_anat_axis_deg=dict(
            azimuth_post_from_lat=round(float(np.degrees(alpha_opt)), 1),
            elevation_sup=round(float(np.degrees(beta_opt)), 1),
        ),
        median_mm=dict(
            none=med("none_mm"),
            spine_rigid=med("spine_rigid_mm"),
            spine_flex=med("spine_flex_mm"),
            old_hinge_1dof=med("old_hinge_1dof_mm"),
            anat_hinge_1dof=med("anat_hinge_1dof_mm"),
            pump_bucket_2dof=med("pump_bucket_2dof_mm"),
            rotation_3dof=med("rotation_3dof_mm"),
        ),
        by_side_median_mm={
            s: dict(
                old_hinge_1dof=med("old_hinge_1dof_mm", s),
                anat_hinge_1dof=med("anat_hinge_1dof_mm", s),
                pump_bucket_2dof=med("pump_bucket_2dof_mm", s),
                rotation_3dof=med("rotation_3dof_mm", s),
            ) for s in ("left", "right")
        },
        seconds=round(time.time() - t0, 1),
        per_rib=rows,
    )
    if out_prefix:
        json.dump(res, open(out_prefix + ".json", "w"), indent=1)
        np.savez_compressed(
            out_prefix + "_disps.npz",
            pts=np.concatenate([v["exp"] for v in rib_disps.values()]),
            disp_1dof=np.concatenate([v["disp_1dof"] for v in rib_disps.values()]),
            disp_2dof=np.concatenate([v["disp_2dof"] for v in rib_disps.values()]),
            Rs=Rs, ts=ts,
        )
    return res


if __name__ == "__main__":
    case = int(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else f"results/copd_{case:02d}_rib_kinematics"
    res = fit_case(case, out)
    print(json.dumps({k: v for k, v in res.items() if k != "per_rib"}, indent=1))
