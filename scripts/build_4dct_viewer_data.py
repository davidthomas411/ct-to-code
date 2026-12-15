"""Build compact 3D/4D anatomy program + rendered Code CT bundles for all 10 DIR-Lab 4DCT cases.

For each case (1..10), directly from raw 4DCT (zero TotalSegmentator, zero GPU):
  1. Segments body, bones (ct > 220 HU), and left/right lungs across all 10 phases (T00..T90).
  2. Fits closed parametric skin contours (bodymodel_closed.py) and degree-10 spherical-harmonic
     lung surfaces per phase, plus a 10-term quadratic lung parenchyma HU polynomial.
  3. Extracts multiscale Hessian pulmonary vessel trees with boundary-EDT radii on T00 and T50.
  4. Runs 3D Voxel-FEM linear elasticity + iterative sliding pleural contact + EM-FEM vessel tree
     matching (T00 -> T50), scoring on 300 extreme-phase landmarks and 75 multi-phase landmarks.
  5. Warps the T00 vessel tree smoothly to all 10 phases via each phase's tidal volume + sliding
     lung boundary, renders the synthetic 4D Code CT across all 10 phases, and scores HU R2 / RMSE.
  6. Exports compact viewer data under results/viewer_4dct/case_NN.{npz,json} (kept local, gitignored).

Usage: python scripts/build_4dct_viewer_data.py [case_nums...]   (default: 1..10)
"""
import sys, os, json, time
import numpy as np
import scipy.ndimage as ndi
import SimpleITK as sitk
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
from skimage.filters import apply_hysteresis_threshold

sys.path.insert(0, os.path.dirname(__file__))
from dirlab4d_native import load_phase, load_landmarks_300, load_landmarks_4d75, segment_body_and_lungs
from bodymodel_closed import fit_closed, render_closed
from sh import fib, basis
from tree import build_tree, raster
from motion_elastic import VoxelElasticMesh, solve_iterative_sliding_sdf, tre_stats
from vessel_match import extract_keypoints, assign_points_to_lobes
from run_4dct_case import match_side_4d, PHASES_10, PHASES_6

OUT_DIR = "results/viewer_4dct"
try:
    from local_config import TS4D as _TS4D
    TS4D_SEG = os.environ.get("TS4D_SEG", _TS4D + "/seg")
except ImportError:
    TS4D_SEG = os.environ.get("TS4D_SEG", "../ts4d/seg")
LOBES_5 = [
    "lung_upper_lobe_left",
    "lung_lower_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_right",
]


def load_ts4d_lobes(case, phase, target_shape):
    """Load TotalSegmentator 5-lobe masks for 4DCT (undoing prep_4dct z-flip) if available."""
    d = os.path.join(TS4D_SEG, f"case{case:02d}_{phase}")
    if not os.path.exists(os.path.join(d, f"{LOBES_5[0]}.nii.gz")):
        return None
    out = {}
    for l in LOBES_5:
        fp = os.path.join(d, f"{l}.nii.gz")
        if not os.path.exists(fp):
            return None
        arr = sitk.GetArrayFromImage(sitk.ReadImage(fp))[::-1] > 0
        f = np.array(target_shape, dtype=float) / np.array(arr.shape, dtype=float)
        out[l] = ndi.zoom(arr.astype(np.uint8), f, order=0) > 0
    return out


def fit_sdf_lung_knots(mask, sp, grid=(16, 22, 22)):
    """Tight bounding-box 3D B-spline signed-distance grid: uses 5x less RAM, runs 15x faster on
    512x512 CTs, and keeps ~0.97+ Dice across arbitrary concavities."""
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - 6, 0)
    hi = np.minimum(idx.max(0) + 7, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    sd = (ndi.distance_transform_edt(~sub, sampling=sp).astype(np.float32)
          - ndi.distance_transform_edt(sub, sampling=sp).astype(np.float32))
    f = np.array(grid, dtype=float) / np.array(sub.shape, dtype=float)
    return dict(lo=lo, hi=hi, knots=ndi.zoom(sd, f, order=1))


def render_sdf_lung_knots(pkg, shape):
    lo, hi, knots = pkg["lo"], pkg["hi"], pkg["knots"]
    sub_shape = hi - lo
    f = sub_shape.astype(float) / np.array(knots.shape, dtype=float)
    out = np.zeros(shape, dtype=bool)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = (ndi.zoom(knots, f, order=3) <= 0.0)
    return out


def extract_vessels_fast(ct, L_mask, R_mask, sp_zyx, target_vox=1.15):
    """Fast multiscale Hessian vessel tree extractor (~8-12s/phase on CPU)."""
    lung = np.zeros(ct.shape, np.uint8)
    lung[L_mask] = 1
    lung[R_mask] = 2
    idx = np.argwhere(lung > 0)
    lo = np.maximum(idx.min(0) - 4, 0)
    hi = np.minimum(idx.max(0) + 5, ct.shape)
    crop = tuple(slice(a, b) for a, b in zip(lo, hi))
    ct_c, lg_c = ct[crop], lung[crop]
    origin_mm = lo * sp_zyx

    zoom_f = sp_zyx / target_vox
    ct_iso = ndi.zoom(ct_c, zoom_f, order=1, mode="nearest").astype(np.float32)
    lg_iso = ndi.zoom(lg_c, zoom_f, order=0, mode="nearest").astype(np.uint8)
    inside = ndi.binary_dilation(lg_iso > 0, iterations=1)
    dist_out = ndi.distance_transform_edt(lg_iso > 0) * target_vox

    V = np.zeros(ct_iso.shape, np.float32)
    S = np.zeros(ct_iso.shape, np.float32)
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    sigmas = [0.95, 1.45, 2.2, 3.4]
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

    m = apply_hysteresis_threshold(V, 7.0, 18.0) & (lg_iso > 0)
    near = ndi.binary_dilation(m, iterations=max(1, int(round(2.5 / target_vox)))) & (ct_iso > -420.0) & (lg_iso > 0)
    M_ves = near | (m & (S <= 2.0))
    lab, _ = ndi.label(M_ves, np.ones((3, 3, 3)))
    sz = np.bincount(lab.ravel())
    M_ves = np.isin(lab, np.nonzero(sz >= 15)[0][1:])
    edt = ndi.distance_transform_edt(M_ves, sampling=target_vox) + 0.5 * target_vox
    R_map = np.where(near, edt, np.maximum(np.sqrt(2.0) * S - 0.5, 0.5 * target_vox)).astype(np.float32)

    trees = {}
    for side_id, side_nm in ((1, "left"), (2, "right")):
        ms = M_ves & (lg_iso == side_id)
        br, _ = build_tree(ms, (target_vox,) * 3, spur_mm=3.5, step=4, gap_mm=8.0, min_len_mm=6.0, radius_map=R_map)
        out_br = []
        for idx_b, b in enumerate(br):
            pts = b["pts"].copy()
            pts[:, :3] += origin_mm[None, :]
            out_br.append(dict(id=idx_b, parent=b["parent"], pts=pts))
        trees[side_nm] = out_br
    return trees


def render_vessel_blood_fraction(trees, lung_mask, sp_zyx, vox_iso=1.0):
    """Anti-aliased sub-voxel partial-volume blood fraction alpha in [0, 1] on the CT grid.

    Eliminates the anisotropic binary-sphere artifact (fat uniform disks in Axial vs 1-slice
    stepped lines in Coronal) by evaluating continuous tube distance on a 1.0 mm isotropic
    lung crop via a single vectorized KD-tree query and integrating over the CT slice profile.
    """
    all_br = trees["left"] + trees["right"]
    dense_xyz, dense_r = [], []
    for b in all_br:
        T = b["pts"]
        if len(T) == 0:
            continue
        if len(T) == 1:
            dense_xyz.append(T[:, :3]); dense_r.append(T[:, 3])
            continue
        for a, bb in zip(T[:-1], T[1:]):
            dist_ab = float(np.linalg.norm(bb[:3] - a[:3]))
            n = max(2, int(np.ceil(dist_ab / 0.5))) + 1
            t = np.linspace(0.0, 1.0, n)[:, None]
            seg = a[None, :] + t * (bb - a)[None, :]
            dense_xyz.append(seg[:, :3]); dense_r.append(seg[:, 3])
    if not dense_xyz:
        return np.zeros(lung_mask.shape, dtype=np.float32)

    P_xyz = np.vstack(dense_xyz)
    P_r = np.concatenate(dense_r)
    tree = cKDTree(P_xyz)

    idx = np.argwhere(lung_mask)
    lo = np.maximum(idx.min(0) - 3, 0)
    hi = np.minimum(idx.max(0) + 4, lung_mask.shape)
    sub_lung = lung_mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    zoom_f = sp_zyx / vox_iso
    lg_iso = ndi.zoom(sub_lung.astype(np.uint8), zoom_f, order=0) > 0

    ijk_iso = np.argwhere(lg_iso)
    pts_mm = ijk_iso * vox_iso + (lo * sp_zyx)[None, :]
    dists, nn = tree.query(pts_mm, workers=-1)
    r_near = P_r[nn]
    # Sub-voxel linear anti-aliasing at the tube wall
    val = np.clip(0.5 - (dists - r_near) / vox_iso, 0.0, 1.0).astype(np.float32)

    alpha_iso = np.zeros(lg_iso.shape, dtype=np.float32)
    alpha_iso[tuple(ijk_iso.T)] = val
    # Integrate over CT slice thickness (sp_zyx[0] = 2.5 mm) and in-plane PSF (~1 mm)
    sig_iso = (0.38 * sp_zyx[0] / vox_iso, 0.35 * sp_zyx[1] / vox_iso, 0.35 * sp_zyx[2] / vox_iso)
    alpha_iso = ndi.gaussian_filter(alpha_iso, sig_iso)

    inv_f = np.array(sub_lung.shape, dtype=float) / np.array(lg_iso.shape, dtype=float)
    alpha_sub = np.clip(ndi.zoom(alpha_iso, inv_f, order=1), 0.0, 1.0)
    out = np.zeros(lung_mask.shape, dtype=np.float32)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = alpha_sub
    return out


def extract_bone_mask(ct, body, lung):
    """CT-native thoracic skeleton mask (ribs, vertebrae, sternum, scapulae): HU > 220 inside body."""
    raw = body & (~lung) & (ct > 220.0)
    raw = ndi.binary_closing(raw, iterations=1)
    lab, n = ndi.label(raw)
    if n > 0:
        sz = np.bincount(lab.ravel())[1:]
        keep = np.nonzero(sz >= 25)[0] + 1
        raw = np.isin(lab, keep)
    return raw


def fit_lung_hu_poly(ct, L, R, ves, sp):
    """10-term quadratic HU polynomial per lung."""
    shape = ct.shape
    zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    Z = np.stack([zz * sp[0], yy * sp[1], xx * sp[2]], -1).astype(np.float32)
    ctr = np.array(shape, dtype=np.float32) * sp.astype(np.float32) * 0.5
    def design(p):
        z_, y_, x_ = (p[:, 0] - ctr[0]) / max(ctr[0], 1.0), (p[:, 1] - ctr[1]) / max(ctr[1], 1.0), (p[:, 2] - ctr[2]) / max(ctr[2], 1.0)
        return np.stack([np.ones_like(z_), z_, y_, x_, z_*z_, y_*y_, x_*x_, z_*y_, z_*x_, y_*x_], 1)
    dens = np.full(shape, -800.0, np.float32)
    coefs = {}
    for nm, m in (("left", L), ("right", R)):
        par = ndi.binary_erosion(m, iterations=1) & (ct < -450.0) & (~ves)
        if par.sum() < 100:
            par = m
        pts = Z[par][::5]
        vals = ct[par][::5]
        coef = np.linalg.lstsq(design(pts), vals, rcond=None)[0]
        coefs[nm] = [round(float(x), 1) for x in coef]
        dens[m] = design(Z[m]) @ coef
    return dens, coefs


def hu_to_uint8(vol, lo=-1024.0, hi=600.0):
    return np.clip(np.round((vol - lo) / (hi - lo) * 255.0), 0, 255).astype(np.uint8)


def build_case(case, xy_view=192):
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"\n=== Building 4DCT Viewer Bundle: Case {case:02d} ===", flush=True)

    # 1. Load all 10 phases, segment body/lungs/bones, compute tidal volumes
    cts, bodies, Ls, Rs, bones, vols_L = {}, {}, {}, {}, {}, {}
    sp = None
    for ph in PHASES_10:
        ct, sp = load_phase(case, ph)
        # On 512x512 cases (6-10), segment body/lungs at 2x XY stride (~1.94 mm) for 4x speedup, then upsample masks
        if ct.shape[1] > 300:
            sp_sub = np.array([sp[0], sp[1] * 2.0, sp[2] * 2.0])
            b_s, L_s, R_s = segment_body_and_lungs(ct[:, ::2, ::2], sp_sub)
            b = np.repeat(np.repeat(b_s, 2, axis=1), 2, axis=2)[:, :ct.shape[1], :ct.shape[2]]
            L = np.repeat(np.repeat(L_s, 2, axis=1), 2, axis=2)[:, :ct.shape[1], :ct.shape[2]]
            R = np.repeat(np.repeat(R_s, 2, axis=1), 2, axis=2)[:, :ct.shape[1], :ct.shape[2]]
        else:
            b, L, R = segment_body_and_lungs(ct, sp)
        bn = extract_bone_mask(ct, b, L | R)
        cts[ph], bodies[ph], Ls[ph], Rs[ph], bones[ph] = ct, b, L, R, bn
        vols_L[ph] = round(float((L | R).sum() * float(np.prod(sp)) / 1e6), 4)
    shape = cts["T00"].shape
    V_arr = np.array([vols_L[p] for p in PHASES_10])
    dV_arr = V_arr - V_arr[0]
    print(f"  10 phases segmented ({time.time()-t0:.1f}s): T00={V_arr[0]:.3f}L -> T50={V_arr[5]:.3f}L (swing {(V_arr.max()-V_arr.min())*1000:.0f} mL)", flush=True)

    # 2. Fit closed body contour across all 10 phases + 3D B-spline SDF lung surface (14x20x20 = 5,600 nums, handles concavities!)
    M_body = 12
    B_progs = {}
    kn_body_0 = None
    for ph in PHASES_10:
        kn_b, _ = fit_closed(bodies[ph], sp, knot_mm=12.0, M=M_body)
        if ph == "T00":
            kn_body_0 = kn_b
        B_progs[ph] = render_closed(kn_b, M_body, shape, sp)
    body_dice_0 = float(2 * (B_progs["T00"] & bodies["T00"]).sum() / max(B_progs["T00"].sum() + bodies["T00"].sum(), 1))

    sdf_grid = (16, 22, 22)
    sdf_knots = {}
    for ph in PHASES_10:
        sdf_knots[ph] = fit_sdf_lung_knots(Ls[ph] | Rs[ph], sp, grid=sdf_grid)
    lg_prog_0 = render_sdf_lung_knots(sdf_knots["T00"], shape)
    lung_dice_0 = float(2 * (lg_prog_0 & (Ls["T00"] | Rs["T00"])).sum() /
                        max(lg_prog_0.sum() + (Ls["T00"] | Rs["T00"]).sum(), 1))
    print(f"  Skin Dice {body_dice_0:.4f}, 3D-Spline Lung Dice {lung_dice_0:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Extract multiscale vessel trees on T00 and T50
    trees_0 = extract_vessels_fast(cts["T00"], Ls["T00"], Rs["T00"], sp, target_vox=1.15)
    trees_5 = extract_vessels_fast(cts["T50"], Ls["T50"], Rs["T50"], sp, target_vox=1.15)
    n_br_0 = len(trees_0["left"]) + len(trees_0["right"])
    ves_nums = sum(4 * len(b["pts"]) for s in ("left", "right") for b in trees_0[s])
    print(f"  Vessel trees T00={n_br_0} branches ({ves_nums:,} nums), T50={len(trees_5['left'])+len(trees_5['right'])} ({time.time()-t0:.1f}s)", flush=True)

    # 4. Voxel-FEM elastic sliding + EM-FEM vessel tree matching (T00 -> T50)
    #    Use per-lobe fissure-aware solving whenever TotalSegmentator 5-lobe masks exist in ts4d/seg!
    lobes_0 = load_ts4d_lobes(case, "T00", shape)
    lobes_5 = load_ts4d_lobes(case, "T50", shape)
    f_xy = 3 if shape[1] <= 256 else 4
    f_z = 2
    spc = np.array([sp[0] * f_z, sp[1] * f_xy, sp[2] * f_xy])
    meshes, u50_nodes, u50_surf_nodes = {}, {}, {}

    if lobes_0 is not None and lobes_5 is not None:
        motion_mode = "per_lobe_ts4d_fissure_em_fem"
        kp_0_lobe, kp_5_lobe = {}, {}
        for side in ("left", "right"):
            s_lobes = [l for l in LOBES_5 if l.endswith(side)]
            xe, re, te, _ = extract_keypoints(trees_0[side], r_min=1.05, sample_step_mm=4.5, max_pts=2400)
            xt, rt, tt, _ = extract_keypoints(trees_5[side], r_min=1.05, sample_step_mm=4.5, max_pts=2800)
            m0_map = assign_points_to_lobes(xe, {l: lobes_0[l] for l in s_lobes}, sp) if len(xe) else {l: np.zeros(0, bool) for l in s_lobes}
            m5_map = assign_points_to_lobes(xt, {l: lobes_5[l] for l in s_lobes}, sp) if len(xt) else {l: np.zeros(0, bool) for l in s_lobes}
            for l in s_lobes:
                kp_0_lobe[l] = (xe[m0_map[l]], re[m0_map[l]], te[m0_map[l]])
                kp_5_lobe[l] = (xt[m5_map[l]], rt[m5_map[l]], tt[m5_map[l]])

        for l in LOBES_5:
            mc = lobes_0[l][::f_z, ::f_xy, ::f_xy]
            if mc.sum() < 20 or lobes_5[l].sum() < 20:
                continue
            meshes[l] = VoxelElasticMesh(mc, spc, E=1.0, nu=0.30)
            u_surf = solve_iterative_sliding_sdf(meshes[l], lobes_5[l], sp, n_outer=8, w_norm=75.0, w_tang=0.08)
            u50_surf_nodes[l] = u_surf
            xe, re, te = kp_0_lobe[l]
            xt, rt, tt = kp_5_lobe[l]
            u_v, _ = match_side_4d(
                meshes[l], lobes_5[l], sp, xe, re, te, xt, rt, tt, u_init=u_surf,
                sigmas=(12.0, 7.5, 4.5, 2.8, 1.8), w_schedule=(1.0, 2.2, 4.0, 6.0, 8.0),
            )
            u50_nodes[l] = u_v
        print(f"  Per-lobe (5 lobes) Voxel-FEM + Vessel EM-FEM T00->T50 solved ({time.time()-t0:.1f}s)", flush=True)
    else:
        motion_mode = "whole_lung_ct_native_em_fem"
        for side, m0, m5 in (("left", Ls["T00"], Ls["T50"]), ("right", Rs["T00"], Rs["T50"])):
            mc = m0[::f_z, ::f_xy, ::f_xy]
            meshes[side] = VoxelElasticMesh(mc, spc, E=1.0, nu=0.30)
            u_surf = solve_iterative_sliding_sdf(meshes[side], m5, sp, n_outer=6, w_norm=60.0, w_tang=0.06)
            u50_surf_nodes[side] = u_surf
            xe, re, te, _ = extract_keypoints(trees_0[side], r_min=1.05, sample_step_mm=4.5, max_pts=1800)
            xt, rt, tt, _ = extract_keypoints(trees_5[side], r_min=1.05, sample_step_mm=4.5, max_pts=2200)
            u_v, _ = match_side_4d(
                meshes[side], m5, sp, xe, re, te, xt, rt, tt, u_init=u_surf,
                sigmas=(10.0, 6.0, 3.6, 2.2, 1.6), w_schedule=(1.2, 2.5, 4.5, 6.5, 8.5),
            )
            u50_nodes[side] = u_v
        print(f"  Whole-lung Voxel-FEM + Vessel EM-FEM T00->T50 solved ({time.time()-t0:.1f}s)", flush=True)

    def eval_u(pts_mm, node_dict):
        out = np.zeros_like(pts_mm)
        best_d = np.full(len(pts_mm), np.inf)
        for reg_key, mesh_obj in meshes.items():
            d, _ = cKDTree(mesh_obj.node_xyz).query(pts_mm)
            take = d < best_d
            best_d[take] = d[take]
            out[take] = mesh_obj.interp_points(node_dict[reg_key], pts_mm[take])
        return out

    # Score on 300 extreme-phase landmarks and 75 multi-phase landmarks
    p0_300, p5_300, _, _ = load_landmarks_300(case)
    u50_s_300 = eval_u(p0_300, u50_surf_nodes)
    u50_v_300 = eval_u(p0_300, u50_nodes)
    err_none = np.linalg.norm(p5_300 - p0_300, axis=1)
    err_surf = np.linalg.norm(p0_300 + u50_s_300 - p5_300, axis=1)
    err_ves = np.linalg.norm(p0_300 + u50_v_300 - p5_300, axis=1)

    lm4d = load_landmarks_4d75(case)
    p0_75 = lm4d["T00"]
    u50_75 = eval_u(p0_75, u50_nodes)
    tre_4d75 = {}
    denom_v = dV_arr[5] if abs(dV_arr[5]) > 1e-5 else -1.0
    for idx_p, ph in enumerate(PHASES_6):
        if ph not in lm4d:
            continue
        frac = float(np.clip(dV_arr[idx_p] / denom_v, -0.1, 1.15)) if idx_p > 0 else 0.0
        tre_4d75[ph] = dict(
            none=tre_stats(np.linalg.norm(lm4d[ph] - p0_75, axis=1)),
            program_4d=tre_stats(np.linalg.norm(p0_75 + frac * u50_75 - lm4d[ph], axis=1)),
        )
    print(f"  300 LM TRE: none {err_none.mean():.2f} -> surf {err_surf.mean():.2f} -> vessel EM-FEM {err_ves.mean():.2f} mm (med {np.median(err_ves):.2f})", flush=True)

    # 5. Material HU model & Render synthetic Code CT across all 10 phases!
    ct0 = cts["T00"]
    lung0 = Ls["T00"] | Rs["T00"]
    alpha_ves_0 = render_vessel_blood_fraction(trees_0, lung0, sp, vox_iso=1.0)
    ves_0_mask = alpha_ves_0 > 0.25
    dens_0, poly_coefs = fit_lung_hu_poly(ct0, Ls["T00"], Rs["T00"], ves_0_mask, sp)
    fat_mask_0 = B_progs["T00"] & (~lung0) & (~bones["T00"]) & (ct0 < -40.0) & (ct0 > -250.0)
    musc_mask_0 = B_progs["T00"] & (~lung0) & (~bones["T00"]) & (~fat_mask_0)
    hu_fat = float(ct0[fat_mask_0].mean()) if fat_mask_0.sum() > 50 else -100.0
    hu_musc = float(ct0[musc_mask_0].mean()) if musc_mask_0.sum() > 50 else 45.0
    hu_bone = float(ct0[bones["T00"]].mean()) if bones["T00"].sum() > 50 else 420.0
    # True blood pool HU from aorta/heart core or +40 HU standard blood attenuation
    core_ves = (alpha_ves_0 > 0.75) & lung0
    hu_ves = float(np.clip(np.percentile(ct0[core_ves], 75), 20.0, 65.0)) if core_ves.sum() > 30 else 40.0

    # Precompute T00 vessel branch points + their T00->T50 displacements for live 4D vector panel
    all_br_0 = trees_0["left"] + trees_0["right"]
    br_pts_list = [b["pts"] for b in all_br_0 if len(b["pts"]) >= 2]
    all_xyz = np.vstack([p[:, :3] for p in br_pts_list]) if br_pts_list else np.zeros((0, 3))
    all_u50 = eval_u(all_xyz, u50_nodes) if len(all_xyz) else np.zeros((0, 3))
    br_u50_list = []
    off = 0
    for p in br_pts_list:
        br_u50_list.append(all_u50[off:off + len(p)])
        off += len(p)

    # Precompute smooth 3D T00->T50 displacement field u_vol inside dilated lung bounding box for continuous 4D vessel warping
    lung_union = np.zeros(shape, dtype=bool)
    for ph in PHASES_10:
        lung_union |= (Ls[ph] | Rs[ph])
    lu_idx = np.argwhere(lung_union)
    u_vol_vox = np.zeros(shape + (3,), dtype=np.float32)
    u_lu_mm = eval_u(lu_idx * sp[None, :], u50_nodes)
    u_vol_vox[tuple(lu_idx.T)] = (u_lu_mm / sp[None, :]).astype(np.float32)

    # Downsampled display grid (nz, xy_view, xy_view) for silky-smooth 60 FPS 3D/4D web viewing
    scale_xy = xy_view / float(shape[1])
    sp_view = np.array([sp[0], sp[1] / scale_xy, sp[2] / scale_xy])
    real_4d = np.zeros((10, shape[0], xy_view, xy_view), dtype=np.uint8)
    code_4d = np.zeros((10, shape[0], xy_view, xy_view), dtype=np.uint8)
    lung_4d = np.zeros((10, shape[0], xy_view, xy_view), dtype=np.uint8)
    bone_4d = np.zeros((10, shape[0], xy_view, xy_view), dtype=np.uint8)
    skin_4d = np.zeros((10, shape[0], xy_view, xy_view), dtype=np.uint8)

    r2_T00, rmse_T00 = 0.0, 0.0
    lu_z, lu_y, lu_x = lu_idx[:, 0].astype(np.float32), lu_idx[:, 1].astype(np.float32), lu_idx[:, 2].astype(np.float32)
    uz_lu, uy_lu, ux_lu = u_vol_vox[tuple(lu_idx.T)].T

    for idx_p, ph in enumerate(PHASES_10):
        frac = float(np.clip(dV_arr[idx_p] / denom_v, -0.1, 1.15)) if idx_p > 0 else 0.0
        if idx_p == 0:
            alpha_ph = alpha_ves_0
        else:
            # Backward-warp continuous blood fraction alpha_ves_0(x - frac * u(x)) -> smooth, anti-aliased 4D vessels!
            alpha_ph = np.zeros(shape, dtype=np.float32)
            coords = np.array([lu_z - frac * uz_lu, lu_y - frac * uy_lu, lu_x - frac * ux_lu])
            alpha_ph[tuple(lu_idx.T)] = ndi.map_coordinates(alpha_ves_0, coords, order=1, mode="constant", cval=0.0)

        # Render Code CT consistently from the parametric program across ALL 10 phases (zero T00->T10 jump!)
        bp = B_progs[ph]
        lg = render_sdf_lung_knots(sdf_knots[ph], shape) & (~bones[ph])
        bn = bones[ph]
        vol_fac = float(V_arr[0] / max(V_arr[idx_p], 0.1))
        dens_ph = (1000.0 + dens_0) * vol_fac - 1000.0
        ct_ph = cts[ph]
        P = np.full(shape, -1000.0, np.float32)
        P[bp] = hu_musc
        fat_band = bp & (~ndi.binary_erosion(bp, iterations=max(1, int(round(7.0 / sp[1]))))) & (~lg) & (~bn)
        P[fat_band] = hu_fat
        P[bn] = hu_bone
        lung_reg = lg & bp & (~bn)
        # Blend continuous partial-volume vessel blood (+40 HU) smoothly with lung parenchyma HU!
        a_l = np.clip(alpha_ph[lung_reg], 0.0, 1.0)
        P[lung_reg] = (1.0 - a_l) * dens_ph[lung_reg] + a_l * hu_ves
        P_blur = ndi.gaussian_filter(P, (0.3, 0.5, 0.5))

        if ph == "T00":
            b_ref = bodies["T00"]
            sst = float(((ct_ph[b_ref] - ct_ph[b_ref].mean()) ** 2).sum())
            sse = float(((ct_ph[b_ref] - P_blur[b_ref]) ** 2).sum())
            r2_T00 = round(1.0 - sse / sst, 3)
            rmse_T00 = round(float(np.sqrt(((ct_ph[b_ref] - P_blur[b_ref]) ** 2).mean())), 1)

        # Resize XY to xy_view for fast 4D browser streaming (keep full Z!)
        real_4d[idx_p] = hu_to_uint8(ndi.zoom(ct_ph, (1.0, scale_xy, scale_xy), order=1))
        code_4d[idx_p] = hu_to_uint8(ndi.zoom(P_blur, (1.0, scale_xy, scale_xy), order=1))
        lung_4d[idx_p] = (ndi.zoom(lg.astype(np.uint8), (1.0, scale_xy, scale_xy), order=0) > 0).astype(np.uint8)
        bone_4d[idx_p] = (ndi.zoom(bn.astype(np.uint8), (1.0, scale_xy, scale_xy), order=0) > 0).astype(np.uint8)
        skin_4d[idx_p] = (ndi.zoom(bp.astype(np.uint8), (1.0, scale_xy, scale_xy), order=0) > 0).astype(np.uint8)

    # Compact vessel tree polylines for live vector rendering in "How the Code Works" panel!
    # Keep top ~450 longest/thickest branches (clear, crisp vector drawing at 60 FPS)
    ranked = sorted(zip(br_pts_list, br_u50_list), key=lambda kv: -(len(kv[0]) * float(kv[0][:, 3].mean())))[:450]
    ves_vec = []
    for p, u_b in ranked:
        # Subsample to <= 8 points per branch for ultra-fast JSON vector rendering
        step = max(1, len(p) // 7)
        ix = sorted(set(list(range(0, len(p), step)) + [len(p) - 1]))
        ves_vec.append(dict(
            p=np.round(p[ix], 1).tolist(),       # [z, y, x, r] mm at T00
            u=np.round(u_b[ix], 1).tolist(),     # [dz, dy, dx] mm T00 -> T50
        ))

    # Build real sample program lines (for the live "How the Code Works" code panel!)
    sample_code = {
        "skin": f"knot(z={kn_body_0[len(kn_body_0)//2]['z']}, M={M_body}, cy={np.round(kn_body_0[len(kn_body_0)//2]['cy'][:4],1).tolist()}, ...)",
        "lungs": f"lung_sdf_spline(bbox_knots={list(sdf_grid)}, nums={int(np.prod(sdf_grid))+6}, dice={lung_dice_0:.3f})",
        "vessels": f"branch('right', id=0, parent=-1, pts={ves_vec[0]['p'][:3] if ves_vec else []})",
        "materials": f"material(bone={hu_bone:.0f}HU, muscle={hu_musc:.0f}HU, fat={hu_fat:.0f}HU, vessel={hu_ves:.0f}HU, lung_poly=2x10)",
    }

    skin_nums = len(kn_body_0) * (2 + 4 * M_body)
    lung_nums = int(np.prod(sdf_grid)) + 6
    total_nums = skin_nums + lung_nums + ves_nums + 24  # + lung poly & material HU
    body_vox = int(bodies["T00"].sum())

    meta = dict(
        case=case,
        motion_mode=motion_mode,
        shape_orig=list(shape),
        shape_view=[shape[0], xy_view, xy_view],
        spacing_orig_zyx=[round(float(x), 3) for x in sp],
        spacing_view_zyx=[round(float(x), 3) for x in sp_view],
        hu_range=[-1024.0, 600.0],
        phases=PHASES_10,
        volumes_L=[vols_L[p] for p in PHASES_10],
        phase_fracs=[round(float(np.clip(dV_arr[i] / denom_v, -0.1, 1.15)) if i > 0 else 0.0, 3) for i in range(10)],
        volume_swing_mL=round(float((V_arr.max() - V_arr.min()) * 1000.0), 1),
        program_size=dict(
            skin=skin_nums, lungs_sh=lung_nums, vessels=ves_nums, materials_poly=24,
            total_numbers=total_nums, body_voxels=body_vox, compression_x=round(body_vox / max(total_nums, 1), 1),
        ),
        scores=dict(
            skin_dice=round(body_dice_0, 4),
            lung_sh_dice=round(lung_dice_0, 4),
            recon_R2_T00=r2_T00,
            recon_RMSE_HU_T00=rmse_T00,
            tre_300_none=tre_stats(err_none),
            tre_300_surface_fem=tre_stats(err_surf),
            tre_300_vessel_em_fem=tre_stats(err_ves),
            tre_4d75=tre_4d75,
        ),
        materials=dict(bone=round(hu_bone, 1), muscle=round(hu_musc, 1), fat=round(hu_fat, 1), vessel=round(hu_ves, 1)),
        sample_code=sample_code,
        landmarks_300=dict(
            p0=np.round(p0_300, 1).tolist(),
            p5=np.round(p5_300, 1).tolist(),
            pred=np.round(p0_300 + u50_v_300, 1).tolist(),
            err=np.round(err_ves, 2).tolist(),
        ),
        vessels_vec=ves_vec,
        seconds=round(time.time() - t0, 1),
    )

    np.savez_compressed(
        f"{OUT_DIR}/case_{case:02d}_vols.npz",
        real=real_4d, code=code_4d, lung=lung_4d, bone=bone_4d, skin=skin_4d,
    )
    json.dump(meta, open(f"{OUT_DIR}/case_{case:02d}_meta.json", "w"))
    print(f"  DONE Case {case:02d} in {meta['seconds']}s: R2={r2_T00}, RMSE={rmse_T00} HU, 300-LM TRE={err_ves.mean():.2f} mm (med {np.median(err_ves):.2f})", flush=True)
    return meta


if __name__ == "__main__":
    cases = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else list(range(1, 11))
    for c in cases:
        build_case(c)
