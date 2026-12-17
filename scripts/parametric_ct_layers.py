"""Parametric anatomy-to-CT forward rendering layers for `ct-to-code`.

Implements the five 10-fold LOCO-validated physical upgrades across DIR-Lab 4DCT:
  1. Cut-plane-aware 3D B-spline exterior skin SDF + anisotropic slice-profile skin partial volume.
  2. Extrapulmonary tracheobronchial airway tube tree + tight-bbox 3D B-spline GI gas primitives.
  3. Per-lung tight-bbox 3D B-spline SDFs ((22, 30, 20), mode='nearest') + 2.5 mm pleural/diaphragm SSP.
  4. T00 parametric Deep Muscular-Fascia subcutaneous fat thickness spline D_fat_0 (convected with sd_skin(t))
     + T00 mediastinal/visceral adipose fraction spline F_visc_0 (advected with diaphragm motion).
  5. Two-compartment thoracic skeleton (outer cortical shell + inner trabecular marrow core, excluding spinal canal)
     + hierarchical whole-lung quadratic + Empirical-Bayes 5-lobe parenchymal density model.
"""
import numpy as np
import scipy.ndimage as ndi
from scipy.special import erf
from skimage.filters import apply_hysteresis_threshold

from tree import build_tree

SKIN_GRID = (18, 24, 24)
GAS_GRID = (10, 12, 12)
PER_LUNG_GRID = (22, 30, 20)
FASCIA_GRID = (12, 16, 16)
VISC_FAT_GRID = (12, 16, 16)
FISSURE_GRID = (10, 14, 10)


def fit_single_lung_sdf(mask, sp_zyx, grid=PER_LUNG_GRID):
    """Fit tight-bbox 3D B-spline signed-distance grid (mm, negative inside lung, positive outside)."""
    if not np.any(mask):
        return None
    idx = np.argwhere(mask)
    pad = np.array([5, 8, 8], dtype=int)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    sd = (ndi.distance_transform_edt(~sub, sampling=sp_zyx).astype(np.float32)
          - ndi.distance_transform_edt(sub, sampling=sp_zyx).astype(np.float32))
    g_sh = tuple(min(g, s) for g, s in zip(grid, sub.shape))
    f = np.array(g_sh, dtype=float) / np.array(sub.shape, dtype=float)
    knots = ndi.zoom(sd, f, order=1, mode="nearest").astype(np.float32)
    return dict(lo=lo, hi=hi, knots=knots)


def eval_single_lung_sdf(pkg, shape):
    """Evaluate continuous per-lung signed distance in mm (+25 mm outside tight bbox)."""
    out = np.full(shape, 25.0, dtype=np.float32)
    if pkg is None:
        return out
    lo, hi, knots = pkg["lo"], pkg["hi"], pkg["knots"]
    sub_sh = hi - lo
    f = sub_sh.astype(float) / np.array(knots.shape, dtype=float)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = ndi.zoom(knots, f, order=3, mode="nearest").astype(np.float32)
    return out


def extract_airway_tree_extrapulm(ct, sd_skin, lung_prog_mask, sp_zyx, true_lung_mask=None):
    """Extract strictly extrapulmonary tracheobronchial tube tree outside lung masks."""
    nz, ny, nx = ct.shape
    z_lim = int(round(0.68 * nz))
    x0, x1 = int(0.30 * nx), int(0.70 * nx)
    y0, y1 = int(0.22 * ny), int(0.76 * ny)
    med_box = np.zeros(ct.shape, dtype=bool)
    med_box[:z_lim, y0:y1, x0:x1] = True

    excl_lung = lung_prog_mask if true_lung_mask is None else (lung_prog_mask | ndi.binary_dilation(true_lung_mask, iterations=1))
    cand = med_box & (sd_skin < -6.0) & (~excl_lung) & (ct < -550.0)
    lab, n = ndi.label(cand, np.ones((3, 3, 3)))
    if n == 0:
        return [], np.zeros_like(lung_prog_mask)

    vox_mL = float(np.prod(sp_zyx)) / 1000.0
    keep = []
    for cid in range(1, n + 1):
        mc = (lab == cid)
        if (mc.sum() * vox_mL >= 0.60) and np.any(ct[mc] < -780.0):
            z_min_c = int(np.nonzero(mc.any(axis=(1, 2)))[0].min())
            if z_min_c < int(0.52 * nz):
                keep.append(cid)
    if not keep:
        return [], np.zeros_like(lung_prog_mask)

    air_mask = np.isin(lab, keep)
    air_mask = ndi.binary_closing(air_mask, iterations=1) & (~excl_lung)
    air_mask = ndi.binary_fill_holes(air_mask) & (~excl_lung)

    idx = np.argwhere(air_mask)
    if len(idx) < 10:
        return [], np.zeros_like(lung_prog_mask)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, ct.shape)
    sub = air_mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    vox_iso = 1.20
    sub_iso = ndi.zoom(sub.astype(np.uint8), sp_zyx / vox_iso, order=0) > 0
    if sub_iso.sum() < 10:
        return [], air_mask
    edt_iso = (ndi.distance_transform_edt(sub_iso, sampling=vox_iso) + 0.35).astype(np.float32)
    br, _ = build_tree(sub_iso, (vox_iso,) * 3, spur_mm=3.5, step=2, gap_mm=6.0, min_len_mm=5.0, radius_map=edt_iso)
    origin_mm = lo * sp_zyx
    out_br = []
    for bid, b in enumerate(br):
        pts = b["pts"].copy()
        pts[:, :3] += origin_mm[None, :]
        pts[:, 3] = np.clip(pts[:, 3], 1.8, 13.0)
        out_br.append(dict(id=bid, parent=b["parent"], pts=pts))
    return out_br, air_mask


def fit_gi_gas_splines(ct, sd_skin, lung_prog_mask, airway_mask, sp_zyx, hu_soft_ref=42.0,
                       gas_thresh_hu=-260.0, max_boxes=5, grid=GAS_GRID, true_lung_mask=None):
    """Fit up to max_boxes tight-bbox 3D B-spline GI gas-fraction primitives."""
    depth_mm = -sd_skin
    base_lung = lung_prog_mask if true_lung_mask is None else (lung_prog_mask | true_lung_mask)
    not_lung = ~ndi.binary_dilation(base_lung, iterations=1)
    not_air = ~ndi.binary_dilation(airway_mask, iterations=1)
    cand = (depth_mm > 8.0) & not_lung & not_air & (ct < gas_thresh_hu)
    grouped = ndi.binary_closing(cand, iterations=1) & (depth_mm > 6.0) & not_lung & not_air
    lab, n = ndi.label(grouped, np.ones((3, 3, 3)))
    if n == 0:
        return []

    vox_mL = float(np.prod(sp_zyx)) / 1000.0
    comps = []
    for cid in range(1, n + 1):
        m_c = (lab == cid) & cand
        vol_mL = float(m_c.sum()) * vox_mL
        if vol_mL >= 0.45:
            comps.append((vol_mL, cid))
    comps.sort(reverse=True)

    primitives = []
    denom = max(hu_soft_ref - (-995.0), 500.0)
    for _, cid in comps[:max_boxes]:
        reg = (lab == cid)
        idx = np.argwhere(reg)
        lo = np.maximum(idx.min(0) - 1, 0)
        hi = np.minimum(idx.max(0) + 2, ct.shape)
        sub_ct = ct[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        sub_reg = reg[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        g_frac = np.where(sub_reg & (sub_ct < gas_thresh_hu + 35.0),
                          np.clip((hu_soft_ref - sub_ct) / denom, 0.0, 1.0), 0.0).astype(np.float32)
        g_sh = tuple(min(g, s) for g, s in zip(grid, g_frac.shape))
        f = np.array(g_sh, dtype=float) / np.array(g_frac.shape, dtype=float)
        knots = np.clip(ndi.zoom(g_frac, f, order=1, mode="nearest"), 0.0, 1.0).astype(np.float32)
        primitives.append(dict(lo=lo, hi=hi, knots=knots))
    return primitives


def render_gi_gas_fraction(primitives, shape):
    out = np.zeros(shape, dtype=np.float32)
    for pkg in primitives:
        lo, hi, knots = pkg["lo"], pkg["hi"], pkg["knots"]
        sub_sh = hi - lo
        f = sub_sh.astype(float) / np.array(knots.shape, dtype=float)
        rec = np.clip(ndi.zoom(knots, f, order=2, mode="nearest"), 0.0, 1.0).astype(np.float32)
        rec = np.where(rec >= 0.08, rec, 0.0)
        cur = out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = np.maximum(cur, rec)
    return out


def extract_two_compartment_bone(ct, sd_skin, sd_lung, sp_zyx, low_hu=125.0, high_hu=220.0, cortex_hu=335.0):
    """Extract outer cortical bone shell + inner trabecular marrow core (excluding <85 HU spinal canal)."""
    valid = (sd_skin < -2.5) & (sd_lung > 1.0)
    seed = apply_hysteresis_threshold(np.where(valid, ct, -1000.0), low_hu, high_hu)
    seed = ndi.binary_closing(seed, iterations=1) & valid

    pix_mm2 = float(sp_zyx[1] * sp_zyx[2])
    max_hole_px = int(round(1400.0 / max(pix_mm2, 0.2)))
    hull = seed.copy()
    for z in range(ct.shape[0]):
        s = seed[z]
        if not np.any(s):
            continue
        filled = ndi.binary_fill_holes(s)
        holes = filled & (~s)
        if not np.any(holes):
            continue
        lab_h, nh = ndi.label(holes)
        if nh == 0:
            continue
        sz_h = np.bincount(lab_h.ravel())[1:]
        for hid in np.nonzero(sz_h <= max_hole_px)[0] + 1:
            mh = (lab_h == hid)
            if float(np.median(ct[z][mh])) > 85.0:
                hull[z][mh] = True

    lab, n = ndi.label(hull, np.ones((3, 3, 3)))
    if n > 0:
        sz = np.bincount(lab.ravel())[1:]
        keep = np.nonzero(sz >= 20)[0] + 1
        hull = np.isin(lab, keep)

    cortex = hull & (ct >= cortex_hu)
    trabec = hull & (~cortex)
    return hull, cortex, trabec


def fit_t00_fascia_and_visceral_fat(ct0, sd_skin0, sd_lung0, any_bone0, aa0, ag0, sp_zyx,
                                    lean_hu_thr=-25.0, close_mm=7.0,
                                    fascia_grid=FASCIA_GRID, visc_grid=VISC_FAT_GRID,
                                    sig_fascia_mm=2.4, visc_gain=1.00, d_dermis_mm=2.8):
    """Fit T00 Deep Muscular Fascia thickness spline D_fat_0, T00 visceral fat spline F_visc_0, and OLS (hu_lean, hu_fat)."""
    gas0 = np.maximum(aa0, ag0)
    lg0 = sd_lung0 <= 0.0
    lean_raw = (sd_skin0 < -2.8) & (((ct0 > lean_hu_thr) & (gas0 < 0.15)) | lg0 | any_bone0)
    lean_clean = ndi.binary_opening(lean_raw, structure=np.ones((1, 3, 3), dtype=bool))
    vox_mL = float(np.prod(sp_zyx)) / 1000.0
    lab, n = ndi.label(lean_clean, np.ones((3, 3, 3)))
    if n > 0:
        sz = np.bincount(lab.ravel())[1:]
        keep = np.nonzero(sz * vox_mL >= 6.0)[0] + 1
        lean_clean = np.isin(lab, keep)
    lean_clean = lean_clean | lg0 | any_bone0

    r_yx = max(1, int(round(close_mm / float(sp_zyx[1]))))
    r_z = max(1, int(round(close_mm / float(sp_zyx[0]))))
    zz, yy, xx = np.ogrid[-r_z:r_z+1, -r_yx:r_yx+1, -r_yx:r_yx+1]
    ellip = ((zz * float(sp_zyx[0]))**2 + (yy * float(sp_zyx[1]))**2 + (xx * float(sp_zyx[2]))**2) <= (close_mm ** 2)
    core_closed = ndi.binary_closing(lean_clean, structure=ellip)
    core_hull = np.stack([ndi.binary_fill_holes(s) for s in core_closed], axis=0) & (sd_skin0 < -2.2)
    if not np.any(core_hull):
        core_hull = sd_skin0 < -14.0

    sd_core0 = (ndi.distance_transform_edt(~core_hull, sampling=sp_zyx).astype(np.float32)
                - ndi.distance_transform_edt(core_hull, sampling=sp_zyx).astype(np.float32))
    d_fat_raw = np.clip(sd_core0 - sd_skin0, 2.2, 85.0).astype(np.float32)
    f_fa = np.array(fascia_grid, dtype=float) / np.array(ct0.shape, dtype=float)
    knots_dfat = ndi.zoom(d_fat_raw, f_fa, order=1, mode="nearest").astype(np.float32)
    D_fat_0 = np.clip(ndi.zoom(knots_dfat, np.array(ct0.shape, float) / np.array(knots_dfat.shape, float), order=3, mode="nearest"),
                      2.2, 85.0).astype(np.float32)

    sd_fascia0 = D_fat_0 + sd_skin0
    subq_pure = (sd_skin0 < -3.2) & (sd_fascia0 > 2.0) & (~lg0) & (~any_bone0) & (gas0 < 0.05) & (ct0 < -25.0)
    hu_fat_init = float(np.median(ct0[subq_pure])) if subq_pure.sum() > 100 else -102.0
    lean_pure = (sd_fascia0 < -2.0) & (~lg0) & (~any_bone0) & (gas0 < 0.05) & (ct0 > -15.0) & (ct0 < 140.0)
    hu_lean_init = float(ct0[lean_pure].mean()) if lean_pure.sum() > 100 else 46.0

    visc_dom = (sd_fascia0 < -1.0) & (~ndi.binary_dilation(lg0, iterations=1)) & (~ndi.binary_dilation(any_bone0, iterations=1)) & (gas0 < 0.05)
    denom = max(hu_lean_init - hu_fat_init, 80.0)
    f_raw = np.where(visc_dom & (ct0 < -10.0), np.clip((hu_lean_init - ct0) / denom, 0.0, 1.0), 0.0).astype(np.float32)
    f_vi = np.array(visc_grid, dtype=float) / np.array(ct0.shape, dtype=float)
    knots_visc = np.clip(ndi.zoom(f_raw, f_vi, order=1, mode="nearest"), 0.0, 1.0).astype(np.float32)
    F_visc0 = eval_visceral_fat_phase(knots_visc, ct0.shape, dz_shift_vox=0.0)

    # Exact 2-parameter OLS projection for (hu_lean, hu_fat) on T00
    depth = -sd_skin0
    dom = (depth > 2.2) & (sd_lung0 > 2.2) & (~any_bone0) & (gas0 < 0.05) & (ct0 > -250.0) & (ct0 < 175.0)
    if dom.sum() >= 200:
        wf = 0.5 * (1.0 + erf((depth[dom] - d_dermis_mm) / 0.85))
        wc = 0.5 * (1.0 + erf((-sd_fascia0[dom]) / max(sig_fascia_mm, 0.4)))
        fv = np.clip(visc_gain * F_visc0[dom], 0.0, 1.0)
        c_lean = (0.65 * (1.0 - wf) + wf * wc * (1.0 - fv)).astype(np.float64)
        X = np.stack([c_lean, 1.0 - c_lean], axis=1)
        theta = np.linalg.lstsq(X, ct0[dom].astype(np.float64), rcond=None)[0]
        hu_lean = float(np.clip(theta[0], 15.0, 85.0))
        hu_fat = float(np.clip(theta[1], -145.0, -45.0))
    else:
        hu_lean, hu_fat = hu_lean_init, hu_fat_init

    return dict(knots_dfat=knots_dfat, D_fat_0=D_fat_0, knots_visc=knots_visc, F_visc0=F_visc0, hu_lean=hu_lean, hu_fat=hu_fat)


def eval_visceral_fat_phase(knots_visc, shape, dz_shift_vox=0.0):
    f = np.array(shape, dtype=float) / np.array(knots_visc.shape, dtype=float)
    rec = np.clip(ndi.zoom(knots_visc, f, order=2, mode="nearest"), 0.0, 1.0).astype(np.float32)
    if abs(float(dz_shift_vox)) > 0.05:
        rec = ndi.shift(rec, shift=(float(dz_shift_vox), 0.0, 0.0), order=1, mode="nearest")
    return np.clip(rec, 0.0, 1.0)


def diaphragm_z_centroid(sd_lung):
    zz = np.nonzero(sd_lung <= 0.0)[0]
    return float(np.percentile(zz, 90)) if len(zz) >= 50 else 0.0


def compute_lobe_edt_fast(lobes_list, sp_zyx):
    shape = lobes_list[0].shape
    sp2 = np.array([sp_zyx[0], sp_zyx[1] * 2.0, sp_zyx[2] * 2.0], dtype=float)
    f_up = np.array(shape, dtype=float) / np.array(lobes_list[0][:, ::2, ::2].shape, dtype=float)
    dists = []
    for i in range(5):
        m2 = lobes_list[i][:, ::2, ::2]
        if np.any(m2):
            d2 = ndi.distance_transform_edt(~m2, sampling=sp2).astype(np.float32)
            dists.append(ndi.zoom(d2, f_up, order=1, mode="nearest").astype(np.float32))
        else:
            dists.append(np.full(shape, 250.0, dtype=np.float32))
    return dists[:2], dists[2:]


def fit_hierarchical_5lobe_poly(ct0, lobes_list_0, L0, R0, ves_mask0, sp_zyx, fissure_sigma_mm=3.5):
    """Whole-lung 10-term quadratic + Empirical-Bayes regularized per-lobe 4-term linear residual (40 numbers total)."""
    shape = ct0.shape
    zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    ctr = np.array(shape, dtype=np.float32) * sp_zyx.astype(np.float32) * 0.5
    zn = ((zz * float(sp_zyx[0]) - ctr[0]) / max(ctr[0], 1.0)).astype(np.float32)
    yn = ((yy * float(sp_zyx[1]) - ctr[1]) / max(ctr[1], 1.0)).astype(np.float32)
    xn = ((xx * float(sp_zyx[2]) - ctr[2]) / max(ctr[2], 1.0)).astype(np.float32)

    def _design10(mask):
        z_, y_, x_ = zn[mask], yn[mask], xn[mask]
        return np.stack([np.ones_like(z_), z_, y_, x_, z_*z_, y_*y_, x_*x_, z_*y_, z_*x_, y_*x_], 1)

    base_coefs = {}
    for side_nm, side_m in (("L", L0), ("R", R0)):
        par_s = ndi.binary_erosion(side_m, iterations=1) & (ct0 < -450.0) & (~ves_mask0)
        if par_s.sum() < 100:
            par_s = side_m & (ct0 < -400.0)
        if par_s.sum() < 50:
            par_s = side_m
        base_coefs[side_nm] = np.linalg.lstsq(_design10(par_s)[::4], ct0[par_s][::4], rcond=None)[0].astype(np.float32)

    lobe_deltas = {}
    reg4 = np.diag([25.0, 120.0, 120.0, 120.0]).astype(np.float32)
    for lid in range(5):
        side_nm = "L" if lid < 2 else "R"
        m = lobes_list_0[lid] & (L0 if lid < 2 else R0)
        par = ndi.binary_erosion(m, iterations=1) & (ct0 < -450.0) & (~ves_mask0)
        if par.sum() < 60:
            lobe_deltas[lid] = np.zeros(4, dtype=np.float32)
            continue
        X10 = _design10(par)[::3]
        X4 = X10[:, :4]
        res_y = ct0[par][::3] - (X10 @ base_coefs[side_nm])
        lobe_deltas[lid] = np.linalg.solve(X4.T @ X4 + reg4, X4.T @ res_y).astype(np.float32)

    dists_L, dists_R = compute_lobe_edt_fast(lobes_list_0, sp_zyx)
    wL0 = 0.5 * (1.0 + erf((dists_L[1] - dists_L[0]) / max(fissure_sigma_mm, 0.5))).astype(np.float32)
    dR = np.stack(dists_R, axis=0)
    dR_shift = dR - dR.min(axis=0, keepdims=True)
    wR = np.exp(-np.minimum(dR_shift, 40.0) / max(0.75 * fissure_sigma_mm, 0.5)).astype(np.float32)
    wR /= np.maximum(wR.sum(axis=0, keepdims=True), 1e-6)
    return dict(base_coefs=base_coefs, lobe_deltas=lobe_deltas, norm_coords=(zn, yn, xn), wL0=wL0, wR=wR)


def fit_fissure_sheets_t00(lobes_list_0, L0, R0, sp_zyx, grid=FISSURE_GRID):
    """Fit 3 smooth level-set fissure surfaces (L oblique, R oblique, R horizontal) inside per-lung bboxes."""
    def _bbox(m):
        idx = np.argwhere(m)
        if len(idx) == 0:
            return np.zeros(3, int), np.array(m.shape, int)
        pad = np.array([8, 10, 10], dtype=int)
        return np.maximum(idx.min(0) - pad, 0), np.minimum(idx.max(0) + pad + 1, m.shape)

    def _sd_box(m, lo, hi):
        sub = m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        if not np.any(sub):
            return np.full(sub.shape, 250.0, dtype=np.float32)
        if np.all(sub):
            return np.full(sub.shape, -250.0, dtype=np.float32)
        return (ndi.distance_transform_edt(~sub, sampling=sp_zyx).astype(np.float32)
                - ndi.distance_transform_edt(sub, sampling=sp_zyx).astype(np.float32))

    def _to_knots(psi_sub):
        g_sh = tuple(min(g, s) for g, s in zip(grid, psi_sub.shape))
        f = np.array(g_sh, dtype=float) / np.array(psi_sub.shape, dtype=float)
        return ndi.zoom(psi_sub, f, order=1, mode="nearest").astype(np.float32)

    L_lo, L_hi = _bbox(L0)
    sd_lul = _sd_box(lobes_list_0[0], L_lo, L_hi)
    sd_lll = _sd_box(lobes_list_0[1], L_lo, L_hi)
    psi_L_obl = 0.5 * (sd_lul - sd_lll)

    R_lo, R_hi = _bbox(R0)
    sd_rsup = _sd_box(lobes_list_0[2] | lobes_list_0[3], R_lo, R_hi)
    sd_rll = _sd_box(lobes_list_0[4], R_lo, R_hi)
    psi_R_obl = 0.5 * (sd_rsup - sd_rll)

    sd_rul = _sd_box(lobes_list_0[2], R_lo, R_hi)
    sd_rml = _sd_box(lobes_list_0[3], R_lo, R_hi)
    psi_R_hor = 0.5 * (sd_rul - sd_rml)

    return dict(
        L_lo=L_lo, L_hi=L_hi, R_lo=R_lo, R_hi=R_hi,
        knots_L_obl=_to_knots(psi_L_obl),
        knots_R_obl=_to_knots(psi_R_obl),
        knots_R_hor=_to_knots(psi_R_hor),
    )


def eval_fissures_and_5lobes_phase(fiss_pkg, sd_L, sd_R, sp_zyx, u50_grid_zyx_mm=None, frac=0.0, cort_mask=None):
    """Evaluate convected 3 fissure fields, sharp 5-lobe masks/weights, and sub-voxel pleural sheet kernels."""
    shape = sd_L.shape

    def _eval_knots(knots, lo, hi):
        sub_sh = hi - lo
        f = sub_sh.astype(float) / np.array(knots.shape, dtype=float)
        box = ndi.zoom(knots, f, order=3, mode="nearest").astype(np.float32)
        # Replicate box border values smoothly outside tight bbox
        zz = np.clip(np.arange(shape[0]) - lo[0], 0, sub_sh[0] - 1)
        yy = np.clip(np.arange(shape[1]) - lo[1], 0, sub_sh[1] - 1)
        xx = np.clip(np.arange(shape[2]) - lo[2], 0, sub_sh[2] - 1)
        return box[np.ix_(zz, yy, xx)]

    psi_L_obl = _eval_knots(fiss_pkg["knots_L_obl"], fiss_pkg["L_lo"], fiss_pkg["L_hi"])
    psi_R_obl = _eval_knots(fiss_pkg["knots_R_obl"], fiss_pkg["R_lo"], fiss_pkg["R_hi"])
    psi_R_hor = _eval_knots(fiss_pkg["knots_R_hor"], fiss_pkg["R_lo"], fiss_pkg["R_hi"])

    # 2-step semi-Lagrangian backward lookup along U_50(x) inside lungs: psi(x, t) = psi_0(x - frac * u_50)
    if u50_grid_zyx_mm is not None and abs(float(frac)) > 1e-3:
        lung_band = (sd_L < 8.0) | (sd_R < 8.0)
        zyx = np.argwhere(lung_band)
        if len(zyx) > 0:
            ug_sh = np.array(u50_grid_zyx_mm.shape[1:], dtype=np.float32)
            full_sh = np.array(shape, dtype=np.float32)
            # u50_grid spans full image from index 0 to full_sh-1 uniformly
            scale_u = (ug_sh - 1.0) / np.maximum(full_sh - 1.0, 1.0)
            inv_sp = (1.0 / np.asarray(sp_zyx, dtype=np.float32))
            p_cur = zyx.astype(np.float32)

            def _sample_u(pts_idx):
                c_u = (pts_idx * scale_u[None, :]).T
                return np.stack([
                    ndi.map_coordinates(u50_grid_zyx_mm[k], c_u, order=1, mode="nearest")
                    for k in range(3)
                ], axis=1)

            u1 = _sample_u(p_cur)
            p_mid = p_cur - float(frac) * u1 * inv_sp[None, :]
            u2 = _sample_u(p_mid)
            p_back = (p_cur - 0.5 * float(frac) * (u1 + u2) * inv_sp[None, :]).T

            sel_L = sd_L[lung_band] <= sd_R[lung_band]
            sel_R = ~sel_L
            if np.any(sel_L):
                psi_L_obl[zyx[sel_L, 0], zyx[sel_L, 1], zyx[sel_L, 2]] = ndi.map_coordinates(
                    psi_L_obl, p_back[:, sel_L], order=1, mode="nearest"
                )
            if np.any(sel_R):
                pR = p_back[:, sel_R]
                zyx_R = zyx[sel_R]
                psi_R_obl[zyx_R[:, 0], zyx_R[:, 1], zyx_R[:, 2]] = ndi.map_coordinates(psi_R_obl, pR, order=1, mode="nearest")
                psi_R_hor[zyx_R[:, 0], zyx_R[:, 1], zyx_R[:, 2]] = ndi.map_coordinates(psi_R_hor, pR, order=1, mode="nearest")

    # 5-lobe uint8 label map (1=LUL, 2=LLL, 3=RUL, 4=RML, 5=RLL)
    in_L = (sd_L <= sd_R) & (sd_L <= -0.10)
    in_R = (sd_R < sd_L) & (sd_R <= -0.10)
    if cort_mask is not None:
        in_L &= (~cort_mask)
        in_R &= (~cort_mask)
    lobe_labels = np.zeros(shape, dtype=np.uint8)
    lobe_labels[in_L & (psi_L_obl <= 0.0)] = 1
    lobe_labels[in_L & (psi_L_obl > 0.0)] = 2
    lobe_labels[in_R & (psi_R_obl > 0.0)] = 5
    lobe_labels[in_R & (psi_R_obl <= 0.0) & (psi_R_hor <= 0.0)] = 3
    lobe_labels[in_R & (psi_R_obl <= 0.0) & (psi_R_hor > 0.0)] = 4

    # Sharp (1.2 mm) phase-accurate 5-lobe weights for parenchymal density evaluation
    wL0_ph = 0.5 * (1.0 - erf(psi_L_obl / 1.2)).astype(np.float32)
    w_rll = 0.5 * (1.0 + erf(psi_R_obl / 1.2)).astype(np.float32)
    w_rul_given_sup = 0.5 * (1.0 - erf(psi_R_hor / 1.2)).astype(np.float32)
    wR_ph = np.stack([
        (1.0 - w_rll) * w_rul_given_sup,
        (1.0 - w_rll) * (1.0 - w_rul_given_sup),
        w_rll,
    ], axis=0).astype(np.float32)

    # Orientation-aware sub-voxel visceral pleural fissure kernels (mm^-1)
    sd_min = np.minimum(sd_L, sd_R)
    w_in = np.clip((-sd_min - 1.5) / 2.5, 0.0, 1.0).astype(np.float32)
    sz_mm = float(sp_zyx[0])

    def _fiss_kernel(psi, mask_side, gate=None):
        ker = np.zeros(shape, dtype=np.float32)
        cand = mask_side & (np.abs(psi) < 5.5) & (w_in > 0.02)
        if not np.any(cand):
            return ker
        idx = np.argwhere(cand)
        lo = np.maximum(idx.min(0) - 2, 0)
        hi = np.minimum(idx.max(0) + 3, shape)
        sub_p = psi[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        gz, gy, gx = np.gradient(sub_p, float(sp_zyx[0]), float(sp_zyx[1]), float(sp_zyx[2]))
        gnorm = np.maximum(np.sqrt(gz * gz + gy * gy + gx * gx), 0.65)
        psi_hat = sub_p / gnorm
        nz_f = np.abs(gz) / gnorm
        sig_f = np.sqrt(0.85 ** 2 + (0.36 * sz_mm * nz_f) ** 2)
        k_sub = (w_in[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] / (np.sqrt(2.0 * np.pi) * sig_f)) * np.exp(
            -0.5 * (psi_hat / sig_f) ** 2
        )
        if gate is not None:
            k_sub *= gate[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        sub_cand = np.abs(psi_hat) < 4.0
        ker[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = np.where(sub_cand, k_sub, 0.0).astype(np.float32)
        return ker

    K_L_obl = _fiss_kernel(psi_L_obl, sd_L <= sd_R)
    K_R_obl = _fiss_kernel(psi_R_obl, sd_R < sd_L)
    gate_hor = (0.5 * (1.0 - erf(psi_R_obl / 1.4))).astype(np.float32)
    K_R_hor = _fiss_kernel(psi_R_hor, sd_R < sd_L, gate=gate_hor)

    return dict(
        lobe_labels=lobe_labels,
        wL0_ph=wL0_ph,
        wR_ph=wR_ph,
        kernels=(K_L_obl, K_R_obl, K_R_hor),
        psi=(psi_L_obl, psi_R_obl, psi_R_hor),
    )


def fit_fissure_pleura_thickness_t00(ct0, dens_par0, hu_lean, kernels_0, sd_lung0, alpha_ves0):
    """Empirical-Bayes fit of effective visceral pleural thickness t_f in [0.32, 0.78] mm per fissure on T00."""
    t_prior = 0.44
    t_fiss = np.full(3, t_prior, dtype=np.float32)
    valid_base = (sd_lung0 < -4.0) & (alpha_ves0 < 0.04) & (ct0 < -350.0)
    diff_hu = (float(hu_lean) - dens_par0).astype(np.float64)
    resid = (ct0 - dens_par0).astype(np.float64)
    for fi in range(3):
        Kf = kernels_0[fi]
        m = valid_base & (Kf > 0.04)
        if int(m.sum()) < 25:
            continue
        x = Kf[m].astype(np.float64) * diff_hu[m]
        y = resid[m]
        sxx = float(np.sum(x * x))
        lam = 0.30 * sxx + 1e4
        t_est = (float(np.sum(x * y)) + lam * t_prior) / max(sxx + lam, 1e-6)
        t_fiss[fi] = float(np.clip(t_est, 0.32, 0.78))
    return t_fiss


def eval_hierarchical_5lobe_phase(pkg5, sd_L, sd_R, lobe_vol_ratios=None, dz_shift_vox=0.0, band_mm=8.0,
                                  wL0_override=None, wR_override=None):
    zn, yn, xn = pkg5["norm_coords"]
    base_coefs, lobe_deltas = pkg5["base_coefs"], pkg5["lobe_deltas"]
    wL0 = wL0_override if wL0_override is not None else pkg5["wL0"]
    wR = wR_override if wR_override is not None else pkg5["wR"]
    r5 = [1.0] * 5 if lobe_vol_ratios is None else [float(np.clip(x, 0.55, 1.45)) for x in lobe_vol_ratios]

    if wL0_override is None and wR_override is None and abs(float(dz_shift_vox)) > 0.1:
        wL0 = ndi.shift(wL0, (float(dz_shift_vox) * 0.60, 0.0, 0.0), order=1, mode="nearest")
        wR = np.stack([ndi.shift(wR[k], (float(dz_shift_vox) * 0.60, 0.0, 0.0), order=1, mode="nearest") for k in range(3)], 0)
        wR = np.clip(wR, 0.0, 1.0)
        wR /= np.maximum(wR.sum(axis=0, keepdims=True), 1e-6)

    dens = np.full(sd_L.shape, -800.0, dtype=np.float32)
    m_L = (sd_L <= sd_R) & (sd_L < band_mm)
    if np.any(m_L):
        z_, y_, x_ = zn[m_L], yn[m_L], xn[m_L]
        X10 = np.stack([np.ones_like(z_), z_, y_, x_, z_*z_, y_*y_, x_*x_, z_*y_, z_*x_, y_*x_], 1)
        bL = np.clip(X10 @ base_coefs["L"], -985.0, -380.0)
        d0 = np.clip(bL + np.clip(X10[:, :4] @ lobe_deltas[0], -85.0, 85.0), -985.0, -380.0)
        d1 = np.clip(bL + np.clip(X10[:, :4] @ lobe_deltas[1], -85.0, 85.0), -985.0, -380.0)
        wl = np.clip(wL0[m_L], 0.0, 1.0)
        dens[m_L] = np.clip(wl * ((1000.0 + d0) * r5[0] - 1000.0) + (1.0 - wl) * ((1000.0 + d1) * r5[1] - 1000.0), -995.0, -350.0)

    m_R = (sd_R < sd_L) & (sd_R < band_mm)
    if np.any(m_R):
        z_, y_, x_ = zn[m_R], yn[m_R], xn[m_R]
        X10 = np.stack([np.ones_like(z_), z_, y_, x_, z_*z_, y_*y_, x_*x_, z_*y_, z_*x_, y_*x_], 1)
        bR = np.clip(X10 @ base_coefs["R"], -985.0, -380.0)
        d2 = np.clip(bR + np.clip(X10[:, :4] @ lobe_deltas[2], -85.0, 85.0), -985.0, -380.0)
        d3 = np.clip(bR + np.clip(X10[:, :4] @ lobe_deltas[3], -85.0, 85.0), -985.0, -380.0)
        d4 = np.clip(bR + np.clip(X10[:, :4] @ lobe_deltas[4], -85.0, 85.0), -985.0, -380.0)
        p2, p3, p4 = (1000.0 + d2) * r5[2] - 1000.0, (1000.0 + d3) * r5[3] - 1000.0, (1000.0 + d4) * r5[4] - 1000.0
        dens[m_R] = np.clip(wR[0][m_R] * p2 + wR[1][m_R] * p3 + wR[2][m_R] * p4, -995.0, -350.0)
    return dens


def render_parametric_ct(
    sd_skin, dsd_skin_dz, sd_lung, dsd_lung_dz,
    dens_lung_ext, alpha_ves, hu_ves, alpha_airway, alpha_gi_gas,
    hu_lean, hu_fat, sp_zyx,
    cortex_mask, trabec_mask, hu_cortex, hu_trabec,
    D_fat_0, F_visc,
    sig_fascia_mm=2.4, visc_gain=1.00,
    sig_pl_xy=1.15, kz_pl=0.38, delta_pl_mm=-0.10,
    sigma_skin_xy=1.20, d_dermis_mm=2.8,
    alpha_fissure=None,
):
    """Composite all parametric anatomy primitives with anisotropic scanner SSP/PSF partial volume."""
    depth_mm = -sd_skin
    alpha_body = np.where(depth_mm >= 7.5, 1.0, 0.0).astype(np.float32)
    sk_band = np.abs(depth_mm) < 7.5
    if np.any(sk_band):
        sig_sk_b = np.sqrt(sigma_skin_xy ** 2 + (0.36 * float(sp_zyx[0]) * dsd_skin_dz[sk_band]) ** 2)
        alpha_body[sk_band] = (0.5 * (1.0 + erf(depth_mm[sk_band] / (np.sqrt(2.0) * np.maximum(sig_sk_b, 0.25))))).astype(np.float32)

    hu_dermis = 0.65 * hu_lean + 0.35 * hu_fat
    w_fat_in = np.where(depth_mm >= d_dermis_mm + 4.5, 1.0, 0.0).astype(np.float32)
    dm_band = np.abs(depth_mm - d_dermis_mm) < 4.5
    if np.any(dm_band):
        w_fat_in[dm_band] = (0.5 * (1.0 + erf((depth_mm[dm_band] - d_dermis_mm) / 0.85))).astype(np.float32)

    sd_fascia = D_fat_0 + sd_skin
    lim_fa = 4.2 * max(sig_fascia_mm, 0.4)
    w_core_in = np.where(-sd_fascia >= lim_fa, 1.0, 0.0).astype(np.float32)
    fa_band = np.abs(sd_fascia) < lim_fa
    if np.any(fa_band):
        w_core_in[fa_band] = (0.5 * (1.0 + erf((-sd_fascia[fa_band]) / max(sig_fascia_mm, 0.4)))).astype(np.float32)

    fv = np.clip(visc_gain * F_visc, 0.0, 1.0)
    hu_core = (1.0 - fv) * hu_lean + fv * hu_fat
    P_extra = (hu_dermis + w_fat_in * (hu_fat - hu_dermis) + w_core_in * (hu_core - hu_fat)).astype(np.float32)

    any_bone = cortex_mask | trabec_mask
    if alpha_gi_gas is not None:
        ag = np.clip(alpha_gi_gas, 0.0, 1.0) * (~any_bone)
        P_extra = (1.0 - ag) * P_extra + ag * (-995.0)

    P_extra[trabec_mask] = hu_trabec
    P_extra[cortex_mask] = hu_cortex
    P_extra = ndi.gaussian_filter(P_extra, (0.20, 0.45, 0.45))

    if alpha_airway is not None:
        aa = np.clip(alpha_airway, 0.0, 1.0) * ((depth_mm > 3.0) & (~any_bone))
        P_extra = (1.0 - aa) * P_extra + aa * (-995.0)

    a_v = np.clip(alpha_ves, 0.0, 1.0)
    if alpha_fissure is not None:
        a_f = np.clip(alpha_fissure, 0.0, 0.42)
        par_fiss = (1.0 - a_f) * dens_lung_ext + a_f * hu_lean
    else:
        par_fiss = dens_lung_ext
    P_lung = (1.0 - a_v) * par_fiss + a_v * hu_ves

    alpha_lung = np.where(-sd_lung + delta_pl_mm >= 7.5, 1.0, 0.0).astype(np.float32)
    pl_band = np.abs(-sd_lung + delta_pl_mm) < 7.5
    if np.any(pl_band):
        sig_pl_b = np.sqrt(sig_pl_xy ** 2 + (kz_pl * float(sp_zyx[0]) * dsd_lung_dz[pl_band]) ** 2)
        alpha_lung[pl_band] = (0.5 * (1.0 + erf((-sd_lung[pl_band] + delta_pl_mm) / (np.sqrt(2.0) * np.maximum(sig_pl_b, 0.20))))).astype(np.float32)

    alpha_lung = np.where(any_bone, 0.0, alpha_lung)
    if alpha_airway is not None:
        alpha_lung = np.where(alpha_airway > 0.35, 0.0, alpha_lung)

    P_int = (1.0 - alpha_lung) * P_extra + alpha_lung * P_lung
    return (-1000.0 + alpha_body * (P_int + 1000.0)).astype(np.float32)
