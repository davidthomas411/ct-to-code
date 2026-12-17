"""Longitudinal Repeat-4DCT CT Code Evaluation on TCIA 4D-Lung (14 patients, 76 sessions: 14 baseline + 62 repeat).

Tests three linked clinical/scientific capabilities using frozen DIR-Lab LOCO hyperparameters
(zero per-session tuning; zero Inhale tumor contours seen by motion models):
  1. Whole-body + Parametric GTV CT Code Fidelity across 76 independent non-DIR-Lab scans
     (Exhale 50% fitted Body R2, Held-Out Inhale 0% Body R2, 3D GTV Dice, and 360-deg Tumor-Isocenter WEPL).
  2. Does Stiff-Inclusion + Chest-Wall/Mediastinal Tethering FEM explain real NSCLC tumor motion
     better than Passive Lung-Surface TPS-ICP?
     - Contrasts Free intraparenchymal tumors vs Chest-Wall/Mediastinal tethered tumors (f_attach)
       on Exhale->Inhale excursion, Held-Out Inhale GTV Dice, and 10-phase 3D ITV Dice.
  3. Longitudinal Week-0 -> Week-k Adaptive Radiotherapy WEPL Drift (across 59 repeat sessions
     with GTV): Frozen Week-0 Plan (bony-aligned) vs 0 mGy External-Skin Update vs Adaptive Week-k CT Code.

Usage:
  python -u scripts/repeat_4dct_ct_code_eval.py [OUT_PNG] [WORKERS]
"""
import os, sys, re, glob, json, time, gc
for _ev in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "1")
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import scipy.ndimage as ndi
from scipy.special import erf
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
import pydicom
from skimage.draw import polygon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dirlab4d_native import segment_body_and_lungs
from build_4dct_viewer_data import (
    resize_xy, extract_bone_mask, fit_skin_sdf_knots, eval_skin_sdf_mm,
    extract_vessels_fast, render_vessels_subslice, fit_lung_hu_poly, fit_branch_lumen_hu_ridge,
)
from parametric_ct_layers import (
    SKIN_GRID, PER_LUNG_GRID,
    fit_single_lung_sdf, eval_single_lung_sdf,
    extract_airway_tree_extrapulm, fit_gi_gas_splines, render_gi_gas_fraction,
    extract_two_compartment_bone, fit_t00_fascia_and_visceral_fat,
    eval_visceral_fat_phase, diaphragm_z_centroid,
    fit_hierarchical_5lobe_poly, eval_hierarchical_5lobe_phase,
    render_parametric_ct,
)
from motion_elastic import VoxelElasticMesh, signed_distance_field, solve_iterative_sliding_sdf
from validate_clinical_4dct import hu_to_rsp, compute_wepl_360

BASE_4DLUNG = r"D:\Thomas-lab\data\4dlung\baseline"
REP_4DLUNG = r"D:\Thomas-lab\data\4dlung\repeat"
SKIN_CACHE_BASE = r"d:\Thomas-lab\ct-to-code\results\skin_volume_4dlung"
SKIN_CACHE_REP = r"d:\Thomas-lab\ct-to-code\results\skin_volume_4dlung_repeat"

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE_DIR = os.path.join(ROOT_DIR, "results", "repeat_4dlung_cache")
OUT_JSON = os.path.join(ROOT_DIR, "results", "repeat_4dct_ct_code_eval.json")


def _list_session_series(sdir):
    """Map phase bin 0..9 -> CT folder using single DICOM header per CT_* subfolder."""
    ph_map = {}
    study_date, acq_time = "", ""
    for sd in sorted(glob.glob(os.path.join(sdir, "CT_*"))):
        dcms = sorted(glob.glob(os.path.join(sd, "*.dcm")))
        if not dcms:
            continue
        ds = pydicom.dcmread(dcms[0], stop_before_pixels=True)
        desc = str(ds.get("SeriesDescription", ""))
        m = re.search(r"([0-9.]+)%", desc)
        if not m:
            continue
        pct = float(m.group(1))
        k = int(round(pct / 10.0)) % 10
        if not study_date:
            study_date = str(ds.get("StudyDate", ""))
            acq_time = str(ds.get("AcquisitionTime", ds.get("SeriesTime", "")))
        ph_map[k] = dict(dir=sd, pct=pct, desc=desc, uid=str(ds.get("SeriesInstanceUID", "")))
    return ph_map, study_date, acq_time


def _read_ct_series(ct_dir, need_full=False):
    """Read DICOM CT series -> superior-first (z=0 superior) array aligned identically to LPS[::-1]."""
    dcms = glob.glob(os.path.join(ct_dir, "*.dcm"))
    recs = []
    for f in dcms:
        ds = pydicom.dcmread(f)
        z = float(ds.ImagePositionPatient[2])
        recs.append((z, ds))
    # Descending Z -> slice 0 is SUPERIOR
    recs.sort(key=lambda t: -t[0])
    ds0 = recs[0][1]
    iop = [float(x) for x in ds0.ImageOrientationPatient]
    assert abs(abs(iop[0]) - 1.0) < 0.05 and abs(abs(iop[4]) - 1.0) < 0.05, f"Unsupported IOP: {iop}"
    z_desc = np.array([r[0] for r in recs], dtype=np.float64)
    dz = float(np.median(np.abs(np.diff(z_desc)))) if len(z_desc) > 1 else float(ds0.get("SliceThickness", 3.0))
    ps = [float(x) for x in ds0.PixelSpacing]
    dy, dx = ps[0], ps[1]

    ny, nx = int(ds0.Rows), int(ds0.Columns)
    vol = np.empty((len(recs), ny, nx), dtype=np.float32)
    for idx_s, (_, ds) in enumerate(recs):
        sl = float(ds.get("RescaleSlope", 1.0))
        it = float(ds.get("RescaleIntercept", 0.0))
        arr = ds.pixel_array.astype(np.float32) * sl + it
        if iop[4] < 0:
            arr = arr[::-1, :]
        if iop[0] < 0:
            arr = arr[:, ::-1]
        vol[idx_s] = arr
    vol = np.clip(vol, -1024.0, 3000.0)
    ipp0 = [float(x) for x in ds0.ImagePositionPatient]
    x0 = ipp0[0] if iop[0] > 0 else (ipp0[0] - (nx - 1) * dx)
    y0 = ipp0[1] if iop[4] > 0 else (ipp0[1] - (ny - 1) * dy)
    sp_full = np.array([dz, dy, dx], dtype=np.float64)

    if nx > 300 and ny > 300:
        ct_v = resize_xy(vol, nx // 2, is_mask=False).astype(np.float32)
        sp_v = np.array([dz, dy * 2.0, dx * 2.0], dtype=np.float64)
    else:
        ct_v = vol.copy()
        sp_v = sp_full.copy()
    return ct_v, sp_v, (vol if need_full else None), sp_full, z_desc, y0, x0, (len(recs), ny, nx)


def _read_rtstruct_tumors(sdir, z_desc, y0, x0, sp_full, full_shape, ph_map):
    """Rasterize 10-phase Tumor contours onto full grid + compute exact 512->256 masks & centroids."""
    dz, dy, dx = float(sp_full[0]), float(sp_full[1]), float(sp_full[2])
    nz, ny, nx = full_shape
    vox_ml = float(np.prod(sp_full)) / 1000.0
    masks_full = {}
    for rt_dir in sorted(glob.glob(os.path.join(sdir, "RTSTRUCT_*"))):
        rfiles = glob.glob(os.path.join(rt_dir, "*.dcm"))
        if not rfiles:
            continue
        ds = pydicom.dcmread(rfiles[0])
        names = {int(r.ROINumber): str(r.ROIName) for r in getattr(ds, "StructureSetROISequence", [])}
        roi_contours = {int(r.ReferencedROINumber): getattr(r, "ContourSequence", [])
                        for r in getattr(ds, "ROIContourSequence", [])}
        for num, name in names.items():
            m = re.search(r"_c(\d+)$", name)
            base = re.sub(r"_c\d+$", "", name)
            if not m or base != "Tumor":
                continue
            ph_pct = int(m.group(1))
            k_bin = int(round(ph_pct / 10.0)) % 10
            if k_bin in masks_full or k_bin not in ph_map:
                continue
            mask = np.zeros(full_shape, dtype=bool)
            for c in roi_contours.get(num, []):
                pts = np.array(c.ContourData, dtype=np.float64).reshape(-1, 3)
                if len(pts) < 3:
                    continue
                zc = float(pts[:, 2].mean())
                k_sl = int(np.argmin(np.abs(z_desc - zc)))
                if abs(float(z_desc[k_sl]) - zc) > 0.5 * dz + 1e-2:
                    continue
                rr, cc = polygon((pts[:, 1] - y0) / dy, (pts[:, 0] - x0) / dx, shape=(ny, nx))
                layer = np.zeros((ny, nx), dtype=bool)
                layer[rr, cc] = True
                mask[k_sl] ^= layer
            if mask.any():
                masks_full[k_bin] = mask

    stats = {}
    itv_full = np.zeros(full_shape, dtype=bool)
    masks_v = {}
    for k_bin, mf in masks_full.items():
        itv_full |= mf
        ijk = np.argwhere(mf)
        cen_zyx_mm = ijk.mean(0) * sp_full
        stats[k_bin] = dict(cen_zyx_mm=cen_zyx_mm, vol_ml=float(mf.sum() * vox_ml))
        if nx > 300 and ny > 300:
            mv = resize_xy(mf, nx // 2, is_mask=True)
            if not mv.any() and mf.any():
                mv = mf.reshape(nz, ny // 2, 2, nx // 2, 2).any(axis=(2, 4))
            masks_v[k_bin] = mv
        else:
            masks_v[k_bin] = mf
    itv_v = None
    if itv_full.any():
        itv_v = resize_xy(itv_full, nx // 2, is_mask=True) if nx > 300 else itv_full
        if not itv_v.any():
            itv_v = itv_full.reshape(nz, ny // 2, 2, nx // 2, 2).any(axis=(2, 4))
    return masks_v, itv_v, stats, masks_full


def verify_alignment_114():
    """Verify fast pydicom/polygon reader matches SimpleITK reference (56747 vox, -29.82 HU) on 114 baseline 50%."""
    sdir = sorted(glob.glob(os.path.join(BASE_4DLUNG, "114_*", "*")))[0]
    ph_map, _, _ = _list_session_series(sdir)
    _, _, ct_full, sp_full, z_desc, y0, x0, full_sh = _read_ct_series(ph_map[5]["dir"], need_full=True)
    _, _, _, masks_full = _read_rtstruct_tumors(sdir, z_desc, y0, x0, sp_full, full_sh, ph_map)
    m50 = masks_full[5]
    nv = int(m50.sum())
    hu = float(ct_full[m50].mean())
    print(f"[Alignment Check 114_base_50%] shape={full_sh}, sp={np.round(sp_full, 4)}, tumor_vox={nv}, mean_HU={hu:.2f}", flush=True)
    assert abs(nv - 56747) <= 50, f"Unexpected tumor voxel count on 114_base_50%: {nv}"
    assert abs(hu - (-29.82)) <= 2.5, f"Unexpected tumor mean HU on 114_base_50%: {hu:.2f}"


def _solve_tps_hemithorax(mc, target_mask, sp_c, sp_v, lam_end=1e4):
    """Passive non-physical TPS-ICP from Exhale mask boundary to Inhale lung boundary."""
    pts_n = np.argwhere(mc).astype(np.float64) * sp_c[None, :]
    bnd_e = mc & ~ndi.binary_erosion(mc)
    xb = np.argwhere(bnd_e).astype(np.float64) * sp_c[None, :]
    xs = xb[::max(1, int(np.ceil(len(xb) / 600)))]
    bnd_i = target_mask & ~ndi.binary_erosion(target_mask)
    T = np.argwhere(bnd_i).astype(np.float64) * sp_v[None, :]
    T = T[::max(1, len(T) // 25000)]
    tree = cKDTree(T)
    shift = np.argwhere(target_mask).mean(0) * sp_v - np.argwhere(mc).mean(0) * sp_c
    y = xs + shift
    D = None
    for lam in np.geomspace(1e6, lam_end, 12):
        dist, j = tree.query(y)
        keep = dist < 3.0 * max(float(np.median(dist)), 0.8)
        if keep.sum() < 12:
            keep = np.ones(len(dist), dtype=bool)
        D = RBFInterpolator(xs[keep], (T[j] - xs)[keep], kernel="thin_plate_spline", degree=1, smoothing=float(lam))
        y = xs + D(xs)
    return D


def _solve_tethered_fem(mc, gtv_e, cort_e, target_mask, sp_c, sp_v, bone_tether_mm=5.5, gtv_E=8.0, nu=0.35):
    """Sliding Stiff-GTV (E_gtv = 8x E_lung) Voxel-FEM: returns (mesh, u_free, u_bone_tethered)."""
    gtv_c = gtv_e[::2, ::3, ::3]
    es = np.where(gtv_c[mc], float(gtv_E), 1.0).astype(np.float64)
    mesh = VoxelElasticMesh(mc, sp_c, E=1.0, nu=nu, elem_scale=es)
    b_ids = mesh.bdry_ids
    xb = mesh.node_xyz[b_ids]

    # Stationary bony chest-wall / vertebral cortex anchor mask (Exhale only; never clamps soft diaphragm!)
    d_bone = ndi.distance_transform_edt(~cort_e, sampling=sp_v) if cort_e.any() else np.full(gtv_e.shape, 999.0, dtype=np.float32)
    gtv_dil = ndi.binary_dilation(gtv_e, iterations=1)
    c_b = np.stack([xb[:, 0] / float(sp_v[0]), xb[:, 1] / float(sp_v[1]), xb[:, 2] / float(sp_v[2])], axis=0)
    on_gtv = ndi.map_coordinates(gtv_dil.astype(np.float32), c_b, order=0, mode="nearest") > 0.5
    near_bone = ndi.map_coordinates(d_bone, c_b, order=1, mode="nearest") <= bone_tether_mm
    is_teth = on_gtv & near_bone

    sd, gr = signed_distance_field(target_mask, sp_v)
    scale = mesh.K_diag_scale
    wn = 80.0 * scale
    wt = 0.08 * scale
    wteth = 140.0 * scale
    I3 = np.eye(3)[None, :, :]
    sh = np.array(target_mask.shape, dtype=np.float64)
    c_e = mesh.node_xyz.mean(0)
    c_i = np.argwhere(target_mask).mean(0) * sp_v

    def _run_solve(teth_mask):
        u = np.zeros((mesh.nn, 3), dtype=np.float64)
        u[:] = c_i - c_e
        for _ in range(8):
            xq = xb + u[b_ids]
            ci = np.clip((xq / sp_v[None, :]).T, 0.0, (sh - 1.0)[:, None])
            s_v = ndi.map_coordinates(sd, ci, order=1, mode="nearest")
            # signed_distance_field returns gr of shape (Z, Y, X, 3) -> index gr[..., ax]!
            n_i = np.stack([ndi.map_coordinates(gr[..., ax], ci, order=1, mode="nearest") for ax in range(3)], axis=1)
            n_i = n_i / np.maximum(np.linalg.norm(n_i, axis=1, keepdims=True), 1e-6)
            nnT = n_i[:, :, None] * n_i[:, None, :]
            Pblk = wn * nnT + wt * (I3 - nnT)
            gn = (n_i * u[b_ids]).sum(1) - s_v
            rhs_b = wn * gn[:, None] * n_i + wt * (u[b_ids] - (n_i * u[b_ids]).sum(1, keepdims=True) * n_i)
            if teth_mask is not None and np.any(teth_mask):
                Pblk[teth_mask] = wteth * I3
                rhs_b[teth_mask] = 0.0
            rhs = np.zeros((mesh.nn, 3), dtype=np.float64)
            rhs[b_ids] = rhs_b
            u, _ = mesh.solve(b_ids, Pblk, rhs.ravel(), x0=u.ravel())
        return u

    u_free = _run_solve(None)
    u_teth = _run_solve(is_teth) if np.any(is_teth) else u_free.copy()
    return mesh, u_free, u_teth


def _read_ct_geom(ct_dir):
    """Read DICOM header geometry (zero pixel arrays) for fast RTSTRUCT coordinate mapping."""
    dcms = glob.glob(os.path.join(ct_dir, "*.dcm"))
    recs = [(float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]), f) for f in dcms]
    recs.sort(key=lambda t: -t[0])
    ds0 = pydicom.dcmread(recs[0][1], stop_before_pixels=True)
    iop = [float(x) for x in ds0.ImageOrientationPatient]
    z_desc = np.array([r[0] for r in recs], dtype=np.float64)
    dz = float(np.median(np.abs(np.diff(z_desc)))) if len(z_desc) > 1 else float(ds0.get("SliceThickness", 3.0))
    dy, dx = [float(x) for x in ds0.PixelSpacing]
    ny, nx = int(ds0.Rows), int(ds0.Columns)
    ipp0 = [float(x) for x in ds0.ImagePositionPatient]
    x0 = ipp0[0] if iop[0] > 0 else (ipp0[0] - (nx - 1) * dx)
    y0 = ipp0[1] if iop[4] > 0 else (ipp0[1] - (ny - 1) * dy)
    return np.array([dz, dy, dx], dtype=np.float64), z_desc, y0, x0, (len(recs), ny, nx)


def _advect_field_vol(vol, u_grid_zyx_mm, shape, sp_v, frac=1.0, order=1, mode="nearest"):
    """Semi-Lagrangian backward warp along u_grid (3, gz, gy, gx) on image shape."""
    if abs(float(frac)) < 1e-4:
        return vol
    gz, gy, gx = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32), indexing="ij",
    )
    ug_sh = np.array(u_grid_zyx_mm.shape[1:], dtype=np.float32)
    full_sh = np.array(shape, dtype=np.float32)
    sc = (ug_sh - 1.0) / np.maximum(full_sh - 1.0, 1.0)
    cu = np.stack([gz * sc[0], gy * sc[1], gx * sc[2]], axis=0)
    u0 = np.stack([ndi.map_coordinates(u_grid_zyx_mm[a], cu, order=1, mode="nearest") for a in range(3)], axis=0)
    pz = gz - float(frac) * u0[0] / float(sp_v[0])
    py = gy - float(frac) * u0[1] / float(sp_v[1])
    px = gx - float(frac) * u0[2] / float(sp_v[2])
    return ndi.map_coordinates(vol.astype(np.float32), np.stack([pz, py, px], 0), order=order, mode=mode).astype(np.float32)


def _deform_trees(trees, mesh, u_nodes, scale=1.0):
    if mesh is None:
        return trees
    out = {}
    for side_nm, brs in trees.items():
        lst = []
        for b in brs:
            pts = b["pts"].copy()
            if len(pts) > 0:
                pts[:, :3] += scale * mesh.interp_points(u_nodes, pts[:, :3])
            lst.append(dict(id=b["id"], parent=b["parent"], pts=pts, lobe=b.get("lobe", 0)))
        out[side_nm] = lst
    return out


def _geo_lobes(L_m, R_m):
    sh = L_m.shape
    zz = np.arange(sh[0])[:, None, None]
    zm = int(round(0.48 * sh[0]))
    zr1, zr2 = int(round(0.40 * sh[0])), int(round(0.60 * sh[0]))
    return [L_m & (zz < zm), L_m & (zz >= zm), R_m & (zz < zr1), R_m & (zz >= zr1) & (zz < zr2), R_m & (zz >= zr2)]


def _body_r2_rmse(ct_real, ct_code, body_mask, gtv_mask=None):
    # Exclude peripheral CT circular FOV padding where real scan stops (<= -980 inside skin edge near corners)
    valid = body_mask & (ct_real > -1010.0)
    y_t = ct_real[valid].astype(np.float64)
    y_p = ct_code[valid].astype(np.float64)
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - y_t.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1.0)
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    gtv_rmse = None
    if gtv_mask is not None and gtv_mask.any():
        gtv_rmse = float(np.sqrt(np.mean((ct_real[gtv_mask].astype(np.float64) - ct_code[gtv_mask].astype(np.float64)) ** 2)))
    return r2, rmse, gtv_rmse


def _dice(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    if sa == 0 and sb == 0:
        return 1.0
    return float(2.0 * int((a & b).sum()) / max(sa + sb, 1))


def _load_phase_vol_curve(pid, sid, role, ph_map, exh_k, inh_k, lung_union_e):
    """Return normalized 10-phase curve phi[0..9] (0 at exhale, 1 at inhale) from cache or fast 2x-Z/4x-XY probe."""
    V = np.zeros(10, dtype=np.float64)
    prefix = os.path.join(SKIN_CACHE_BASE, f"feat_{pid}_") if role == "baseline" else os.path.join(SKIN_CACHE_REP, f"feat_{sid}_")
    if all(os.path.exists(f"{prefix}{k}.npz") for k in range(10)):
        for k in range(10):
            with np.load(f"{prefix}{k}.npz") as z:
                V[k] = float(z["vol_lung_L"]) + float(z["vol_lung_R"])
    else:
        env_sub = ndi.binary_dilation(lung_union_e[::2, ::2, ::2], iterations=2)
        for k in range(10):
            dcms = glob.glob(os.path.join(ph_map[k]["dir"], "*.dcm"))
            hdrs = []
            for f in dcms:
                ds_h = pydicom.dcmread(f, stop_before_pixels=True)
                hdrs.append((float(ds_h.ImagePositionPatient[2]), f))
            hdrs.sort(key=lambda t: -t[0])
            sel_files = [f for _, f in hdrs[::2]][:env_sub.shape[0]]
            cnt = 0
            for iz, fp in enumerate(sel_files):
                ds = pydicom.dcmread(fp)
                sl = float(ds.get("RescaleSlope", 1.0))
                it = float(ds.get("RescaleIntercept", 0.0))
                iop = [float(x) for x in ds.ImageOrientationPatient]
                arr = ds.pixel_array[::4, ::4].astype(np.float32) * sl + it
                if iop[4] < 0:
                    arr = arr[::-1, :]
                if iop[0] < 0:
                    arr = arr[:, ::-1]
                sh_y, sh_x = min(arr.shape[0], env_sub.shape[1]), min(arr.shape[1], env_sub.shape[2])
                cnt += int(((arr[:sh_y, :sh_x] < -350.0) & env_sub[iz, :sh_y, :sh_x]).sum())
            V[k] = float(cnt)
    denom = V[inh_k] - V[exh_k]
    if abs(denom) < 1e-4:
        return np.array([0.5 * (1.0 + np.cos(np.pi * k / 5.0)) for k in range(10)], dtype=np.float64)
    return np.clip((V - V[exh_k]) / denom, -0.1, 1.15)


def run_one_session(task):
    pid, sid, role, sdir, study_date, acq_time, ph_map = task
    t0 = time.time()
    cache_json = os.path.join(CACHE_DIR, f"{sid}.json")
    cache_snap = os.path.join(CACHE_DIR, f"{sid}_snap.npz")
    exh_k, inh_k = 5, 0
    update_motion = ("--update-motion" in sys.argv) or (os.environ.get("UPDATE_MOTION_ONLY") == "1")
    if (not update_motion) and os.environ.get("RERUN_REP") != "1" and os.path.exists(cache_json) and os.path.exists(cache_snap):
        with open(cache_json, "r") as fh:
            return json.load(fh)
    if update_motion and os.path.exists(cache_json) and os.path.exists(cache_snap):
        with open(cache_json, "r") as fh:
            out = json.load(fh)
        if not out.get("has_tumor"):
            return out
        with np.load(cache_snap) as sn:
            ct_e = sn["ct_e"].astype(np.float32)
            ct_i = sn["ct_i"].astype(np.float32)
            code_e = sn["code_e"].astype(np.float16)
            code_i = sn["code_i"].astype(np.float16)
            b_e = sn["b_e"].astype(np.uint8)
            cort_e = sn["cort_e"] > 0
            lung_e_snap = sn["lung_e"].astype(np.uint8)
            M_tum_e = sn["gtv_e"] > 0
            M_tum_i = sn["gtv_i"] > 0
            sp_v = sn["sp_v"].astype(np.float64)
        sh_v = ct_e.shape
        _, L_e, R_e = segment_body_and_lungs(ct_e, sp_v)
        _, L_i, R_i = segment_body_and_lungs(ct_i, sp_v)
        sp_full, z_desc, y0, x0, full_sh = _read_ct_geom(ph_map[exh_k]["dir"])
        _, itv_v, tstats, _ = _read_rtstruct_tumors(sdir, z_desc, y0, x0, sp_full, full_sh, ph_map)
        fz, fxy = 2, 3
        sp_c = np.array([sp_v[0] * fz, sp_v[1] * fxy, sp_v[2] * fxy], dtype=np.float64)
        cen_e_mm = np.array(out["tumor"]["cen_e_mm"], dtype=np.float64)
        cen_i_mm = np.array(out["tumor"]["cen_i_mm"], dtype=np.float64)
        true_u_mm = cen_i_mm - cen_e_mm
        dL = abs(float(cen_e_mm[2]) - float(np.argwhere(L_e)[:, 2].mean() * sp_v[2]))
        dR = abs(float(cen_e_mm[2]) - float(np.argwhere(R_e)[:, 2].mean() * sp_v[2]))
        tum_side = "left" if dL <= dR else "right"
        lung_hem_e, lung_hem_i = (L_e, L_i) if tum_side == "left" else (R_e, R_i)
        lung_con_e, lung_con_i = (R_e, R_i) if tum_side == "left" else (L_e, L_i)

        ext_dom_e = ~(L_e | R_e | M_tum_e)
        d_ext_vol = ndi.distance_transform_edt(~ext_dom_e, sampling=sp_v)
        d_bone_vol = ndi.distance_transform_edt(~cort_e, sampling=sp_v) if cort_e.any() else np.full(sh_v, 999.0, dtype=np.float32)
        bnd_gtv = M_tum_e & (~ndi.binary_erosion(M_tum_e))
        if not bnd_gtv.any():
            bnd_gtv = M_tum_e
        f_attach = float((d_ext_vol[bnd_gtv] <= 3.5).mean())
        f_bone_attach = float((d_bone_vol[bnd_gtv] <= 6.0).mean())

        mc_hem = (lung_hem_e | M_tum_e)[::fz, ::fxy, ::fxy]
        D_tps = _solve_tps_hemithorax(mc_hem, lung_hem_i, sp_c, sp_v, lam_end=1e4)
        mesh_hem, u_free_hem, u_teth_hem = _solve_tethered_fem(mc_hem, M_tum_e, cort_e, lung_hem_i, sp_c, sp_v, bone_tether_mm=5.5, gtv_E=8.0, nu=0.35)

        pts_gtv_mm = np.argwhere(M_tum_e)[::2].astype(np.float64) * sp_v[None, :]
        pred_tps_cen = D_tps(pts_gtv_mm).mean(0)
        pred_free_cen = mesh_hem.interp_points(u_free_hem, pts_gtv_mm).mean(0)
        pred_fem_cen = mesh_hem.interp_points(u_teth_hem, pts_gtv_mm).mean(0)

        u_full_c = np.zeros(L_e[::fz, ::fxy, ::fxy].shape + (3,), dtype=np.float32)
        cov_c = np.zeros(L_e[::fz, ::fxy, ::fxy].shape, dtype=bool)
        ijk_h = np.argwhere(mc_hem)
        u_full_c[tuple(ijk_h.T)] = mesh_hem.interp_points(u_teth_hem, ijk_h * sp_c).astype(np.float32)
        cov_c |= mc_hem
        mc_con = lung_con_e[::fz, ::fxy, ::fxy]
        if mc_con.sum() >= 20 and lung_con_i.sum() >= 20:
            mesh_con = VoxelElasticMesh(mc_con, sp_c, E=1.0, nu=0.35)
            u_con = solve_iterative_sliding_sdf(mesh_con, lung_con_i, sp_v, n_outer=6, w_norm=70.0, w_tang=0.06)
            ijk_c = np.argwhere(mc_con)
            u_full_c[tuple(ijk_c.T)] = mesh_con.interp_points(u_con, ijk_c * sp_c).astype(np.float32)
            cov_c |= mc_con
        idx_nn = ndi.distance_transform_edt(~cov_c, return_indices=True, return_distances=False)
        u_grid_zyx = np.ascontiguousarray(u_full_c[tuple(idx_nn)].transpose(3, 0, 1, 2))

        pkg_gtv = fit_single_lung_sdf(M_tum_e, sp_v, grid=(10, 12, 12))
        sd_gtv_e = eval_single_lung_sdf(pkg_gtv, sh_v)
        sd_gtv_i_pred = _advect_field_vol(sd_gtv_e, u_grid_zyx, sh_v, sp_v, frac=1.0, order=1)
        gtv_dice_i_fem = _dice(sd_gtv_i_pred <= 0.0, M_tum_i)

        phi_10 = _load_phase_vol_curve(pid, sid, role, ph_map, exh_k, inh_k, L_e | R_e)
        itv_pred = np.zeros(sh_v, dtype=bool)
        for k in range(10):
            sk = float(phi_10[k])
            if abs(sk) < 0.02:
                itv_pred |= (sd_gtv_e <= 0.0)
            else:
                itv_pred |= (_advect_field_vol(sd_gtv_e, u_grid_zyx, sh_v, sp_v, frac=sk, order=1) <= 0.0)
        itv_dice_fem = _dice(itv_pred, itv_v) if itv_v is not None else out["tumor"].get("itv_dice_fem")

        out["tumor"].update(dict(
            f_attach=round(f_attach, 3),
            f_bone_attach=round(f_bone_attach, 3),
            pred_tps_3d_err_mm=round(float(np.linalg.norm(pred_tps_cen - true_u_mm)), 2),
            pred_fem_free_3d_err_mm=round(float(np.linalg.norm(pred_free_cen - true_u_mm)), 2),
            pred_fem_3d_err_mm=round(float(np.linalg.norm(pred_fem_cen - true_u_mm)), 2),
            pred_tps_si_err_mm=round(abs(float(pred_tps_cen[0] - true_u_mm[0])), 2),
            pred_fem_free_si_err_mm=round(abs(float(pred_free_cen[0] - true_u_mm[0])), 2),
            pred_fem_si_err_mm=round(abs(float(pred_fem_cen[0] - true_u_mm[0])), 2),
            pred_tps_abs_si_mm=round(abs(float(pred_tps_cen[0])), 2),
            pred_fem_free_abs_si_mm=round(abs(float(pred_free_cen[0])), 2),
            pred_fem_abs_si_mm=round(abs(float(pred_fem_cen[0])), 2),
            gtv_dice_i_fem=round(gtv_dice_i_fem, 4),
            itv_dice_fem=round(itv_dice_fem, 4) if itv_dice_fem is not None else None,
        ))
        np.savez_compressed(
            cache_snap + ".tmp.npz",
            ct_e=ct_e.astype(np.float16), code_e=code_e, ct_i=ct_i.astype(np.float16), code_i=code_i,
            b_e=b_e, cort_e=cort_e.astype(np.uint8), lung_e=lung_e_snap,
            gtv_e=M_tum_e.astype(np.uint8), gtv_i=M_tum_i.astype(np.uint8),
            gtv_i_pred=(sd_gtv_i_pred <= 0.0).astype(np.uint8),
            u_grid=u_grid_zyx.astype(np.float16), sp_v=sp_v.astype(np.float32),
        )
        os.replace(cache_snap + ".tmp.npz", cache_snap)
        with open(cache_json + ".tmp", "w") as fh:
            json.dump(out, fh, indent=2)
        os.replace(cache_json + ".tmp", cache_json)
        gc.collect()
        return out
    ct_e, sp_v, _, sp_full, z_desc, y0, x0, full_sh = _read_ct_series(ph_map[exh_k]["dir"], need_full=False)
    ct_i, _, _, _, _, _, _, _ = _read_ct_series(ph_map[inh_k]["dir"], need_full=False)
    sh_v = ct_e.shape

    masks_v, itv_v, tstats, _ = _read_rtstruct_tumors(sdir, z_desc, y0, x0, sp_full, full_sh, ph_map)
    has_tum = (exh_k in masks_v) and (inh_k in masks_v) and len(tstats) >= 2

    b_e, L_e, R_e = segment_body_and_lungs(ct_e, sp_v)
    b_i, L_i, R_i = segment_body_and_lungs(ct_i, sp_v)
    vox_ml_v = float(np.prod(sp_v)) / 1000.0
    lung_vol_e_ml = float((L_e | R_e).sum() * vox_ml_v)
    lung_vol_i_ml = float((L_i | R_i).sum() * vox_ml_v)

    # Fit CT Code primitives on Exhale (50%) + external boundary on Inhale (0%)
    sk_e = fit_skin_sdf_knots(b_e, sp_v, SKIN_GRID)
    sk_i = fit_skin_sdf_knots(b_i, sp_v, SKIN_GRID)
    sd_skin_e = eval_skin_sdf_mm(sk_e, sh_v)
    sd_skin_i = eval_skin_sdf_mm(sk_i, sh_v)

    pkg_Le, pkg_Re = fit_single_lung_sdf(L_e, sp_v, PER_LUNG_GRID), fit_single_lung_sdf(R_e, sp_v, PER_LUNG_GRID)
    pkg_Li, pkg_Ri = fit_single_lung_sdf(L_i, sp_v, PER_LUNG_GRID), fit_single_lung_sdf(R_i, sp_v, PER_LUNG_GRID)
    sd_Le, sd_Re = eval_single_lung_sdf(pkg_Le, sh_v), eval_single_lung_sdf(pkg_Re, sh_v)
    sd_Li, sd_Ri = eval_single_lung_sdf(pkg_Li, sh_v), eval_single_lung_sdf(pkg_Ri, sh_v)
    sd_lung_e = np.minimum(sd_Le, sd_Re)
    sd_lung_i = np.minimum(sd_Li, sd_Ri)
    lg_prog_e, lg_prog_i = sd_lung_e <= 0.0, sd_lung_i <= 0.0

    # Extract pulmonary vessel trees & physical lumen HU on Exhale only
    trees_e = extract_vessels_fast(ct_e, L_e, R_e, sp_v, target_vox=1.60)
    alpha_e0, _ = render_vessels_subslice(trees_e, L_e | R_e, sp_v, br_hu=None, nz_sub=2, sigma_xy_mm=0.58)
    dens_init_e, _ = fit_lung_hu_poly(ct_e, L_e, R_e, alpha_e0 > 0.08, sp_v)
    br_hu_e, _ = fit_branch_lumen_hu_ridge(ct_e, dens_init_e, trees_e, alpha_e0, sp_v, prior_weight=0.30)
    alpha_ves_e, hu_ves_e = render_vessels_subslice(trees_e, lg_prog_e, sp_v, br_hu=br_hu_e, nz_sub=2, sigma_xy_mm=0.58)

    # 2-compartment skeleton, airways, GI gas, deep muscular fascia & visceral fat
    hull_e, cort_e, trab_e = extract_two_compartment_bone(ct_e, sd_skin_e, sd_lung_e, sp_v)
    hull_i, cort_i, trab_i = extract_two_compartment_bone(ct_i, sd_skin_i, sd_lung_i, sp_v)
    hu_cort = float(ct_e[cort_e].mean()) if cort_e.sum() > 30 else 520.0
    hu_trab = float(ct_e[trab_e].mean()) if trab_e.sum() > 30 else 195.0

    ab_e, am_e = extract_airway_tree_extrapulm(ct_e, sd_skin_e, lg_prog_e, sp_v, true_lung_mask=(L_e | R_e))
    aa_e = render_vessels_subslice(ab_e, b_e & (~(lg_prog_e | L_e | R_e)), sp_v, br_hu=None, nz_sub=3, sigma_xy_mm=0.90)[0] if ab_e else np.zeros(sh_v, np.float32)
    gi_e = fit_gi_gas_splines(ct_e, sd_skin_e, lg_prog_e, am_e, sp_v, true_lung_mask=(L_e | R_e))
    ag_e = render_gi_gas_fraction(gi_e, sh_v) if gi_e else np.zeros(sh_v, np.float32)

    # Exclude GTV from fascia / parenchymal fitting if present
    M_tum_e = masks_v[exh_k] if has_tum else np.zeros(sh_v, dtype=bool)
    M_tum_i = masks_v[inh_k] if has_tum else np.zeros(sh_v, dtype=bool)
    fascia_pkg = fit_t00_fascia_and_visceral_fat(ct_e, sd_skin_e, sd_lung_e, hull_e | M_tum_e, aa_e, ag_e, sp_v)
    hu_musc, hu_fat = fascia_pkg["hu_lean"], fascia_pkg["hu_fat"]

    lobes_e = _geo_lobes(L_e, R_e)
    pkg5 = fit_hierarchical_5lobe_poly(ct_e, lobes_e, L_e & (~M_tum_e), R_e & (~M_tum_e), (alpha_ves_e > 0.08) | M_tum_e, sp_v)
    dens_e = eval_hierarchical_5lobe_phase(pkg5, sd_Le, sd_Re, lobe_vol_ratios=[1.0] * 5, band_mm=8.0)

    dsd_sk_e = np.gradient(sd_skin_e, float(sp_v[0]), axis=0) / np.maximum(np.sqrt(sum(g * g for g in np.gradient(sd_skin_e, *sp_v))), 0.35)
    dsd_lg_e = np.gradient(sd_lung_e, float(sp_v[0]), axis=0) / np.maximum(np.sqrt(sum(g * g for g in np.gradient(sd_lung_e, *sp_v))), 0.35)
    code_base_e = render_parametric_ct(
        sd_skin_e, dsd_sk_e, sd_lung_e, dsd_lg_e,
        dens_e, alpha_ves_e, hu_ves_e, aa_e, ag_e, hu_musc, hu_fat, sp_v,
        cort_e, trab_e, hu_cort, hu_trab, fascia_pkg["D_fat_0"], fascia_pkg["F_visc0"],
    )

    # Fit Parametric Tumor / GTV Primitive on Exhale only
    zz, yy, xx = np.mgrid[0:sh_v[0], 0:sh_v[1], 0:sh_v[2]]
    ctr = np.array(sh_v, dtype=np.float32) * sp_v.astype(np.float32) * 0.5
    zn = ((zz * float(sp_v[0]) - ctr[0]) / max(ctr[0], 1.0)).astype(np.float32)
    yn = ((yy * float(sp_v[1]) - ctr[1]) / max(ctr[1], 1.0)).astype(np.float32)
    xn = ((xx * float(sp_v[2]) - ctr[2]) / max(ctr[2], 1.0)).astype(np.float32)

    sd_gtv_e = np.full(sh_v, 50.0, dtype=np.float32)
    hu_gtv_vol = np.full(sh_v, hu_musc, dtype=np.float32)
    if has_tum and M_tum_e.sum() >= 10:
        pkg_gtv = fit_single_lung_sdf(M_tum_e, sp_v, grid=(10, 12, 12))
        sd_gtv_e = eval_single_lung_sdf(pkg_gtv, sh_v)
        g_fit = (ndi.binary_erosion(M_tum_e, iterations=1) if ndi.binary_erosion(M_tum_e).sum() >= 15 else M_tum_e) & (~cort_e)
        if g_fit.sum() >= 8:
            Xg = np.stack([np.ones(g_fit.sum()), zn[g_fit], yn[g_fit], xn[g_fit]], axis=1).astype(np.float64)
            yg = ct_e[g_fit].astype(np.float64)
            coef_g = np.linalg.solve(Xg.T @ Xg + np.diag([1.0, 20.0, 20.0, 20.0]), Xg.T @ yg)
            hu_gtv_vol = np.clip(coef_g[0] + coef_g[1] * zn + coef_g[2] * yn + coef_g[3] * xn, -250.0, 160.0).astype(np.float32)
        alpha_gtv_e = np.clip(0.5 * (1.0 + erf(-sd_gtv_e / (np.sqrt(2.0) * 1.15))), 0.0, 1.0).astype(np.float32) * (~cort_e) * (b_e.astype(np.float32))
        code_e = (1.0 - alpha_gtv_e) * code_base_e + alpha_gtv_e * hu_gtv_vol
    else:
        code_e = code_base_e

    r2_e, rmse_e, gtv_rmse_e = _body_r2_rmse(ct_e, code_e, b_e, M_tum_e if has_tum else None)
    gtv_dice_e = _dice(sd_gtv_e <= 0.0, M_tum_e) if has_tum else None

    # Solve Exhale -> Inhale motion for ipsilateral tumor hemithorax + contralateral lung
    fz, fxy = 2, 3
    sp_c = np.array([sp_v[0] * fz, sp_v[1] * fxy, sp_v[2] * fxy], dtype=np.float64)

    # Full-image coarse displacement field for Held-Out Inhale CT Code rendering
    u_full_c = np.zeros(L_e[::fz, ::fxy, ::fxy].shape + (3,), dtype=np.float32)
    cov_c = np.zeros(L_e[::fz, ::fxy, ::fxy].shape, dtype=bool)

    tum_metrics = {}
    if has_tum:
        cen_e_mm = tstats[exh_k]["cen_zyx_mm"]
        cen_i_mm = tstats[inh_k]["cen_zyx_mm"]
        true_u_mm = cen_i_mm - cen_e_mm
        dL = abs(float(cen_e_mm[2]) - float(np.argwhere(L_e)[:, 2].mean() * sp_v[2]))
        dR = abs(float(cen_e_mm[2]) - float(np.argwhere(R_e)[:, 2].mean() * sp_v[2]))
        tum_side = "left" if dL <= dR else "right"
        contra_side = "right" if tum_side == "left" else "left"
        lung_hem_e = L_e if tum_side == "left" else R_e
        lung_hem_i = L_i if tum_side == "left" else R_i
        lung_con_e = R_e if tum_side == "left" else L_e
        lung_con_i = R_i if tum_side == "left" else L_i

        # Measure Exhale chest-wall / mediastinal soft-tissue proximity & bony rib/spine attachment fraction
        ext_dom_e = ~(L_e | R_e | M_tum_e)
        d_ext_vol = ndi.distance_transform_edt(~ext_dom_e, sampling=sp_v)
        d_bone_vol = ndi.distance_transform_edt(~cort_e, sampling=sp_v) if cort_e.any() else np.full(sh_v, 999.0, dtype=np.float32)
        bnd_gtv = M_tum_e & (~ndi.binary_erosion(M_tum_e))
        if not bnd_gtv.any():
            bnd_gtv = M_tum_e
        f_attach = float((d_ext_vol[bnd_gtv] <= 3.5).mean())
        f_bone_attach = float((d_bone_vol[bnd_gtv] <= 6.0).mean())

        mc_hem = (lung_hem_e | M_tum_e)[::fz, ::fxy, ::fxy]
        D_tps = _solve_tps_hemithorax(mc_hem, lung_hem_i, sp_c, sp_v, lam_end=1e4)
        mesh_hem, u_free_hem, u_fem_hem = _solve_tethered_fem(mc_hem, M_tum_e, cort_e, lung_hem_i, sp_c, sp_v, bone_tether_mm=5.5, gtv_E=8.0, nu=0.35)

        pts_gtv_mm = np.argwhere(M_tum_e)[::2].astype(np.float64) * sp_v[None, :]
        u_tps_gtv = D_tps(pts_gtv_mm)
        u_free_gtv = mesh_hem.interp_points(u_free_hem, pts_gtv_mm)
        u_fem_gtv = mesh_hem.interp_points(u_fem_hem, pts_gtv_mm)
        pred_tps_cen = u_tps_gtv.mean(0)
        pred_free_cen = u_free_gtv.mean(0)
        pred_fem_cen = u_fem_gtv.mean(0)

        # Populate full displacement grid for Held-Out Inhale CT Code advection
        ijk_h = np.argwhere(mc_hem)
        u_full_c[tuple(ijk_h.T)] = mesh_hem.interp_points(u_fem_hem, ijk_h * sp_c).astype(np.float32)
        cov_c |= mc_hem

        mc_con = lung_con_e[::fz, ::fxy, ::fxy]
        if mc_con.sum() >= 20 and lung_con_i.sum() >= 20:
            mesh_con = VoxelElasticMesh(mc_con, sp_c, E=1.0, nu=0.35)
            u_con = solve_iterative_sliding_sdf(mesh_con, lung_con_i, sp_v, n_outer=6, w_norm=70.0, w_tang=0.06)
            ijk_c = np.argwhere(mc_con)
            u_full_c[tuple(ijk_c.T)] = mesh_con.interp_points(u_con, ijk_c * sp_c).astype(np.float32)
            cov_c |= mc_con
        else:
            mesh_con, u_con = None, None
    else:
        tum_side = None
        mesh_hem, u_fem_hem, mesh_con, u_con = None, None, None, None
        for side_nm, me_s, mi_s in (("left", L_e, L_i), ("right", R_e, R_i)):
            mc = me_s[::fz, ::fxy, ::fxy]
            if mc.sum() >= 20 and mi_s.sum() >= 20:
                ms = VoxelElasticMesh(mc, sp_c, E=1.0, nu=0.35)
                us = solve_iterative_sliding_sdf(ms, mi_s, sp_v, n_outer=6, w_norm=70.0, w_tang=0.06)
                ijk_s = np.argwhere(mc)
                u_full_c[tuple(ijk_s.T)] = ms.interp_points(us, ijk_s * sp_c).astype(np.float32)
                cov_c |= mc

    # Held-Out Inhale (0%) CT Code rendering
    idx_nn = ndi.distance_transform_edt(~cov_c, return_indices=True, return_distances=False)
    u_grid_zyx = np.ascontiguousarray(u_full_c[tuple(idx_nn)].transpose(3, 0, 1, 2))
    if has_tum:
        # Build trees dictionary split matching tum_side / contra_side for advection
        tr_e_hem = {tum_side: trees_e[tum_side]}
        tr_e_con = {contra_side: trees_e[contra_side]}
        tr_i_hem = _deform_trees(tr_e_hem, mesh_hem, u_fem_hem, scale=1.0)
        tr_i_con = _deform_trees(tr_e_con, mesh_con, u_con, scale=1.0)
        trees_i = {tum_side: tr_i_hem[tum_side], contra_side: tr_i_con[contra_side]}
    else:
        trees_i = trees_e
    alpha_ves_i, hu_ves_i = render_vessels_subslice(trees_i, lg_prog_i, sp_v, br_hu=br_hu_e, nz_sub=2, sigma_xy_mm=0.58)

    dz_f_i = diaphragm_z_centroid(sd_lung_i) - diaphragm_z_centroid(sd_lung_e)
    F_visc_i = eval_visceral_fat_phase(fascia_pkg["knots_visc"], sh_v, dz_shift_vox=dz_f_i)
    r_tot = float(lung_vol_i_ml / max(lung_vol_e_ml, 100.0))
    dens_i = eval_hierarchical_5lobe_phase(pkg5, sd_Li, sd_Ri, lobe_vol_ratios=[r_tot] * 5, dz_shift_vox=dz_f_i, band_mm=8.0)
    dsd_sk_i = np.gradient(sd_skin_i, float(sp_v[0]), axis=0) / np.maximum(np.sqrt(sum(g * g for g in np.gradient(sd_skin_i, *sp_v))), 0.35)
    dsd_lg_i = np.gradient(sd_lung_i, float(sp_v[0]), axis=0) / np.maximum(np.sqrt(sum(g * g for g in np.gradient(sd_lung_i, *sp_v))), 0.35)
    code_base_i = render_parametric_ct(
        sd_skin_i, dsd_sk_i, sd_lung_i, dsd_lg_i,
        dens_i, alpha_ves_i, hu_ves_i, aa_e, ag_e, hu_musc, hu_fat, sp_v,
        cort_i, trab_i, hu_cort, hu_trab, fascia_pkg["D_fat_0"], F_visc_i,
    )

    sd_gtv_i_pred = _advect_field_vol(sd_gtv_e, u_grid_zyx, sh_v, sp_v, frac=1.0, order=1) if has_tum else sd_gtv_e
    if has_tum:
        hu_gtv_i = _advect_field_vol(hu_gtv_vol, u_grid_zyx, sh_v, sp_v, frac=1.0, order=1)
        alpha_gtv_i = np.clip(0.5 * (1.0 + erf(-sd_gtv_i_pred / (np.sqrt(2.0) * 1.15))), 0.0, 1.0).astype(np.float32) * (~cort_i) * (b_i.astype(np.float32))
        code_i = (1.0 - alpha_gtv_i) * code_base_i + alpha_gtv_i * hu_gtv_i
    else:
        code_i = code_base_i

    r2_i, rmse_i, gtv_rmse_i = _body_r2_rmse(ct_i, code_i, b_i, M_tum_i if has_tum else None)
    gtv_dice_i_static = _dice(M_tum_e, M_tum_i) if has_tum else None
    gtv_dice_i_fem = _dice(sd_gtv_i_pred <= 0.0, M_tum_i) if has_tum else None

    # 10-phase ITV & excursion summary
    phi_10 = _load_phase_vol_curve(pid, sid, role, ph_map, exh_k, inh_k, L_e | R_e) if has_tum else None
    if has_tum:
        gtv_range_si = float(max(v["cen_zyx_mm"][0] for v in tstats.values()) - min(v["cen_zyx_mm"][0] for v in tstats.values()))
        gtv_range_3d = float(max(np.linalg.norm(a["cen_zyx_mm"] - b["cen_zyx_mm"]) for a in tstats.values() for b in tstats.values()))
        gtv_vol_ml = float(tstats[exh_k]["vol_ml"])
        # 10-phase predicted ITV mask via scaled Exhale->Inhale FEM field
        itv_pred = np.zeros(sh_v, dtype=bool)
        for k in range(10):
            sk = float(phi_10[k])
            if abs(sk) < 0.02:
                itv_pred |= (sd_gtv_e <= 0.0)
            else:
                sd_k = _advect_field_vol(sd_gtv_e, u_grid_zyx, sh_v, sp_v, frac=sk, order=1)
                itv_pred |= (sd_k <= 0.0)
        itv_dice_fem = _dice(itv_pred, itv_v) if itv_v is not None else None
        itv_dice_static = _dice(M_tum_e, itv_v) if itv_v is not None else None

        # Within-session 360-degree Tumor-Isocenter WEPL (masked inside body contour)
        tg_e = np.array([cen_e_mm], dtype=np.float32)
        tg_i = np.array([cen_i_mm], dtype=np.float32)
        wepl_real_e = compute_wepl_360(np.where(b_e, hu_to_rsp(ct_e), 0.0), tg_e, sp_v, n_angles=36, max_s_mm=300.0)[0]
        wepl_code_e = compute_wepl_360(np.where(b_e, hu_to_rsp(code_e), 0.0), tg_e, sp_v, n_angles=36, max_s_mm=300.0)[0]
        wepl_real_i = compute_wepl_360(np.where(b_i, hu_to_rsp(ct_i), 0.0), tg_i, sp_v, n_angles=36, max_s_mm=300.0)[0]
        wepl_code_i = compute_wepl_360(np.where(b_i, hu_to_rsp(code_i), 0.0), tg_i, sp_v, n_angles=36, max_s_mm=300.0)[0]
        dw_e = np.abs(wepl_code_e - wepl_real_e)
        dw_i = np.abs(wepl_code_i - wepl_real_i)

        tum_metrics = dict(
            side=tum_side,
            vol_ml=round(gtv_vol_ml, 2),
            cen_e_mm=[round(float(x), 2) for x in cen_e_mm],
            cen_i_mm=[round(float(x), 2) for x in cen_i_mm],
            true_excursion_si_mm=round(abs(float(true_u_mm[0])), 2),
            true_excursion_3d_mm=round(float(np.linalg.norm(true_u_mm)), 2),
            range_10phase_si_mm=round(gtv_range_si, 2),
            range_10phase_3d_mm=round(gtv_range_3d, 2),
            f_attach=round(f_attach, 3),
            f_bone_attach=round(f_bone_attach, 3),
            pred_tps_3d_err_mm=round(float(np.linalg.norm(pred_tps_cen - true_u_mm)), 2),
            pred_fem_free_3d_err_mm=round(float(np.linalg.norm(pred_free_cen - true_u_mm)), 2),
            pred_fem_3d_err_mm=round(float(np.linalg.norm(pred_fem_cen - true_u_mm)), 2),
            pred_tps_si_err_mm=round(abs(float(pred_tps_cen[0] - true_u_mm[0])), 2),
            pred_fem_free_si_err_mm=round(abs(float(pred_free_cen[0] - true_u_mm[0])), 2),
            pred_fem_si_err_mm=round(abs(float(pred_fem_cen[0] - true_u_mm[0])), 2),
            pred_tps_abs_si_mm=round(abs(float(pred_tps_cen[0])), 2),
            pred_fem_free_abs_si_mm=round(abs(float(pred_free_cen[0])), 2),
            pred_fem_abs_si_mm=round(abs(float(pred_fem_cen[0])), 2),
            gtv_dice_e=round(gtv_dice_e, 4),
            gtv_dice_i_static=round(gtv_dice_i_static, 4),
            gtv_dice_i_fem=round(gtv_dice_i_fem, 4),
            itv_dice_static=round(itv_dice_static, 4) if itv_dice_static is not None else None,
            itv_dice_fem=round(itv_dice_fem, 4) if itv_dice_fem is not None else None,
            wepl_e_abs_med_mm=round(float(np.median(dw_e)), 2),
            wepl_e_abs_mean_mm=round(float(np.mean(dw_e)), 2),
            wepl_i_abs_med_mm=round(float(np.median(dw_i)), 2),
            wepl_i_abs_mean_mm=round(float(np.mean(dw_i)), 2),
        )

    os.makedirs(CACHE_DIR, exist_ok=True)
    # Save compact snapshot for inter-week bony alignment + visual inspection
    np.savez_compressed(
        cache_snap + ".tmp.npz",
        ct_e=ct_e.astype(np.float16),
        code_e=code_e.astype(np.float16),
        ct_i=ct_i.astype(np.float16),
        code_i=code_i.astype(np.float16),
        b_e=b_e.astype(np.uint8),
        cort_e=cort_e.astype(np.uint8),
        lung_e=(L_e | R_e).astype(np.uint8),
        gtv_e=M_tum_e.astype(np.uint8),
        gtv_i=M_tum_i.astype(np.uint8),
        gtv_i_pred=(sd_gtv_i_pred <= 0.0).astype(np.uint8),
        u_grid=u_grid_zyx.astype(np.float16),
        sp_v=sp_v.astype(np.float32),
    )
    os.replace(cache_snap + ".tmp.npz", cache_snap)

    out = dict(
        pid=pid, sid=sid, role=role, date=study_date, time=acq_time,
        shape=list(sh_v), sp_mm=[round(float(x), 3) for x in sp_v],
        lung_vol_e_ml=round(lung_vol_e_ml, 1), lung_vol_i_ml=round(lung_vol_i_ml, 1),
        body_r2_e=round(r2_e, 4), body_rmse_e=round(rmse_e, 1),
        body_r2_i=round(r2_i, 4), body_rmse_i=round(rmse_i, 1),
        has_tumor=bool(has_tum), tumor=tum_metrics,
        seconds=round(time.time() - t0, 1),
    )
    with open(cache_json + ".tmp", "w") as fh:
        json.dump(out, fh, indent=2)
    os.replace(cache_json + ".tmp", cache_json)
    gc.collect()
    return out


def _kabsch(P, Q):
    cp, cq = P.mean(0), Q.mean(0)
    H = (P - cp).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = cq - R @ cp
    return R, t


def _align_week0_to_weekk(snap0, snapk):
    """Rigid ICP on thoracic bony cortex (<= 8 deg rotation clamp) mapping Week-0 -> Week-k grid."""
    sp0 = snap0["sp_v"].astype(np.float64)
    spk = snapk["sp_v"].astype(np.float64)
    P = np.argwhere(snap0["cort_e"] > 0)[::6].astype(np.float64) * sp0[None, :]
    Q = np.argwhere(snapk["cort_e"] > 0)[::6].astype(np.float64) * spk[None, :]
    R, t = np.eye(3), np.zeros(3)
    if len(P) >= 40 and len(Q) >= 40:
        # Initialize by matching lung-region bone centroids so differing scan lengths don't bias Z
        tree_q = cKDTree(Q)
        t = np.median(Q, axis=0) - np.median(P, axis=0)
        for _ in range(14):
            Pw = P @ R.T + t
            d, j = tree_q.query(Pw)
            keep = d < max(float(np.percentile(d, 75)), 6.0)
            if keep.sum() < 25:
                break
            R_new, t_new = _kabsch(P[keep], Q[j[keep]])
            tr = np.clip(0.5 * (np.trace(R_new) - 1.0), -1.0, 1.0)
            ang = np.degrees(np.arccos(tr))
            if ang > 8.0:
                R, t = np.eye(3), Q[j[keep]].mean(0) - P[keep].mean(0)
            else:
                R, t = R_new, t_new

    sh_k = snapk["ct_e"].shape
    zz, yy, xx = np.meshgrid(np.arange(sh_k[0], dtype=np.float32),
                             np.arange(sh_k[1], dtype=np.float32),
                             np.arange(sh_k[2], dtype=np.float32), indexing="ij")
    xyz_k = np.stack([zz * float(spk[0]), yy * float(spk[1]), xx * float(spk[2])], axis=-1)
    # Inverse rigid transform: x_0 = R^T (x_k - t)
    xyz_0 = np.einsum("ij,zyxj->zyxi", R.T, xyz_k - t.astype(np.float32))
    coords_0 = np.stack([xyz_0[..., 0] / float(sp0[0]), xyz_0[..., 1] / float(sp0[1]), xyz_0[..., 2] / float(sp0[2])], axis=0)
    ct0_aligned = ndi.map_coordinates(snap0["ct_e"].astype(np.float32), coords_0, order=1, mode="constant", cval=-1000.0)
    code0_aligned = ndi.map_coordinates(snap0["code_e"].astype(np.float32), coords_0, order=1, mode="constant", cval=-1000.0)
    body0_aligned = ndi.map_coordinates(snap0["b_e"].astype(np.float32), coords_0, order=0, mode="constant", cval=0.0) > 0.5
    return ct0_aligned, code0_aligned, body0_aligned


def _render_summary_png(sessions, pairs_long, out_png):
    fig = plt.figure(figsize=(20.5, 14.5), facecolor="#0d1117")
    gs = fig.add_gridspec(3, 1, height_ratios=[1.02, 0.96, 1.05], hspace=0.22)

    # Row 1: Pick longitudinal responder with largest % tumor shrinkage or large WEPL drift
    tum_sess = [s for s in sessions if s["has_tumor"]]
    dyn_sess = [s for s in tum_sess if s["tumor"]["range_10phase_3d_mm"] >= 0.05]
    by_p = {}
    for s in sorted(tum_sess, key=lambda r: (r["date"], r["time"])):
        by_p.setdefault(s["pid"], []).append(s)

    long_map = {}
    for r in pairs_long:
        long_map.setdefault(r["pid"], []).append(r)

    best_pid, best_score = None, -1.0
    for pid, slist in by_p.items():
        if len(slist) < 3:
            continue
        v0 = slist[0]["tumor"]["vol_ml"]
        vN = slist[-1]["tumor"]["vol_ml"]
        shrink = abs(vN - v0) / max(v0, 1.0)
        lrs = long_map.get(pid, [])
        wdrift = max((x["frozen_w0_wepl_med_mm"] for x in lrs), default=0.0)
        sc = shrink + 0.08 * wdrift
        if sc > best_score:
            best_score, best_pid = sc, pid

    gs_r1 = gs[0].subgridspec(1, 7, wspace=0.08, width_ratios=[1, 1, 1, 1, 1, 1, 1.15])
    if best_pid is not None:
        slist = by_p[best_pid]
        picks = [slist[0], slist[len(slist) // 2], slist[-1]]
        col_labels = ["Week 0 (Baseline)", f"Mid ({len(slist)//2+1}/{len(slist)})", f"Final ({len(slist)}/{len(slist)})"]
        snap0 = np.load(os.path.join(CACHE_DIR, f"{picks[0]['sid']}_snap.npz"))
        for k_i, (sr, lbl) in enumerate(zip(picks, col_labels)):
            sn = np.load(os.path.join(CACHE_DIR, f"{sr['sid']}_snap.npz"))
            ct_e, cd_e, gv_e, sp = sn["ct_e"].astype(np.float32), sn["code_e"].astype(np.float32), sn["gtv_e"] > 0, sn["sp_v"]
            yc = int(round(sr["tumor"]["cen_e_mm"][1] / float(sp[1])))
            yc = int(np.clip(yc, 0, ct_e.shape[1] - 1))
            zf = float(sp[0]) / float(sp[2])
            im_r = np.clip((ndi.zoom(ct_e[:, yc, :], (zf, 1.0), order=1) + 1024.0) / 1424.0, 0.0, 1.0)
            im_c = np.clip((ndi.zoom(cd_e[:, yc, :], (zf, 1.0), order=1) + 1024.0) / 1424.0, 0.0, 1.0)
            gv_cor = ndi.zoom(gv_e[:, yc, :].astype(np.float32), (zf, 1.0), order=0) > 0.5
            for sub_j, (im, cmap_c, tstr) in enumerate(((im_r, "#39d353", f"Real CT\n{lbl}"), (im_c, "#f59e0b", f"CT Code\nVol={sr['tumor']['vol_ml']:.1f}mL | R2={sr['body_r2_e']:.3f}"))):
                ax = fig.add_subplot(gs_r1[2 * k_i + sub_j])
                ax.imshow(im, cmap="gray", vmin=0.0, vmax=1.0)
                if gv_cor.any():
                    ax.contour(gv_cor, levels=[0.5], colors=[cmap_c], linewidths=1.3)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(tstr, color="white", fontsize=8.8, fontweight="bold")
                if k_i == 0 and sub_j == 0:
                    ax.set_ylabel(f"Patient {best_pid}\nAdaptive RT", color="#58a6ff", fontsize=10, fontweight="bold")
        # Polar WEPL drift plot on the Final week
        sn_last = np.load(os.path.join(CACHE_DIR, f"{picks[-1]['sid']}_snap.npz"))
        _, code0_al, body0_al = _align_week0_to_weekk(snap0, sn_last)
        sp_l = sn_last["sp_v"].astype(np.float32)
        tg = np.array([picks[-1]["tumor"]["cen_e_mm"]], dtype=np.float32)
        wr = compute_wepl_360(np.where(sn_last["b_e"] > 0, hu_to_rsp(sn_last["ct_e"].astype(np.float32)), 0.0), tg, sp_l, 36, 1.0, 300.0)[0]
        wc = compute_wepl_360(np.where(sn_last["b_e"] > 0, hu_to_rsp(sn_last["code_e"].astype(np.float32)), 0.0), tg, sp_l, 36, 1.0, 300.0)[0]
        w0 = compute_wepl_360(np.where(body0_al, hu_to_rsp(code0_al), 0.0), tg, sp_l, 36, 1.0, 300.0)[0]
        ang = np.linspace(0.0, 2.0 * np.pi, 37)
        axp = fig.add_subplot(gs_r1[6], projection="polar", facecolor="#161b22")
        axp.plot(ang, np.append(wr, wr[0]), color="white", lw=1.6, label="Real Week-N CT")
        axp.plot(ang, np.append(wc, wc[0]), color="#39d353", lw=1.5, ls="--", label="Week-N CT Code")
        axp.plot(ang, np.append(w0, w0[0]), color="#f85149", lw=1.3, alpha=0.9, label="Frozen Week-0 Plan")
        axp.tick_params(colors="#c9d1d9", labelsize=7)
        axp.set_title(f"Pt {best_pid} 360-deg WEPL (mm)\nFrozen {np.median(np.abs(w0-wr)):.1f} -> Code {np.median(np.abs(wc-wr)):.1f}mm", color="white", fontsize=8.8, fontweight="bold", pad=10)
        axp.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="white", fontsize=7.0, loc="lower left", bbox_to_anchor=(-0.18, -0.24))

    # Row 2: Free Mobile vs Chest-Wall/Mediastinal Tethered Tumors (Baseline 114 vs 109)
    gs_r2 = gs[1].subgridspec(1, 5, wspace=0.08, width_ratios=[1, 1, 1, 1, 1.15])
    ex_picks = []
    for want_pid, title_tag in (("114", "Free Lower-Lobe Tumor (Mobile)"), ("109", "Paramediastinal/Wall Tumor (Tethered)")):
        cand = [s for s in by_p.get(want_pid, []) if s["role"] == "baseline"]
        if cand:
            ex_picks.append((cand[0], title_tag))
    for p_i, (sr, tag_t) in enumerate(ex_picks[:2]):
        sn = np.load(os.path.join(CACHE_DIR, f"{sr['sid']}_snap.npz"))
        ct_i_v = sn["ct_i"].astype(np.float32)
        cd_i_v = sn["code_i"].astype(np.float32)
        gv_e_m = sn["gtv_e"] > 0
        gv_i_true = sn["gtv_i"] > 0
        gv_i_pred = sn["gtv_i_pred"] > 0
        sp = sn["sp_v"]
        yc = int(round(sr["tumor"]["cen_i_mm"][1] / float(sp[1])))
        yc = int(np.clip(yc, 0, ct_i_v.shape[1] - 1))
        zf = float(sp[0]) / float(sp[2])
        im_real_i = np.clip((ndi.zoom(ct_i_v[:, yc, :], (zf, 1.0), order=1) + 1024.0) / 1424.0, 0.0, 1.0)
        im_code_i = np.clip((ndi.zoom(cd_i_v[:, yc, :], (zf, 1.0), order=1) + 1024.0) / 1424.0, 0.0, 1.0)
        c_true = ndi.zoom(gv_i_true[:, yc, :].astype(np.float32), (zf, 1.0), order=0) > 0.5
        c_pred = ndi.zoom(gv_i_pred[:, yc, :].astype(np.float32), (zf, 1.0), order=0) > 0.5
        c_exh = ndi.zoom(gv_e_m[:, yc, :].astype(np.float32), (zf, 1.0), order=0) > 0.5
        fb_val = sr["tumor"].get("f_bone_attach", sr["tumor"]["f_attach"])
        for sub_j, (im, hdr) in enumerate(((im_real_i, f"Real Inhale CT (Pt {sr['pid']} Base)\n{tag_t}"),
                                           (im_code_i, f"Held-Out Inhale CT Code\nf_bone={fb_val:.2f} | True={sr['tumor']['true_excursion_si_mm']:.1f}mm -> FEM={sr['tumor']['pred_fem_abs_si_mm']:.1f}mm"))):
            ax = fig.add_subplot(gs_r2[2 * p_i + sub_j])
            ax.imshow(im, cmap="gray", vmin=0.0, vmax=1.0)
            if c_exh.any():
                ax.contour(c_exh, levels=[0.5], colors=["#8b949e"], linewidths=0.9, linestyles="dotted")
            if c_true.any():
                ax.contour(c_true, levels=[0.5], colors=["#58a6ff"], linewidths=1.3)
            if c_pred.any():
                ax.contour(c_pred, levels=[0.5], colors=["#f59e0b"], linewidths=1.3, linestyles="--")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(hdr, color="white", fontsize=8.4, fontweight="bold")
            if sub_j == 0 and p_i == 0:
                ax.set_ylabel("Free vs Tethered\nPhysics Test", color="#7ee787", fontsize=10, fontweight="bold")

    # Right panel of Row 2: Scatter of f_bone_attach vs True SI Excursion
    ax_sc = fig.add_subplot(gs_r2[4], facecolor="#161b22")
    fa_v = [s["tumor"].get("f_bone_attach", s["tumor"]["f_attach"]) for s in dyn_sess]
    ex_v = [s["tumor"]["true_excursion_si_mm"] for s in dyn_sess]
    vol_v = [np.clip(s["tumor"]["vol_ml"], 8, 220) for s in dyn_sess]
    ax_sc.scatter(fa_v, ex_v, s=[0.6 * v + 18 for v in vol_v], c=["#f85149" if f >= 0.15 else "#39d353" for f in fa_v], alpha=0.8, edgecolors="white", linewidths=0.5)
    ax_sc.axvline(0.15, color="#8b949e", ls="--", lw=1.0)
    ax_sc.set_xlabel("Bony Chest-Wall / Spine Tethering f_bone", color="#e6edf3", fontsize=9)
    ax_sc.set_ylabel("True Inhale->Exhale SI Excursion (mm)", color="#e6edf3", fontsize=9)
    ax_sc.set_title(f"Bony Tethering vs Motion (N={len(dyn_sess)} dynamic scans)\nBlue=True 0% GTV | Gold=Held-Out FEM Pred", color="white", fontsize=8.8, fontweight="bold")
    ax_sc.tick_params(colors="#c9d1d9", labelsize=8)
    ax_sc.grid(color="#30363d", ls="--", alpha=0.5)

    # Row 3: 3 Cohort Summary Panels
    gs_r3 = gs[2].subgridspec(1, 3, wspace=0.22)

    # Panel 3A: Longitudinal WEPL Drift Across Weeks
    ax3a = fig.add_subplot(gs_r3[0], facecolor="#161b22")
    if pairs_long:
        w_names = ["Frozen Week-0\nPlan", "0 mGy Skin\nUpdate Only", "Adaptive Week-k\nCT Code"]
        w_vals = [
            float(np.median([r["frozen_w0_wepl_med_mm"] for r in pairs_long])),
            float(np.median([r["skin_upd_wepl_med_mm"] for r in pairs_long])),
            float(np.median([r["adapt_wk_wepl_med_mm"] for r in pairs_long])),
        ]
        cols_a = ["#f85149", "#f59e0b", "#39d353"]
        bars = ax3a.bar(np.arange(3), w_vals, width=0.55, color=cols_a)
        for b, v in zip(bars, w_vals):
            ax3a.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f} mm", ha="center", va="bottom", color="white", fontsize=9.5, fontweight="bold")
        ax3a.set_ylim(0, max(w_vals) * 1.32)
        ax3a.set_xticks(np.arange(3)); ax3a.set_xticklabels(w_names, color="#e6edf3", fontsize=9, fontweight="bold")
    ax3a.set_ylabel("Median 360-deg Tumor |dWEPL| (mm)", color="#e6edf3", fontsize=9.5)
    ax3a.set_title(f"Longitudinal Adaptive RT WEPL Drift ({len(pairs_long)} Repeat Scans)", color="white", fontsize=10.5, fontweight="bold")
    ax3a.tick_params(colors="#c9d1d9"); ax3a.grid(axis="y", color="#30363d", ls="--", alpha=0.5)

    # Panel 3B: Out-of-Cohort CT Code Fidelity
    ax3b = fig.add_subplot(gs_r3[1], facecolor="#161b22")
    metrics_b = [
        ("Exhale\nBody R2", float(np.median([s["body_r2_e"] for s in sessions])), "#58a6ff"),
        ("Held-Out 0%\nBody R2", float(np.median([s["body_r2_i"] for s in sessions])), "#79c0ff"),
        ("Exhale\nGTV Dice", float(np.median([s["tumor"]["gtv_dice_e"] for s in tum_sess])), "#39d353"),
        ("Held-Out 0%\nGTV Dice", float(np.median([s["tumor"]["gtv_dice_i_fem"] for s in dyn_sess])), "#f59e0b"),
        ("10-Phase\nITV Dice", float(np.median([s["tumor"]["itv_dice_fem"] for s in dyn_sess if s["tumor"]["itv_dice_fem"] is not None])), "#a371f7"),
    ]
    xb = np.arange(len(metrics_b))
    bars_b = ax3b.bar(xb, [m[1] for m in metrics_b], width=0.58, color=[m[2] for m in metrics_b])
    for b, (_, v, _) in zip(bars_b, metrics_b):
        ax3b.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", color="white", fontsize=9.2, fontweight="bold")
    ax3b.set_ylim(0, 1.14)
    ax3b.set_xticks(xb); ax3b.set_xticklabels([m[0] for m in metrics_b], color="#e6edf3", fontsize=8.5, fontweight="bold")
    ax3b.set_ylabel("Median Score Across Scans (1.0 = Exact)", color="#e6edf3", fontsize=9.5)
    ax3b.set_title(f"Out-of-Cohort CT Code Fidelity ({len(sessions)} Scans / 14 Patients)", color="white", fontsize=10.5, fontweight="bold")
    ax3b.tick_params(colors="#c9d1d9"); ax3b.grid(axis="y", color="#30363d", ls="--", alpha=0.5)

    # Panel 3C: Repeat-Session Tumor Motion Error (Free vs Bone-Tethered dynamic contours)
    ax3c = fig.add_subplot(gs_r3[2], facecolor="#161b22")
    free_s = [s for s in dyn_sess if s["tumor"].get("f_bone_attach", 0.0) < 0.15]
    teth_s = [s for s in dyn_sess if s["tumor"].get("f_bone_attach", 0.0) >= 0.15]
    groups = [("All Dynamic", dyn_sess), (f"Free (N={len(free_s)})", free_s), (f"Bone-Teth (N={len(teth_s)})", teth_s)]
    xc = np.arange(len(groups))
    w = 0.19
    max_bar_c = 0.0
    for idx_m, (lbl, fn, col_m) in enumerate((
        ("Static (No Motion)", lambda r: r["tumor"]["true_excursion_3d_mm"], "#8b949e"),
        ("Passive TPS-ICP", lambda r: r["tumor"]["pred_tps_3d_err_mm"], "#f59e0b"),
        ("Sliding FEM (E=8x)", lambda r: r["tumor"].get("pred_fem_free_3d_err_mm", r["tumor"]["pred_fem_3d_err_mm"]), "#58a6ff"),
        ("Bone-Teth FEM", lambda r: r["tumor"]["pred_fem_3d_err_mm"], "#39d353"),
    )):
        vals = [float(np.median([fn(r) for r in grp])) if grp else 0.0 for _, grp in groups]
        max_bar_c = max(max_bar_c, max(vals))
        bars_c = ax3c.bar(xc + (idx_m - 1.5) * w, vals, width=w * 0.9, color=col_m, label=lbl)
        for b, v in zip(bars_c, vals):
            ax3c.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", color="white", fontsize=8.0, fontweight="bold")
    ax3c.set_ylim(0, max(max_bar_c * 1.42, 4.0))
    ax3c.set_xticks(xc); ax3c.set_xticklabels([g[0] for g in groups], color="#e6edf3", fontsize=9, fontweight="bold")
    ax3c.set_ylabel("Median 3D Centroid Excursion Error (mm)", color="#e6edf3", fontsize=9.5)
    ax3c.set_title("GTV Motion Prediction: TPS vs Sliding FEM vs Bone-Teth FEM", color="white", fontsize=10.2, fontweight="bold")
    ax3c.tick_params(colors="#c9d1d9"); ax3c.grid(axis="y", color="#30363d", ls="--", alpha=0.5)
    ax3c.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="white", fontsize=7.8, loc="upper right", ncol=2)

    fig.suptitle(f"Longitudinal Repeat-4DCT CT Code Evaluation Across {len(sessions)} TCIA 4D-Lung Scans (14 Patients, 0 Per-Scan Tuning)",
                 color="white", fontsize=13.5, fontweight="bold", y=0.975)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.925, bottom=0.055)
    fig.savefig(out_png, dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Wrote", out_png, flush=True)


def main():
    args_pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_png = args_pos[0] if len(args_pos) > 0 else os.path.join(ROOT_DIR, "results", "check_repeat_4dct_4dlung.png")
    workers = int(args_pos[1]) if len(args_pos) > 1 else 3
    t0 = time.time()

    verify_alignment_114()

    # Build exact 76-session manifest for the 14 patients with repeat 4DCT scans
    rep_pids = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(REP_4DLUNG, "*")) if os.path.isdir(p)})
    tasks = []
    for pid in rep_pids:
        for role, root in (("baseline", BASE_4DLUNG), ("repeat", REP_4DLUNG)):
            for sdir in sorted(glob.glob(os.path.join(root, f"{pid}_*", "*"))):
                if not os.path.isdir(sdir):
                    continue
                sid = f"{pid}_{os.path.basename(sdir)[-8:]}"
                ph_map, sdate, atime = _list_session_series(sdir)
                if len(ph_map) == 10 and sorted(ph_map.keys()) == list(range(10)):
                    tasks.append((pid, sid, role, sdir, sdate, atime, ph_map))

    print(f"Running CT Code repeat-4DCT eval on {len(tasks)} sessions across {len(rep_pids)} patients ({workers} workers)...", flush=True)
    sessions = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_one_session, t): t[1] for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            sessions.append(r)
            tum_s = f"GTV_Dice={r['tumor']['gtv_dice_e']:.3f} WEPL={r['tumor']['wepl_e_abs_med_mm']:.2f}mm f_att={r['tumor']['f_attach']:.2f}" if r["has_tumor"] else "no_tumor"
            print(f"  [{len(sessions):2d}/{len(tasks)}] {r['sid']:14s} ({r['role']:8s}, {r['date']}, {r['seconds']:4.1f}s) | R2_e={r['body_r2_e']:.3f} R2_i={r['body_r2_i']:.3f} | {tum_s}", flush=True)

    sessions.sort(key=lambda r: (r["pid"], r["date"], r["time"], r["sid"]))

    # Longitudinal Week-0 -> Week-k adaptive WEPL evaluation + Week-0 -> Week-k trajectory repeatability
    by_p = {}
    for s in sessions:
        by_p.setdefault(s["pid"], []).append(s)

    pairs_long = []
    repeat_motion_pairs = []
    for pid, slist in sorted(by_p.items()):
        t_list = [s for s in slist if s["has_tumor"]]
        if len(t_list) < 2:
            continue
        s0 = t_list[0]
        snap0 = np.load(os.path.join(CACHE_DIR, f"{s0['sid']}_snap.npz"))
        for wk_i, sk in enumerate(t_list[1:], start=1):
            snapk = np.load(os.path.join(CACHE_DIR, f"{sk['sid']}_snap.npz"))
            _, code0_al, body0_al = _align_week0_to_weekk(snap0, snapk)
            sp_k = snapk["sp_v"].astype(np.float32)
            body_k = snapk["b_e"] > 0
            tg_k = np.array([sk["tumor"]["cen_e_mm"]], dtype=np.float32)

            rsp_real_k = np.where(body_k, hu_to_rsp(snapk["ct_e"].astype(np.float32)), 0.0)
            rsp_code_k = np.where(body_k, hu_to_rsp(snapk["code_e"].astype(np.float32)), 0.0)
            rsp_froz_0 = np.where(body0_al, hu_to_rsp(code0_al), 0.0)
            # 0 mGy External-Skin Update: replace Week-0 external contour with Week-k external contour (soft-tissue/air outside/inside skin)
            code0_skin_upd = np.where(body_k, np.where(body0_al, code0_al, 0.0), -1000.0)
            rsp_skin_upd = np.where(body_k, hu_to_rsp(code0_skin_upd), 0.0)

            w_real = compute_wepl_360(rsp_real_k, tg_k, sp_k, 36, 1.0, 300.0)[0]
            w_adap = compute_wepl_360(rsp_code_k, tg_k, sp_k, 36, 1.0, 300.0)[0]
            w_froz = compute_wepl_360(rsp_froz_0, tg_k, sp_k, 36, 1.0, 300.0)[0]
            w_skup = compute_wepl_360(rsp_skin_upd, tg_k, sp_k, 36, 1.0, 300.0)[0]

            pairs_long.append(dict(
                pid=pid, week_idx=wk_i, sid0=s0["sid"], sidk=sk["sid"],
                date0=s0["date"], datek=sk["date"],
                vol0_ml=s0["tumor"]["vol_ml"], volk_ml=sk["tumor"]["vol_ml"],
                vol_pct_change=round(100.0 * (sk["tumor"]["vol_ml"] - s0["tumor"]["vol_ml"]) / max(s0["tumor"]["vol_ml"], 1.0), 1),
                frozen_w0_wepl_med_mm=round(float(np.median(np.abs(w_froz - w_real))), 2),
                frozen_w0_wepl_p95_mm=round(float(np.percentile(np.abs(w_froz - w_real), 95)), 2),
                skin_upd_wepl_med_mm=round(float(np.median(np.abs(w_skup - w_real))), 2),
                adapt_wk_wepl_med_mm=round(float(np.median(np.abs(w_adap - w_real))), 2),
                adapt_wk_wepl_p95_mm=round(float(np.percentile(np.abs(w_adap - w_real), 95)), 2),
            ))
            if s0["tumor"]["range_10phase_3d_mm"] >= 0.05 and sk["tumor"]["range_10phase_3d_mm"] >= 0.05:
                repeat_motion_pairs.append(dict(
                    pid=pid, sidk=sk["sid"],
                    err_week0_replay_si_mm=round(abs(s0["tumor"]["true_excursion_si_mm"] - sk["tumor"]["true_excursion_si_mm"]), 2),
                    err_fem_si_mm=sk["tumor"]["pred_fem_si_err_mm"],
                    err_tps_si_mm=sk["tumor"]["pred_tps_si_err_mm"],
                ))

    tum_sess = [s for s in sessions if s["has_tumor"]]
    dyn_sess = [s for s in tum_sess if s["tumor"]["range_10phase_3d_mm"] >= 0.05]
    summary = dict(
        n_patients=len(rep_pids),
        n_sessions=len(sessions),
        n_tumor_sessions=len(tum_sess),
        n_dynamic_tumor_sessions=len(dyn_sess),
        n_copied_contour_sessions_excluded_from_motion=len(tum_sess) - len(dyn_sess),
        copied_contour_sids=[s["sid"] for s in tum_sess if s["tumor"]["range_10phase_3d_mm"] < 0.05],
        n_longitudinal_pairs=len(pairs_long),
        fidelity=dict(
            exhale_body_r2_med=round(float(np.median([s["body_r2_e"] for s in sessions])), 4),
            exhale_body_r2_mean=round(float(np.mean([s["body_r2_e"] for s in sessions])), 4),
            heldout_inhale_body_r2_med=round(float(np.median([s["body_r2_i"] for s in sessions])), 4),
            exhale_gtv_dice_med=round(float(np.median([s["tumor"]["gtv_dice_e"] for s in tum_sess])), 4),
            heldout_inhale_gtv_dice_static_med=round(float(np.median([s["tumor"]["gtv_dice_i_static"] for s in dyn_sess])), 4),
            heldout_inhale_gtv_dice_fem_med=round(float(np.median([s["tumor"]["gtv_dice_i_fem"] for s in dyn_sess])), 4),
            itv_dice_static_med=round(float(np.median([s["tumor"]["itv_dice_static"] for s in dyn_sess if s["tumor"]["itv_dice_static"] is not None])), 4),
            itv_dice_fem_med=round(float(np.median([s["tumor"]["itv_dice_fem"] for s in dyn_sess if s["tumor"]["itv_dice_fem"] is not None])), 4),
            in_session_wepl_e_med_mm=round(float(np.median([s["tumor"]["wepl_e_abs_med_mm"] for s in tum_sess])), 2),
            in_session_wepl_i_med_mm=round(float(np.median([s["tumor"]["wepl_i_abs_med_mm"] for s in tum_sess])), 2),
        ),
        motion_free_vs_tethered=dict(
            n_dynamic=len(dyn_sess),
            n_free_bone=sum(s["tumor"].get("f_bone_attach", 0.0) < 0.15 for s in dyn_sess),
            n_tethered_bone=sum(s["tumor"].get("f_bone_attach", 0.0) >= 0.15 for s in dyn_sess),
            all_static_3d_med=round(float(np.median([s["tumor"]["true_excursion_3d_mm"] for s in dyn_sess])), 2),
            all_tps_3d_err_med=round(float(np.median([s["tumor"]["pred_tps_3d_err_mm"] for s in dyn_sess])), 2),
            all_fem_free_3d_err_med=round(float(np.median([s["tumor"].get("pred_fem_free_3d_err_mm", s["tumor"]["pred_fem_3d_err_mm"]) for s in dyn_sess])), 2),
            all_fem_3d_err_med=round(float(np.median([s["tumor"]["pred_fem_3d_err_mm"] for s in dyn_sess])), 2),
            free_static_3d_med=round(float(np.median([s["tumor"]["true_excursion_3d_mm"] for s in dyn_sess if s["tumor"].get("f_bone_attach", 0.0) < 0.15])), 2),
            free_tps_3d_err_med=round(float(np.median([s["tumor"]["pred_tps_3d_err_mm"] for s in dyn_sess if s["tumor"].get("f_bone_attach", 0.0) < 0.15])), 2),
            free_fem_free_3d_err_med=round(float(np.median([s["tumor"].get("pred_fem_free_3d_err_mm", s["tumor"]["pred_fem_3d_err_mm"]) for s in dyn_sess if s["tumor"].get("f_bone_attach", 0.0) < 0.15])), 2),
            free_fem_3d_err_med=round(float(np.median([s["tumor"]["pred_fem_3d_err_mm"] for s in dyn_sess if s["tumor"].get("f_bone_attach", 0.0) < 0.15])), 2),
            tethered_static_3d_med=round(float(np.median([s["tumor"]["true_excursion_3d_mm"] for s in dyn_sess if s["tumor"].get("f_bone_attach", 0.0) >= 0.15])), 2),
            tethered_tps_3d_err_med=round(float(np.median([s["tumor"]["pred_tps_3d_err_mm"] for s in dyn_sess if s["tumor"].get("f_bone_attach", 0.0) >= 0.15])), 2),
            tethered_fem_free_3d_err_med=round(float(np.median([s["tumor"].get("pred_fem_free_3d_err_mm", s["tumor"]["pred_fem_3d_err_mm"]) for s in dyn_sess if s["tumor"].get("f_bone_attach", 0.0) >= 0.15])), 2),
            tethered_fem_3d_err_med=round(float(np.median([s["tumor"]["pred_fem_3d_err_mm"] for s in dyn_sess if s["tumor"].get("f_bone_attach", 0.0) >= 0.15])), 2),
            fem_beats_tps_pct=round(100.0 * float(np.mean([s["tumor"]["pred_fem_3d_err_mm"] < s["tumor"]["pred_tps_3d_err_mm"] for s in dyn_sess])), 1),
        ),
        longitudinal_adaptive_wepl=dict(
            frozen_w0_med_mm=round(float(np.median([r["frozen_w0_wepl_med_mm"] for r in pairs_long])), 2),
            frozen_w0_p95_med_mm=round(float(np.median([r["frozen_w0_wepl_p95_mm"] for r in pairs_long])), 2),
            skin_upd_med_mm=round(float(np.median([r["skin_upd_wepl_med_mm"] for r in pairs_long])), 2),
            adaptive_wk_med_mm=round(float(np.median([r["adapt_wk_wepl_med_mm"] for r in pairs_long])), 2),
            adaptive_wk_p95_med_mm=round(float(np.median([r["adapt_wk_wepl_p95_mm"] for r in pairs_long])), 2),
            repeat_w0_replay_si_err_med=round(float(np.median([r["err_week0_replay_si_mm"] for r in repeat_motion_pairs])), 2),
            repeat_fem_si_err_med=round(float(np.median([r["err_fem_si_mm"] for r in repeat_motion_pairs])), 2),
        ),
        sessions=sessions,
        longitudinal_pairs=pairs_long,
        runtime_s=round(time.time() - t0, 1),
    )
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\n=== LONGITUDINAL REPEAT-4DCT SUMMARY ===", flush=True)
    print("Fidelity   :", summary["fidelity"], flush=True)
    print("Motion     :", summary["motion_free_vs_tethered"], flush=True)
    print("Adaptive RT:", summary["longitudinal_adaptive_wepl"], flush=True)
    print(f"Total runtime: {summary['runtime_s']}s", flush=True)

    _render_summary_png(sessions, pairs_long, out_png)


if __name__ == "__main__":
    main()
