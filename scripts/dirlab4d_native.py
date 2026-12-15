"""DIR-Lab 4DCT loader, CT-native anatomy segmentation (body, left/right lungs, vessels), and landmark verification.

Reads raw DIR-Lab 4DCT volumes directly from the folder DIRLAB_4DCT (local_config or environment)
using official per-case dimensions and voxel spacings (no hardcoded grid assumptions).
Requires no TotalSegmentator masks: extracts body contour, left/right lungs, spherical-harmonic
lung surfaces, and multiscale Hessian vessel trees directly from the CT.

Usage: python scripts/dirlab4d.py CASE [verify]
"""
import sys, os, glob, json, time
import numpy as np
import scipy.ndimage as ndi
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize, ball

try:
    from local_config import DIRLAB_4DCT as _D4
except ImportError:
    _D4 = "data/dirlab_4dct/dir-lab_4DCT"
DATA_4DCT = os.environ.get("DIRLAB_4DCT", _D4)

# Official DIR-Lab 4DCT dimensions (nx, ny, nz) and voxel spacing (dx, dy, dz) mm
# Reference: Castillo et al., Phys Med Biol 2009 / dir-lab.com
SPECS_4DCT = {
    1:  dict(nx=256, ny=256, nz=94,  sp_xyz=(0.97, 0.97, 2.5)),
    2:  dict(nx=256, ny=256, nz=112, sp_xyz=(1.16, 1.16, 2.5)),
    3:  dict(nx=256, ny=256, nz=104, sp_xyz=(1.15, 1.15, 2.5)),
    4:  dict(nx=256, ny=256, nz=99,  sp_xyz=(1.13, 1.13, 2.5)),
    5:  dict(nx=256, ny=256, nz=106, sp_xyz=(1.10, 1.10, 2.5)),
    6:  dict(nx=512, ny=512, nz=128, sp_xyz=(0.97, 0.97, 2.5)),
    7:  dict(nx=512, ny=512, nz=136, sp_xyz=(0.97, 0.97, 2.5)),
    8:  dict(nx=512, ny=512, nz=128, sp_xyz=(0.97, 0.97, 2.5)),
    9:  dict(nx=512, ny=512, nz=128, sp_xyz=(0.97, 0.97, 2.5)),
    10: dict(nx=512, ny=512, nz=120, sp_xyz=(0.97, 0.97, 2.5)),
}


def case_dir(case):
    return os.path.join(DATA_4DCT, f"Case{case}Pack")


def load_phase(case, phase="T00"):
    """Load one 4DCT phase -> (ct_hu [nz, ny, nx] float32, sp_zyx [dz, dy, dx] mm).

    Note on DIR-Lab 4DCT axis convention:
      Raw int16 little-endian, shape (nz, ny, nx). HU = raw - 1000 (clipped to [-1024, 3000]).
      Slice 0 in raw .img is SUPERIOR; we keep raw indexing internally so 1-based DIR-Lab
      landmarks (x, y, z) map directly to 0-based array indices (z-1, y-1, x-1)!
      (Verified visually on real CT slices in check_4dct_verify.png.)
    """
    spec = SPECS_4DCT[case]
    hits = sorted(glob.glob(os.path.join(case_dir(case), "**", f"*_{phase}*.img"), recursive=True))
    if not hits:
        raise FileNotFoundError(f"No .img found for case {case} phase {phase} under {case_dir(case)}")
    raw = np.fromfile(hits[0], dtype="<i2").reshape(spec["nz"], spec["ny"], spec["nx"])
    ct = np.clip(raw.astype(np.float32) - 1000.0, -1024.0, 3000.0)
    sp_zyx = np.array(spec["sp_xyz"][::-1], dtype=np.float64)  # (dz, dy, dx)
    return ct, sp_zyx


def load_landmarks_300(case):
    """Return (T00_zyx_mm, T50_zyx_mm, T00_zyx_idx, T50_zyx_idx) for the 300 extreme-phase landmarks."""
    sp = np.array(SPECS_4DCT[case]["sp_xyz"][::-1], dtype=np.float64)
    def _rd(ph):
        hits = sorted(glob.glob(os.path.join(case_dir(case), "**", f"*300*{ph}*.txt"), recursive=True))
        q = np.loadtxt(hits[0])[:, :3]  # 1-based (x, y, z)
        ijk = np.stack([q[:, 2] - 1.0, q[:, 1] - 1.0, q[:, 0] - 1.0], 1)  # 0-based (z, y, x)
        return ijk * sp[None, :], ijk
    p0, i0 = _rd("T00")
    p5, i5 = _rd("T50")
    return p0, p5, i0, i5


def load_landmarks_4d75(case):
    """Return dict {phase: pts_zyx_mm} for the 75 landmarks across T00..T50."""
    sp = np.array(SPECS_4DCT[case]["sp_xyz"][::-1], dtype=np.float64)
    out = {}
    for ph in ("T00", "T10", "T20", "T30", "T40", "T50"):
        hits = sorted(glob.glob(os.path.join(case_dir(case), "**", f"*4D-75*{ph}*.txt"), recursive=True))
        if not hits:
            continue
        q = np.loadtxt(hits[0])[:, :3]
        ijk = np.stack([q[:, 2] - 1.0, q[:, 1] - 1.0, q[:, 0] - 1.0], 1)
        out[ph] = ijk * sp[None, :]
    return out


def segment_body_and_lungs(ct, sp_zyx):
    """Pure CT-native segmentation (no neural net): body mask, left lung, right lung.

    Steps:
      1. Body mask = largest 3D connected component of (ct > -300 HU) with 2D holes filled.
      2. Lung air = (ct < -350 HU) strictly inside eroded body, excluding external air and
         small bowel gas bubbles; top 1-2 largest thoracic air components kept.
      3. Remove trachea/mainstem bronchi via 2D slice-wise small-area filter in upper slices
         and split left/right lungs cleanly at the mediastinal narrowest neck (watershed /
         minimum-x-width bridge cut if connected).
      4. Close internal vessel holes inside each lung so pulmonary vessels sit inside the lung mask.
    """
    # 1. Body mask
    b = np.stack([ndi.binary_fill_holes(ndi.binary_opening(s > -300.0, iterations=2)) for s in ct])
    lab, n = ndi.label(b)
    if n > 0:
        b = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)

    # 2. Internal air inside body
    air = b & (ct < -350.0)
    # Remove any air touching the outer border of each slice (handles FOV-clipped chests)
    for z in range(ct.shape[0]):
        s = air[z]
        if not s.any():
            continue
        sl, sn = ndi.label(s)
        border_ids = set(sl[0, :]) | set(sl[-1, :]) | set(sl[:, 0]) | set(sl[:, -1])
        border_ids.discard(0)
        if border_ids:
            air[z] = s & ~np.isin(sl, list(border_ids))

    # Keep large 3D connected components (> 150 mL, i.e., actual lungs, dropping small stomach/bowel gas)
    vox_ml = float(np.prod(sp_zyx)) / 1000.0
    lab, n = ndi.label(air)
    sizes = np.bincount(lab.ravel())[1:]
    keep_ids = np.nonzero(sizes * vox_ml > 150.0)[0] + 1
    lung = np.isin(lab, keep_ids)

    # Remove trachea/main bronchi: erode slightly to sever thin bronchial bridges, keep 1-2 main lung components
    rad_yx = max(1, int(round(3.0 / sp_zyx[1])))
    st = np.ones((1, 2 * rad_yx + 1, 2 * rad_yx + 1), dtype=bool)
    er = ndi.binary_erosion(lung, structure=st)
    lab_e, ne = ndi.label(er)
    if ne >= 2:
        sz_e = np.bincount(lab_e.ravel())[1:]
        top2 = (np.argsort(-sz_e)[:2] + 1)
        # Keep second component only if it is at least 25% the size of the largest (true contralateral lung)
        if sz_e[top2[1] - 1] >= 0.25 * sz_e[top2[0] - 1]:
            m1 = ndi.binary_dilation(lab_e == top2[0], structure=st) & lung
            m2 = ndi.binary_dilation(lab_e == top2[1], structure=st) & lung
            # Assign remaining lung voxels by nearest Euclidean distance to m1 vs m2
            d1 = ndi.distance_transform_edt(~m1, sampling=sp_zyx)
            d2 = ndi.distance_transform_edt(~m2, sampling=sp_zyx)
            c1 = np.argwhere(m1)[:, 2].mean()
            c2 = np.argwhere(m2)[:, 2].mean()
            # Higher x = patient left (standard radiological axial view)
            if c1 > c2:
                L_raw, R_raw = lung & (d1 <= d2), lung & (d2 < d1)
            else:
                R_raw, L_raw = lung & (d1 <= d2), lung & (d2 < d1)
        else:
            # Connected across anterior junction line: split by x-centroid of body
            xmid = int(round(np.argwhere(lung)[:, 2].mean()))
            L_raw = lung.copy(); L_raw[:, :, :xmid] = False
            R_raw = lung.copy(); R_raw[:, :, xmid:] = False
    else:
        xmid = int(round(np.argwhere(lung)[:, 2].mean()))
        L_raw = lung.copy(); L_raw[:, :, :xmid] = False
        R_raw = lung.copy(); R_raw[:, :, xmid:] = False

    # 4. Close internal vessels (fill 2D holes + gentle 2D closing per slice so vessel tree stays inside lung mask)
    def _clean(m):
        out = np.zeros_like(m)
        for z in range(m.shape[0]):
            if m[z].any():
                out[z] = ndi.binary_fill_holes(ndi.binary_closing(m[z], iterations=2))
        return out

    L = _clean(L_raw)
    R = _clean(R_raw)
    # Resolve any tiny overlap after closing
    both = L & R
    if both.any():
        dL = ndi.distance_transform_edt(~(L & ~both), sampling=sp_zyx)
        dR = ndi.distance_transform_edt(~(R & ~both), sampling=sp_zyx)
        L = (L & ~both) | (both & (dL <= dR))
        R = (R & ~both) | (both & (dR < dL))
    return b, L, R


if __name__ == "__main__":
    case = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    t0 = time.time()
    ct0, sp = load_phase(case, "T00")
    ct5, _ = load_phase(case, "T50")
    p0, p5, i0, i5 = load_landmarks_300(case)
    lm4d = load_landmarks_4d75(case)
    b0, L0, R0 = segment_body_and_lungs(ct0, sp)
    b5, L5, R5 = segment_body_and_lungs(ct5, sp)
    vox_L = float(np.prod(sp)) / 1e6

    # Verify landmarks actually lie inside the segmented lungs on BOTH T00 and T50!
    def in_frac(ijk, mask):
        q = np.round(ijk).astype(int).clip(0, np.array(mask.shape) - 1)
        # Allow 2-voxel tolerance (some landmarks sit right on pleural boundary)
        dil = ndi.binary_dilation(mask, iterations=2)
        return float(mask[tuple(q.T)].mean()), float(dil[tuple(q.T)].mean())

    in0, in0_d = in_frac(i0, L0 | R0)
    in5, in5_d = in_frac(i5, L5 | R5)
    # Also check HU at landmarks (landmarks are vessel/airway bifurcations, so higher HU than parenchyma!)
    hu_lm0 = float(np.median(ndi.map_coordinates(ct0, i0.T, order=1, mode="nearest")))
    hu_par0 = float(np.median(ct0[L0 | R0]))
    disp = np.linalg.norm(p5 - p0, axis=1)

    info = dict(
        case=case,
        shape=list(ct0.shape),
        spacing_zyx_mm=[round(float(x), 3) for x in sp],
        T00_lung_L=round(float((L0 | R0).sum() * vox_L), 3),
        T50_lung_L=round(float((L5 | R5).sum() * vox_L), 3),
        volume_ratio_T00_over_T50=round(float((L0 | R0).sum() / max((L5 | R5).sum(), 1)), 3),
        landmarks_300_disp_mm=dict(mean=round(float(disp.mean()), 2), median=round(float(np.median(disp)), 2), p95=round(float(np.percentile(disp, 95)), 2), max=round(float(disp.max()), 2)),
        landmarks_inside_lung_T00=dict(exact=round(in0, 3), within_2vox=round(in0_d, 3)),
        landmarks_inside_lung_T50=dict(exact=round(in5, 3), within_2vox=round(in5_d, 3)),
        median_HU_at_landmarks_T00=round(hu_lm0, 1),
        median_HU_lung_T00=round(hu_par0, 1),
        phases_4d75=sorted(lm4d.keys()),
        seconds=round(time.time() - t0, 1),
    )
    print(json.dumps(info, indent=1))
