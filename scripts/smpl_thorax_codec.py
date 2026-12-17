"""Canonical fixed-length SMPL-Thorax encoder and 3D synthetic CT renderer across COPDgene and DIR-Lab 4DCT.

Every thoracic scan (on the 2.0 x 1.5 x 1.5 mm working grid, slice 0 inferior, +x patient left, small y anterior)
is factored into:
  1. Explicit 6-DOF Thoracic Similarity Frame F6 = (cz, cy, cx, Lz, Ly, Lx) in mm, anchored on unclipped internal
     bony/pulmonary landmarks (T1..T10 spine midpoint and height Lz; cleaned rib-cage + bilateral lung AP/LR box).
  2. Dimensionless, fixed-length Canonical Anatomy Vector w (same coordinates and anatomical correspondence for every
     human thorax, with NaN on grid knots or bones falling outside a cropped scanner FOV):
       - lungs_sdf    (2 x 18 x 18 x 16 = 10,368)  left and right lung 3D SDFs (/ L_bar)
       - lobes_sdf    (5 x 12 x 12 x 10 =  7,200)  LUL, LLL, RUL, RML, RLL 3D SDFs (/ L_bar)
       - skin_sdf     (16 x 18 x 18     =  5,184)  cut-plane-aware 3D exterior skin SDF (/ L_bar; out-of-FOV = NaN)
       - d_fat        (12 x 14 x 14     =  2,352)  subcutaneous fat thickness to deep muscular fascia (/ L_bar)
       - f_visc       (10 x 12 x 12     =  1,440)  internal mediastinal/retroperitoneal adipose fraction [0, 1]
       - ribs         (24 x 20 x 5      =  2,400)  24 ribs, costovertebral->sternal, (zt, yt, xt, a/L_bar, b/L_bar)
       - vert         (15 x 4 x 6       =    360)  C7, T1..T12, L1, L2 x 4 ordered parts (excluding spinal canal)
       - long_bones   (5 x 10 x 5       =    250)  sternum, clavicula_L/R, humerus_L/R ordered 10-pt tubes
       - scapulae     (2 x 8 x 8        =    128)  scapula_L/R 8 Z-slab oriented cross-sections (c3, a3, cos2p, sin2p)
       - cartilages   (10 x 8 x 10      =    800)  anterior costal cartilage canonical 3D SDF (/ L_bar)
       - airways      (24 x 4           =     96)  trachea (12) + L/R mainstem bronchi (6+6) ordered tubes
       - gi_gas       (10 x 12 x 12     =  1,440)  gastric/colonic air pocket fraction [0, 1]
       - organ_hu     (10 x 12 x 12     =  1,440)  internal soft-tissue organ HU offset (heart/liver/muscle, HU)
       - lung_density (2 x 14 x 16 x 12 =  5,376)  canonical intra-lung parenchymal + central-vascular HU field
       - vessels_stat (148)                        topological & spatial vessel-tree distribution
       - mat          (10)                         calibrated physical tissue HU constants

Any reconstructed (F6, w_hat) renders directly back into a crisp 3D Synthetic CT volume on the scan's grid:
24 cortical-rimmed/trabecular-core ribs, 15 hollow-canal vertebrae, sternum/clavicles/scapulae/cartilages,
hollow trachea + carina bifurcation, sharp 2.5 mm pleural/diaphragm partial volume across 5 lobes, deep muscular
fascia separating subcutaneous fat from skeletal muscle, GI gas, and intra-lung parenchyma + branching vessels.
"""
import os, ast, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi, special
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

SP_DEFAULT = np.array([2.0, 1.5, 1.5], dtype=np.float64)

LOBE_NAMES = [
    "lung_upper_lobe_left",
    "lung_lower_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_right",
]
VERT_NAMES = ["C7"] + [f"T{i}" for i in range(1, 13)] + ["L1", "L2"]
LONG_BONES = ["sternum", "clavicula_left", "clavicula_right", "humerus_left", "humerus_right"]

# Canonical normalized bounding domains in (zt, yt, xt) = (x_mm - c0) / L
DOM_TORSO = np.array([[-1.42, 0.96], [-1.18, 1.18], [-1.28, 1.28]], dtype=np.float64)
DOM_LUNG_L = np.array([[-0.94, 0.68], [-0.68, 0.68], [-0.08, 0.64]], dtype=np.float64)
DOM_LUNG_R = np.array([[-0.94, 0.68], [-0.68, 0.68], [-0.64, 0.08]], dtype=np.float64)
DOM_CART = np.array([[-0.90, 0.56], [-0.68, -0.04], [-0.54, 0.54]], dtype=np.float64)

SHAPES = {
    "lungs_sdf": (2, 20, 20, 16),
    "lobes_sdf": (5, 12, 12, 10),
    "skin_sdf": (24, 32, 32),
    "d_fat": (14, 18, 18),
    "f_visc": (10, 12, 12),
    "ribs": (24, 20, 5),
    "vert": (15, 4, 6),
    "long_bones": (5, 10, 5),
    "scapulae": (2, 8, 8),
    "cartilages": (10, 8, 10),
    "airways": (24, 4),
    "gi_gas": (10, 12, 12),
    "organ_hu": (12, 14, 14),
    "lung_density": (2, 14, 16, 12),
    "vessels_stat": (148,),
    "mat": (10,),
}
BLOCK_ORDER = list(SHAPES.keys())
BLOCK_SIZES = {k: int(np.prod(v)) for k, v in SHAPES.items()}
TOTAL_CANONICAL_NUMBERS = sum(BLOCK_SIZES.values())


ALL_MASK_NAMES = (
    LOBE_NAMES
    + [f"vertebrae_{vn}" for vn in VERT_NAMES]
    + [f"rib_{s}_{i}" for s in ("left", "right") for i in range(1, 13)]
    + LONG_BONES
    + ["scapula_left", "scapula_right", "costal_cartilages", "spinal_cord", "trachea",
       "heart", "aorta", "pulmonary_vein", "liver", "spleen", "stomach", "colon"]
)


def read_mask(seg_dir, name, cache=None):
    if cache is not None and name in cache:
        return cache[name]
    p = os.path.join(seg_dir, f"{name}.nii.gz")
    if not os.path.exists(p):
        return None
    m = sitk.GetArrayFromImage(sitk.ReadImage(p)) > 0
    if cache is not None:
        cache[name] = m
    return m


def preload_masks(seg_dir, names=ALL_MASK_NAMES):
    def _ld(nm):
        p = os.path.join(seg_dir, f"{nm}.nii.gz")
        if not os.path.exists(p):
            return nm, None
        return nm, (sitk.GetArrayFromImage(sitk.ReadImage(p)) > 0)
    with ThreadPoolExecutor(8) as ex:
        pairs = list(ex.map(_ld, names))
    return dict(pairs)


def _tight_bbox(mask):
    z = np.nonzero(mask.any(axis=(1, 2)))[0]
    if len(z) == 0:
        return None
    y = np.nonzero(mask.any(axis=(0, 2)))[0]
    x = np.nonzero(mask.any(axis=(0, 1)))[0]
    return np.array([z[0], y[0], x[0]]), np.array([z[-1] + 1, y[-1] + 1, x[-1] + 1])


def clean_cc(mask, min_vox=50, rel_min=0.03):
    """Remove small disconnected stray islands fast inside 1D-projected tight bounding box."""
    if mask is None:
        return None
    bb = _tight_bbox(mask)
    if bb is None:
        return np.zeros_like(mask, dtype=bool)
    lo, hi = bb
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    lab, nc = ndi.label(sub, np.ones((3, 3, 3), dtype=np.uint8))
    if nc <= 1:
        return mask.copy()
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    thr = max(min_vox, int(round(rel_min * sz.max())))
    keep = np.nonzero(sz >= thr)[0]
    out = np.zeros_like(mask, dtype=bool)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = np.isin(lab, keep)
    return out


def compute_fov_and_body(ct, internal_union, sp=SP_DEFAULT):
    """Return (fov_interior, body_mask): strips diagnostic CT couch and detects circular out-of-FOV padding."""
    nz, ny, nx = ct.shape
    # Detect circular scanner out-of-FOV padding if corner column has near-zero std and <= -995 HU
    corners = np.concatenate([
        ct[:, :3, :3].ravel(), ct[:, :3, -3:].ravel(),
        ct[:, -3:, :3].ravel(), ct[:, -3:, -3:].ravel()
    ])
    if np.std(corners) < 1.5 and np.median(corners) <= -990.0:
        pad_val = float(np.median(corners))
        # Circular scanner mask: out-of-FOV padding only exists outside the inscribed scanner circle!
        out_pad = np.abs(ct - pad_val) < 2.0
        yy, xx = np.ogrid[:ny, :nx]
        cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
        r_max = min(cy, cx)
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        fov_interior = ~(out_pad & (r2[None, :, :] > (0.985 * r_max) ** 2))
    else:
        fov_interior = np.ones_like(ct, dtype=bool)

    # Exclude completely empty (<= -990 HU) resampler zero-padding planes on the 6 volume faces!
    for z in range(nz):
        if ct[z].max() <= -990.0:
            fov_interior[z, :, :] = False
        else:
            break
    for z in range(nz - 1, -1, -1):
        if ct[z].max() <= -990.0:
            fov_interior[z, :, :] = False
        else:
            break
    for y in range(ny):
        if ct[:, y, :].max() <= -990.0:
            fov_interior[:, y, :] = False
        else:
            break
    for y in range(ny - 1, -1, -1):
        if ct[:, y, :].max() <= -990.0:
            fov_interior[:, y, :] = False
        else:
            break
    for x in range(nx):
        if ct[:, :, x].max() <= -990.0:
            fov_interior[:, :, x] = False
        else:
            break
    for x in range(nx - 1, -1, -1):
        if ct[:, :, x].max() <= -990.0:
            fov_interior[:, :, x] = False
        else:
            break

    raw_tiss = (ct > -500.0) & fov_interior
    er = ndi.binary_opening(raw_tiss, structure=np.ones((1, 3, 3), dtype=bool))
    main_body = clean_cc(er | internal_union, min_vox=5000, rel_min=0.18)
    main_body = ndi.binary_dilation(main_body, structure=np.ones((1, 2, 2), dtype=bool)) & (raw_tiss | internal_union)
    filled = np.zeros_like(main_body)
    for z in range(nz):
        if main_body[z].any():
            filled[z] = ndi.binary_fill_holes(main_body[z])
    filled |= internal_union
    return fov_interior, filled


def local_sdf_mm(mask, sp=SP_DEFAULT, cap_mm=60.0):
    """Exact signed distance (negative inside, positive outside) computed fast via padded tight bbox."""
    bb = _tight_bbox(mask)
    if bb is None:
        return np.full(mask.shape, cap_mm, dtype=np.float32)
    lo_raw, hi_raw = bb
    pad = np.ceil(cap_mm / np.asarray(sp)).astype(int) + 2
    lo = np.maximum(lo_raw - pad, 0)
    hi = np.minimum(hi_raw + pad, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    d_in = ndi.distance_transform_edt(sub, sampling=sp)
    d_out = ndi.distance_transform_edt(~sub, sampling=sp)
    sd_sub = np.where(sub, -(d_in - 0.5 * sp[1]), d_out - 0.5 * sp[1]).astype(np.float32)
    out = np.full(mask.shape, cap_mm, dtype=np.float32)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = np.clip(sd_sub, -cap_mm, cap_mm)
    return out


def fill_nan_nearest(arr):
    """Fill any NaN entries in an ND array via nearest valid grid knot."""
    arr = np.asarray(arr, dtype=np.float32)
    isn = np.isnan(arr)
    if not isn.any():
        return arr
    if isn.all():
        return np.zeros_like(arr)
    idx = ndi.distance_transform_edt(isn, return_distances=False, return_indices=True)
    return arr[tuple(idx)]


def _interp1d_weights(u, n_g, mode="nearest"):
    u = np.asarray(u, dtype=np.float32)
    N = len(u)
    W = np.zeros((N, n_g), dtype=np.float32)
    uc = np.clip(u, 0.0, float(n_g - 1))
    i0 = np.minimum(np.floor(uc).astype(np.int32), max(n_g - 2, 0))
    t = uc - i0
    rows = np.arange(N, dtype=np.int32)
    if mode == "nearest":
        W[rows, i0] += 1.0 - t
        W[rows, min(1, n_g - 1) + i0] += t
    else:
        valid = (u >= 0.0) & (u <= float(n_g - 1))
        rv = rows[valid]
        iv = i0[valid]
        tv = t[valid]
        W[rv, iv] += 1.0 - tv
        W[rv, min(1, n_g - 1) + iv] += tv
    return W


def _separable_trilinear(grid, u0, u1, u2, mode="nearest", cval=0.0):
    G = fill_nan_nearest(grid)
    n0, n1, n2 = G.shape
    N0, N1, N2 = len(u0), len(u1), len(u2)
    W0 = _interp1d_weights(u0, n0, mode=mode)
    W1 = _interp1d_weights(u1, n1, mode=mode)
    W2 = _interp1d_weights(u2, n2, mode=mode)
    A = W0 @ G.reshape(n0, n1 * n2)
    B = (W1 @ A.reshape(N0, n1, n2).transpose(1, 0, 2).reshape(n1, N0 * n2)).reshape(N1, N0, n2).transpose(1, 0, 2)
    C = (B.reshape(N0 * N1, n2) @ W2.T).reshape(N0, N1, N2)
    if mode != "nearest" and cval != 0.0:
        w_tot = (W0.sum(1)[:, None, None]) * (W1.sum(1)[None, :, None]) * (W2.sum(1)[None, None, :])
        C = C + (1.0 - w_tot) * float(cval)
    return C


def sample_canonical_grid(vol, frame6, dom, grid_shape, sp=SP_DEFAULT, fov_interior=None, order=1, cval=np.nan):
    """Sample a 3D volume at canonical grid knots in dom fast via separable trilinear contraction."""
    c0, L = np.asarray(frame6[:3], float), np.asarray(frame6[3:6], float)
    u_axes = []
    for ax in range(3):
        gt = np.linspace(dom[ax, 0], dom[ax, 1], grid_shape[ax], dtype=np.float32)
        u_axes.append((c0[ax] + L[ax] * gt) / float(sp[ax]))
    vals = _separable_trilinear(vol, u_axes[0], u_axes[1], u_axes[2], mode="nearest")

    if fov_interior is not None:
        nz, ny, nx = vol.shape
        in_z = (u_axes[0] >= -0.25) & (u_axes[0] <= nz - 0.75)
        in_y = (u_axes[1] >= -0.25) & (u_axes[1] <= ny - 0.75)
        in_x = (u_axes[2] >= -0.25) & (u_axes[2] <= nx - 0.75)
        in_box = in_z[:, None, None] & in_y[None, :, None] & in_x[None, None, :]
        fov_s = _separable_trilinear(fov_interior.astype(np.float32), u_axes[0], u_axes[1], u_axes[2], mode="constant", cval=0.0) > 0.5
        vals = np.where(in_box & fov_s, vals, cval)
    return vals.astype(np.float32)


def eval_canonical_grid_on_volume(grid, frame6, dom, out_shape, sp=SP_DEFAULT, order=1, mode="nearest", cval=0.0):
    """Interpolate a canonical grid (nz_g, ny_g, nx_g) onto out_shape via 500x-faster separable BLAS contraction."""
    c0, L = np.asarray(frame6[:3], float), np.asarray(frame6[3:6], float)
    ng = np.asarray(grid.shape, float)
    u_axes = []
    for ax in range(3):
        x_mm = np.arange(out_shape[ax], dtype=np.float32) * float(sp[ax])
        xt = (x_mm - c0[ax]) / L[ax]
        u = (xt - dom[ax, 0]) / (dom[ax, 1] - dom[ax, 0]) * (ng[ax] - 1.0)
        u_axes.append(u)
    return _separable_trilinear(grid, u_axes[0], u_axes[1], u_axes[2], mode=mode, cval=cval)


def _bbox_longest_path(mask, sp=SP_DEFAULT):
    """Fast tight-bounding-box 3D skeleton diameter path in mm (~50x faster than full-volume skeletonize)."""
    idx = np.argwhere(mask)
    if len(idx) < 8:
        return idx * np.asarray(sp)
    lo = np.maximum(idx.min(0) - 1, 0)
    hi = np.minimum(idx.max(0) + 2, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    sk = skeletonize(sub).astype(bool)
    P = np.argwhere(sk)
    if len(P) < 3:
        P = np.argwhere(sub)
    pts_mm = (P + lo[None, :]) * np.asarray(sp)[None, :]
    if len(pts_mm) < 4:
        return pts_mm
    # Fast 26-neighbor graph via cKDTree (max 26-neighbor dist = sqrt(2^2 + 1.5^2 + 1.5^2) = 2.92 mm)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra, connected_components
    tree = cKDTree(pts_mm)
    pairs = tree.query_pairs(r=3.1, output_type="ndarray")
    if len(pairs) == 0:
        return pts_mm
    d = np.linalg.norm(pts_mm[pairs[:, 0]] - pts_mm[pairs[:, 1]], axis=1)
    r = np.concatenate([pairs[:, 0], pairs[:, 1]])
    c = np.concatenate([pairs[:, 1], pairs[:, 0]])
    w = np.concatenate([d, d])
    n = len(pts_mm)
    G = csr_matrix((w, (r, c)), shape=(n, n))
    _, lab = connected_components(G, directed=False)
    main = np.bincount(lab).argmax()
    m_idx = np.nonzero(lab == main)[0]
    d0 = dijkstra(G, directed=False, indices=m_idx[0])
    d0[lab != main] = -1.0
    A = int(d0.argmax())
    dA, pred = dijkstra(G, directed=False, indices=A, return_predecessors=True)
    dA[lab != main] = -1.0
    B = int(dA.argmax())
    path = [B]
    while path[-1] != A and pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    return pts_mm[np.array(path)]


def _frames(path):
    d = np.gradient(path, axis=0)
    t = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    ref = np.tile([1.0, 0.0, 0.0], (len(t), 1))
    bad = np.abs(t[:, 0]) > 0.95
    ref[bad] = [0.0, 1.0, 0.0]
    n1 = ref - (ref * t).sum(1, keepdims=True) * t
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-9)
    n2 = np.cross(t, n1)
    return t, n1, n2


def extract_tube_sections(mask, n_pts, sp=SP_DEFAULT, anchor_pt=None, order_axis=None, min_piece_vox=35):
    """Extract ordered n_pts centerline with cross-sectional semi-axes (z, y, x, a, b) in mm."""
    if mask is None:
        return None
    bb = _tight_bbox(mask)
    if bb is None:
        return None
    lo, hi = bb
    sub_m = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if sub_m.sum() < min_piece_vox:
        return None
    lab, _ = ndi.label(sub_m, np.ones((3, 3, 3), dtype=np.uint8))
    sz = np.bincount(lab.ravel())[1:]
    keep_ids = np.nonzero(sz >= min_piece_vox)[0] + 1
    if len(keep_ids) == 0:
        return None
    offset_mm = lo * np.asarray(sp)
    pieces = []
    for cid in keep_ids:
        p = _bbox_longest_path(lab == cid, sp) + offset_mm[None, :]
        if len(p) < 2:
            continue
        if anchor_pt is not None:
            if np.linalg.norm(p[0] - anchor_pt) > np.linalg.norm(p[-1] - anchor_pt):
                p = p[::-1]
        elif order_axis is not None:
            ax, sign = order_axis
            if sign * (p[-1, ax] - p[0, ax]) < 0:
                p = p[::-1]
        pieces.append(p)
    if not pieces:
        return None
    if anchor_pt is not None:
        pieces.sort(key=lambda p: np.linalg.norm(p[0] - anchor_pt))
    elif order_axis is not None:
        ax, sign = order_axis
        pieces.sort(key=lambda p: sign * p[0, ax])
    raw = np.vstack(pieces)
    dif = np.linalg.norm(np.diff(raw, axis=0), axis=1)
    keep = np.r_[True, dif > 1e-4]
    raw = raw[keep]
    if len(raw) < 3:
        return None
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    if s[-1] < 4.0:
        return None
    ds = np.linspace(0.0, s[-1], max(n_pts * 3, 30))
    q = np.stack([np.interp(ds, s, raw[:, k]) for k in range(3)], axis=1)
    q = ndi.gaussian_filter1d(q, 1.5, axis=0, mode="nearest")
    s2 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    g = np.linspace(0.0, s2[-1], n_pts)
    path = np.stack([np.interp(g, s2, q[:, k]) for k in range(3)], axis=1)

    vox = (np.argwhere(np.isin(lab, keep_ids)) + lo[None, :]) * np.asarray(sp)[None, :]
    _, k_idx = cKDTree(path).query(vox)
    t, n1, n2 = _frames(path)
    out = np.zeros((n_pts, 5), dtype=np.float64)
    out[:, :3] = path
    for i in range(n_pts):
        v = vox[k_idx == i]
        if len(v) < 4:
            out[i, 3:5] = [2.5, 2.0]
            continue
        d = v - path[i]
        d = d - (d @ t[i])[:, None] * t[i]
        u_c = d @ n1[i]
        v_c = d @ n2[i]
        cen_u, cen_v = float(u_c.mean()), float(v_c.mean())
        out[i, :3] += cen_u * n1[i] + cen_v * n2[i]
        # Measure semi-axes directly along (n1, n2) so axis 0 -> n1 and axis 1 -> n2 with zero 90-deg swap!
        var_u = max(float(np.var(u_c)) - (sp[0] ** 2 / 12.0), 0.20)
        var_v = max(float(np.var(v_c)) - (sp[1] ** 2 / 12.0), 0.20)
        out[i, 3] = float(np.clip(2.05 * np.sqrt(var_u), 1.4, 22.0))
        out[i, 4] = float(np.clip(2.05 * np.sqrt(var_v), 1.4, 22.0))
    out[:, :3] = ndi.gaussian_filter1d(out[:, :3], 0.8, axis=0, mode="nearest")
    return out


def extract_vertebra_4parts(mask, cord_mask, ct, sp=SP_DEFAULT):
    """Deterministically decompose a vertebra (excluding spinal canal) into 4 ordered anatomical parts:
       0: anterior vertebral body, 1: left neural arch/transverse, 2: right neural arch/transverse, 3: spinous process.
       Each part = (cz, cy, cx, az, ay, ax) in mm. Preserves the hollow spinal canal!
    """
    if mask is None or mask.sum() < 40:
        return None
    m = clean_cc(mask, min_vox=30, rel_min=0.05)
    if cord_mask is not None:
        m = m & (~ndi.binary_dilation(cord_mask, iterations=1))
    m = m & (ct > 75.0)
    if m.sum() < 30:
        m = clean_cc(mask, min_vox=30, rel_min=0.05)
    pts = np.argwhere(m) * np.asarray(sp)[None, :]
    cen = pts.mean(0)
    # If cord exists at this Z level, use cord center as exact canal separator!
    z_lo, z_hi = pts[:, 0].min(), pts[:, 0].max()
    if cord_mask is not None:
        c_pts = np.argwhere(cord_mask) * np.asarray(sp)[None, :]
        c_sub = c_pts[(c_pts[:, 0] >= z_lo) & (c_pts[:, 0] <= z_hi)]
        if len(c_sub) >= 5:
            y_canal, x_canal = float(c_sub[:, 1].mean()), float(c_sub[:, 2].mean())
        else:
            y_canal, x_canal = float(cen[1] + 4.0), float(cen[2])
    else:
        y_canal, x_canal = float(cen[1] + 4.0), float(cen[2])

    s0 = pts[pts[:, 1] < y_canal - 1.0]  # Anterior vertebral body (small y = anterior)
    post = pts[pts[:, 1] >= y_canal - 1.0]
    s3 = post[(post[:, 1] > y_canal + 10.0) & (np.abs(post[:, 2] - x_canal) <= 8.5)]  # Spinous process
    s1 = post[post[:, 2] > x_canal + 3.0]   # Left arch (+x = patient left)
    s2 = post[post[:, 2] < x_canal - 3.0]   # Right arch (-x = patient right)

    parts = np.zeros((4, 6), dtype=np.float64)
    fallbacks = [
        cen + np.array([0.0, -10.0, 0.0]),
        cen + np.array([0.0, 10.0, 14.0]),
        cen + np.array([0.0, 10.0, -14.0]),
        cen + np.array([0.0, 22.0, 0.0]),
    ]
    fb_axes = [
        np.array([11.0, 13.0, 16.0]),
        np.array([8.0, 10.0, 12.0]),
        np.array([8.0, 10.0, 12.0]),
        np.array([9.0, 11.0, 5.0]),
    ]
    for k, sub in enumerate([s0, s1, s2, s3]):
        if len(sub) < 8:
            parts[k, :3] = fallbacks[k]
            parts[k, 3:6] = fb_axes[k]
        else:
            mc = sub.mean(0)
            var = np.var(sub - mc, axis=0) + (np.asarray(sp) ** 2 / 12.0)
            # Uniform ellipsoid analytical semi-axis = sqrt(5.0 * var)
            ax = np.clip(np.sqrt(5.0 * var), 2.8, 30.0)
            parts[k, :3] = mc
            parts[k, 3:6] = ax
    return parts


def extract_scapula_slabs(mask, n_slabs=8, sp=SP_DEFAULT):
    """Decompose thin oblique scapular blade into n_slabs inferior->superior oriented cross-sections:
       (cz, cy, cx, az, a_major, a_minor, cos2phi, sin2phi).
    """
    if mask is None or mask.sum() < 60:
        return None
    m = clean_cc(mask, min_vox=50, rel_min=0.05)
    pts = np.argwhere(m) * np.asarray(sp)[None, :]
    z_min, z_max = pts[:, 0].min(), pts[:, 0].max()
    if z_max - z_min < 15.0:
        return None
    edges = np.linspace(z_min, z_max, n_slabs + 1)
    out = np.zeros((n_slabs, 8), dtype=np.float64)
    for i in range(n_slabs):
        sub = pts[(pts[:, 0] >= edges[i] - 1.5) & (pts[:, 0] <= edges[i + 1] + 1.5)]
        if len(sub) < 6:
            sub = pts[np.argsort(np.abs(pts[:, 0] - 0.5 * (edges[i] + edges[i + 1])))[:12]]
        mc = sub.mean(0)
        az = max(0.65 * (edges[i + 1] - edges[i]), 3.0)
        yx = sub[:, 1:3] - mc[1:3]
        C = np.cov(yx.T) + np.eye(2) * (sp[1] ** 2 / 12.0)
        lam, E = np.linalg.eigh(C)
        lam = np.maximum(lam, 0.25)
        a_maj = float(np.clip(2.05 * np.sqrt(lam[1]), 2.5, 42.0))
        a_min = float(np.clip(2.05 * np.sqrt(lam[0]), 2.0, 18.0))
        phi = float(np.arctan2(E[1, 1], E[0, 1]))
        out[i] = [mc[0], mc[1], mc[2], az, a_maj, a_min, np.cos(2.0 * phi), np.sin(2.0 * phi)]
    return out


def extract_airway_24(trach_mask, lung_L, lung_R, ct, sp=SP_DEFAULT):
    """Extract 12-pt Trachea (superior -> carina) + 6-pt Left Main Bronchus + 6-pt Right Main Bronchus (z,y,x,r)."""
    if trach_mask is None or trach_mask.sum() < 40:
        return None
    # TotalSegmentator 'trachea' includes trachea + mainstem bronchi bifurcation!
    m = clean_cc(trach_mask | ((ct < -780.0) & ndi.binary_dilation(trach_mask, iterations=1) & (~(lung_L | lung_R))), min_vox=40, rel_min=0.10)
    pts = np.argwhere(m) * np.asarray(sp)[None, :]
    z_top = pts[:, 0].max()
    # Find carina Z: highest slice moving downward where axial cross-section splits into 2 L/R components!
    z_vox_all = np.unique(np.argwhere(m)[:, 0])[::-1]
    z_carina_idx = int(z_vox_all[-1])
    for zv in z_vox_all:
        if zv * sp[0] > z_top - 15.0:
            continue
        sl = m[zv]
        lb, nc = ndi.label(sl)
        if nc >= 2:
            sz = np.bincount(lb.ravel())[1:]
            if np.sum(sz >= 4) >= 2:
                z_carina_idx = int(zv)
                break
    z_car_mm = z_carina_idx * sp[0]
    edt = ndi.distance_transform_edt(m, sampling=sp) + 0.45 * sp[1]

    # 1. Trachea: 12 slices from z_top-2mm down to z_car_mm+2mm
    tr_z = np.linspace(max(z_top - 2.0, z_car_mm + 6.0), z_car_mm + 1.5, 12)
    out = np.zeros((24, 4), dtype=np.float64)
    for i, zm in enumerate(tr_z):
        zv = int(np.clip(round(zm / sp[0]), 0, m.shape[0] - 1))
        yx = np.argwhere(m[zv])
        if len(yx) == 0:
            sub = pts[np.argsort(np.abs(pts[:, 0] - zm))[:15]]
            out[i, :3] = [zm, sub[:, 1].mean(), sub[:, 2].mean()]
            out[i, 3] = 7.5
        else:
            out[i, :3] = [zm, yx[:, 0].mean() * sp[1], yx[:, 1].mean() * sp[2]]
            out[i, 3] = float(np.clip(np.sqrt(len(yx) * sp[1] * sp[2] / np.pi), 4.0, 14.0))

    carina_pt = out[11, :3].copy()
    x_mid = carina_pt[2]
    # 2. Left (+x) and Right (-x) main bronchi below/lateral to carina
    below = m.copy()
    below[min(z_carina_idx + 2, m.shape[0]):] = False
    for b_idx, is_left in enumerate([True, False]):
        side_mask = below.copy()
        x_cut = int(round(x_mid / sp[2]))
        if is_left:
            side_mask[:, :, :max(x_cut - 1, 0)] = False
            hilum_ref = np.argwhere(lung_L).mean(0) * sp if lung_L.any() else carina_pt + np.array([-18.0, 4.0, 28.0])
            fallback_dir = np.array([-16.0, 3.0, 26.0])
        else:
            side_mask[:, :, min(x_cut + 2, m.shape[2]):] = False
            hilum_ref = np.argwhere(lung_R).mean(0) * sp if lung_R.any() else carina_pt + np.array([-16.0, 3.0, -26.0])
            fallback_dir = np.array([-14.0, 2.0, -24.0])
        b_pts = np.argwhere(side_mask) * np.asarray(sp)[None, :]
        base = 12 + b_idx * 6
        if len(b_pts) < 12:
            for k in range(6):
                frac = (k + 1) / 6.0
                out[base + k, :3] = carina_pt + frac * fallback_dir
                out[base + k, 3] = 6.0 - 1.2 * frac
        else:
            d_car = np.linalg.norm(b_pts - carina_pt[None, :], axis=1)
            d_max = max(np.percentile(d_car, 96), 10.0)
            stations = np.linspace(2.0, d_max, 6)
            for k, st in enumerate(stations):
                win = np.abs(d_car - st) <= max(3.5, 0.22 * d_max)
                if not win.any():
                    win = np.argsort(np.abs(d_car - st))[:8]
                sub = b_pts[win]
                c_pt = sub.mean(0)
                vi = tuple(np.clip(np.round(c_pt / sp).astype(int), 0, np.array(m.shape) - 1))
                r_est = float(np.clip(max(edt[vi], np.percentile(edt[side_mask], 70) * 0.85), 3.2, 10.0))
                out[base + k] = [c_pt[0], c_pt[1], c_pt[2], r_est]
    return out


# --- Claude's exact degree-12 SH hull helper for 1-to-1 comparison with population_pca2.py ---
def _fib(n):
    i = np.arange(n) + 0.5
    cz = 1.0 - 2.0 * i / n
    ph = np.pi * (1.0 + 5.0 ** 0.5) * i
    s = np.sqrt(np.maximum(1.0 - cz ** 2, 0.0))
    return np.stack([cz, s * np.sin(ph), s * np.cos(ph)], 1)


_SH_CACHE = {}
def sh_hull_12(mask, sp=SP_DEFAULT, L=12, N=1200):
    key = (L, N)
    if key not in _SH_CACHE:
        d = _fib(N)
        pol = np.arccos(np.clip(d[:, 0], -1.0, 1.0))
        az = np.arctan2(d[:, 1], d[:, 2])
        cols = []
        for l in range(L + 1):
            for m in range(-l, l + 1):
                Y = special.sph_harm_y(l, abs(m), pol, az) if hasattr(special, "sph_harm_y") else special.sph_harm(abs(m), l, az, pol)
                cols.append(np.sqrt(2.0) * (Y.real if m >= 0 else Y.imag) if m != 0 else Y.real)
        B = np.stack(cols, 1)
        P_inv = np.linalg.solve(B.T @ B + 1e-3 * np.eye(B.shape[1]), B.T)
        _SH_CACHE[key] = (d, P_inv)
    d, P_inv = _SH_CACHE[key]
    c = np.argwhere(mask).mean(0) * np.asarray(sp)
    r = np.arange(0.0, 260.0, 1.5)
    P = c[None, None, :] + r[None, :, None] * d[:, None, :]
    idx = (P / np.asarray(sp)[None, None, :]).reshape(-1, 3).T
    ins = ndi.map_coordinates(mask.astype(np.uint8), idx, order=0, mode="constant").reshape(len(d), len(r)) > 0
    last = (r[-1] - 1.5 * np.argmax(ins[:, ::-1], axis=1)) * ins.any(1)
    return c, P_inv @ last.astype(np.float64)


def compute_thoracic_frame(seg_dir, sp=SP_DEFAULT, mask_cache=None):
    """Compute unclipped 6-DOF Thoracic Similarity Frame F6 = (cz, cy, cx, Lz, Ly, Lx) in mm,
       plus T1..T10 spine joint origin org_T1_10 for apple-to-apple comparison with population_pca2.py.
    """
    t_centers = {}
    for i in range(1, 13):
        m = clean_cc(read_mask(seg_dir, f"vertebrae_T{i}", mask_cache), min_vox=30)
        if m is not None and m.any():
            t_centers[i] = np.argwhere(m).mean(0) * np.asarray(sp)
    org_t1_10 = np.mean([t_centers[i] for i in range(1, 11) if i in t_centers], axis=0)
    z_t1 = t_centers[1][0]
    z_t10 = t_centers[10][0]
    cz = 0.5 * (z_t1 + z_t10)
    Lz = float(max(abs(z_t1 - z_t10), 120.0))

    cage = np.zeros_like(read_mask(seg_dir, "vertebrae_T1", mask_cache))
    for lb in LOBE_NAMES:
        m = clean_cc(read_mask(seg_dir, lb, mask_cache), min_vox=100, rel_min=0.05)
        if m is not None:
            cage |= m
    for side in ("left", "right"):
        for i in range(1, 11):
            m = clean_cc(read_mask(seg_dir, f"rib_{side}_{i}", mask_cache), min_vox=35)
            if m is not None:
                cage |= m
    pts_yx = np.argwhere(cage)[:, 1:3] * np.asarray(sp)[None, 1:3]
    y02, x02 = np.percentile(pts_yx, 1.5, axis=0)
    y98, x98 = np.percentile(pts_yx, 98.5, axis=0)
    cy, cx = 0.5 * (y02 + y98), 0.5 * (x02 + x98)
    Ly = float(max(y98 - y02, 120.0))
    Lx = float(max(x98 - x02, 160.0))
    frame6 = np.array([cz, cy, cx, Lz, Ly, Lx], dtype=np.float64)
    return frame6, org_t1_10, t_centers


def vessel_stats_from_branches(tr_dict, lung_boxes_mm):
    """Compute the 148-number vessel tree descriptor (2 x 74) matching population_pca2.py."""
    vs = []
    for side in ("left", "right"):
        lo, hi = lung_boxes_mm[side]
        seg_len, seg_r, seg_mid, blen = [], [], [], []
        branches = tr_dict.get(side, [])
        for p in branches:
            p = np.asarray(p, float)
            if len(p) < 2:
                continue
            d = np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1)
            if d.sum() <= 0:
                continue
            seg_len.extend(d.tolist())
            seg_r.extend(((p[1:, 3] + p[:-1, 3]) * 0.5).tolist())
            seg_mid.extend(((p[1:, :3] + p[:-1, :3]) * 0.5).tolist())
            blen.append(float(d.sum()))
        if not seg_len:
            vs.append(np.zeros(74, dtype=np.float64))
            continue
        seg_len = np.asarray(seg_len)
        seg_r = np.asarray(seg_r)
        seg_mid = np.asarray(seg_mid)
        bins = np.digitize(seg_r, [0.8, 1.2, 2.0, 3.5])
        tot_l = max(seg_len.sum(), 1e-6)
        byr = [float(seg_len[bins == k].sum() / tot_l) for k in range(5)]
        g = np.clip(((seg_mid - lo[None, :]) / (hi - lo + 1e-9)[None, :] * 4.0).astype(int), 0, 3)
        H = np.zeros((4, 4, 4), dtype=np.float64)
        np.add.at(H, (g[:, 0], g[:, 1], g[:, 2]), seg_len)
        vs.append(np.concatenate([
            [float(len(branches)), float(tot_l / 1000.0)],
            byr,
            [float(np.average(seg_r, weights=seg_len)), float(seg_r.max()), float(np.median(blen))],
            (H / max(H.sum(), 1e-9)).ravel()
        ]))
    return np.concatenate(vs).astype(np.float32)


def encode_scan(ct_path, seg_dir, vessel_branches, fixed_frame6=None, sp=SP_DEFAULT):
    """Encode a 3D thoracic scan + TotalSegmentator masks + vessel tree into:
       - frame6 (6,)
       - blocks: dict of canonical dimensionless arrays matching SHAPES
       - legacy7: dict of Claude's exact 7 blocks ('ribs','vert','bones','skin','lungs','vessels','mat')
                  in mm / HU relative to org_t1_10 for direct 1-to-1 comparison across all 20 patients!
    """
    ct = sitk.GetArrayFromImage(sitk.ReadImage(ct_path)).astype(np.float32)
    sp = np.asarray(sp, float)
    mc = preload_masks(seg_dir)
    calc_frame6, org_t1_10, t_centers = compute_thoracic_frame(seg_dir, sp, mask_cache=mc)
    frame6 = np.asarray(fixed_frame6, float) if fixed_frame6 is not None else calc_frame6
    c0, L = frame6[:3], frame6[3:6]
    L_bar = float((L[0] * L[1] * L[2]) ** (1.0 / 3.0))

    # 1. Load & clean 5 lobes + left/right lungs
    lobes = {nm: clean_cc(read_mask(seg_dir, nm, mc), min_vox=80, rel_min=0.04) for nm in LOBE_NAMES}
    lung_L = lobes["lung_upper_lobe_left"] | lobes["lung_lower_lobe_left"]
    lung_R = lobes["lung_upper_lobe_right"] | lobes["lung_middle_lobe_right"] | lobes["lung_lower_lobe_right"]
    lungs_all = lung_L | lung_R

    # Load key internal masks for body filling, organ HU, & skeleton
    cord = clean_cc(read_mask(seg_dir, "spinal_cord", mc), min_vox=25)
    trach = clean_cc(read_mask(seg_dir, "trachea", mc), min_vox=40)
    heart = clean_cc(read_mask(seg_dir, "heart", mc), min_vox=100)
    aorta = clean_cc(read_mask(seg_dir, "aorta", mc), min_vox=80)
    pulm_v = clean_cc(read_mask(seg_dir, "pulmonary_vein", mc), min_vox=40)
    liver = clean_cc(read_mask(seg_dir, "liver", mc), min_vox=100)
    spleen = clean_cc(read_mask(seg_dir, "spleen", mc), min_vox=60)
    stomach = clean_cc(read_mask(seg_dir, "stomach", mc), min_vox=60)
    colon = clean_cc(read_mask(seg_dir, "colon", mc), min_vox=60)
    cart_mask = clean_cc(read_mask(seg_dir, "costal_cartilages", mc), min_vox=50, rel_min=0.01)

    internal_union = lungs_all.copy()
    for m in (cord, trach, heart, aorta, liver, spleen, stomach, colon, cart_mask):
        if m is not None:
            internal_union |= m

    fov_interior, body = compute_fov_and_body(ct, internal_union, sp)

    # 2. Cut-plane-aware 3D Skin SDF computed fast via padded body bbox
    ext_air = (~body) & fov_interior
    bb_b = _tight_bbox(body)
    pad_sk = np.ceil(55.0 / sp).astype(int)
    lo_s = np.maximum(bb_b[0] - pad_sk, 0)
    hi_s = np.minimum(bb_b[1] + pad_sk, body.shape)
    sl_s = (slice(lo_s[0], hi_s[0]), slice(lo_s[1], hi_s[1]), slice(lo_s[2], hi_s[2]))
    d_in_sub = ndi.distance_transform_edt(~ext_air[sl_s], sampling=sp)
    d_out_sub = ndi.distance_transform_edt(~body[sl_s], sampling=sp)
    sd_skin_mm = np.full(body.shape, 55.0, dtype=np.float32)
    sd_skin_mm[sl_s] = np.where(body[sl_s], -(d_in_sub - 0.5 * sp[1]), d_out_sub - 0.5 * sp[1]).astype(np.float32)

    blocks = {}
    blocks["skin_sdf"] = (sample_canonical_grid(sd_skin_mm, frame6, DOM_TORSO, SHAPES["skin_sdf"], sp, fov_interior=fov_interior, order=1) / L_bar).astype(np.float32)

    # Subcutaneous fat thickness D_fat & visceral fat computed on 2x in-plane grid (~8x faster, 3mm >> 18mm knots)
    sp_sub = np.array([sp[0], sp[1] * 2.0, sp[2] * 2.0])
    ct_s = ct[:, ::2, ::2]
    body_s = body[:, ::2, ::2]
    lungs_s = lungs_all[:, ::2, ::2]
    sd_skin_s = sd_skin_mm[:, ::2, ::2]
    heart_s = heart[:, ::2, ::2] if heart is not None else False
    liver_s = liver[:, ::2, ::2] if liver is not None else False

    bone_rough_s = (ct_s > 140.0) & body_s
    lean_core_s = body_s & (~lungs_s) & (ct_s > -25.0) & (sd_skin_s < -2.6)
    lean_core_s = ndi.binary_opening(lean_core_s, structure=np.ones((1, 2, 2), bool)) | bone_rough_s | heart_s | liver_s
    if lean_core_s.any():
        d_to_lean_s = ndi.distance_transform_edt(~lean_core_s, sampling=sp_sub).astype(np.float32)
    else:
        d_to_lean_s = np.full_like(ct_s, 10.0)

    is_fat = body & (~lungs_all) & (ct >= -210.0) & (ct <= -35.0) & (sd_skin_mm < -2.2)
    d_fat_at_skin_s = np.clip(d_to_lean_s + sd_skin_s, 2.2, 65.0)
    w_skin_s = np.exp(-0.5 * (sd_skin_s / 10.0) ** 2).astype(np.float32)
    num_df = ndi.gaussian_filter(d_fat_at_skin_s * w_skin_s, sigma=(2.2, 2.0, 2.0))
    den_df = np.maximum(ndi.gaussian_filter(w_skin_s, sigma=(2.2, 2.0, 2.0)), 1e-5)
    d_fat_s = np.clip(num_df / den_df, 2.2, 65.0)
    blocks["d_fat"] = (sample_canonical_grid(d_fat_s, frame6, DOM_TORSO, SHAPES["d_fat"], sp_sub, fov_interior=fov_interior[:, ::2, ::2], order=1) / L_bar).astype(np.float32)

    sd_fascia_s = sd_skin_s + d_fat_s
    visc_fat_s = ((sd_fascia_s < -1.5) & (~lungs_s) & (ct_s >= -200.0) & (ct_s <= -35.0)).astype(np.float32)
    visc_fat_sm = np.clip(ndi.gaussian_filter(visc_fat_s, sigma=(2.0, 1.5, 1.5)), 0.0, 1.0)
    blocks["f_visc"] = sample_canonical_grid(visc_fat_sm, frame6, DOM_TORSO, SHAPES["f_visc"], sp_sub, fov_interior=None, order=1)

    # 3. Lungs & 5 Lobes 3D SDFs
    sd_L = local_sdf_mm(lung_L, sp, cap_mm=65.0)
    sd_R = local_sdf_mm(lung_R, sp, cap_mm=65.0)
    blocks["lungs_sdf"] = np.stack([
        sample_canonical_grid(sd_L, frame6, DOM_LUNG_L, SHAPES["lungs_sdf"][1:], sp, order=1) / L_bar,
        sample_canonical_grid(sd_R, frame6, DOM_LUNG_R, SHAPES["lungs_sdf"][1:], sp, order=1) / L_bar,
    ], axis=0).astype(np.float32)

    lobe_grids = []
    for li, nm in enumerate(LOBE_NAMES):
        dom = DOM_LUNG_L if "left" in nm else DOM_LUNG_R
        sd_lb = local_sdf_mm(lobes[nm], sp, cap_mm=65.0)
        lobe_grids.append(sample_canonical_grid(sd_lb, frame6, dom, SHAPES["lobes_sdf"][1:], sp, order=1) / L_bar)
    blocks["lobes_sdf"] = np.stack(lobe_grids, axis=0).astype(np.float32)

    # 4. 24 Articulated Ribs + 15 Hollow-Canal Vertebrae + Long Bones + Scapulae + Cartilages
    ribs_can = np.full(SHAPES["ribs"], np.nan, dtype=np.float32)
    ribs_leg = []
    r_idx = 0
    for side in ("left", "right"):
        for i in range(1, 13):
            rm = clean_cc(read_mask(seg_dir, f"rib_{side}_{i}", mc), min_vox=35, rel_min=0.05)
            spine_ref = t_centers.get(i, t_centers.get(min(t_centers.keys(), key=lambda k: abs(k - i))))
            sec = extract_tube_sections(rm, n_pts=20, sp=sp, anchor_pt=spine_ref, min_piece_vox=35)
            if sec is not None:
                ribs_can[r_idx, :, :3] = (sec[:, :3] - c0[None, :]) / L[None, :]
                ribs_can[r_idx, :, 3:5] = sec[:, 3:5] / L_bar
                s_leg = sec.copy()
                s_leg[:, :3] -= org_t1_10[None, :]
                ribs_leg.append(s_leg.ravel())
            else:
                ribs_leg.append(np.full(100, np.nan))
            r_idx += 1
    blocks["ribs"] = ribs_can

    vert_can = np.full(SHAPES["vert"], np.nan, dtype=np.float32)
    vert_leg = []
    for vi, vn in enumerate(VERT_NAMES):
        vm = read_mask(seg_dir, f"vertebrae_{vn}", mc)
        parts = extract_vertebra_4parts(vm, cord, ct, sp)
        if parts is not None:
            vert_can[vi, :, :3] = (parts[:, :3] - c0[None, :]) / L[None, :]
            vert_can[vi, :, 3:6] = parts[:, 3:6] / L_bar
        if vn.startswith("T"):
            if parts is not None:
                jnt = parts[0, :3] - org_t1_10
                mc_p = parts[:, :3].mean(0) - org_t1_10
                C = np.cov((parts[:, :3] - parts[:, :3].mean(0)).T)
                ext = np.sqrt(np.maximum(np.linalg.eigvalsh(C)[::-1], 0.0))
                vert_leg.append(np.concatenate([jnt, mc_p, ext, parts[:, 3:6].mean(0)]))
            else:
                vert_leg.append(np.full(12, np.nan))
    blocks["vert"] = vert_can

    lb_can = np.full(SHAPES["long_bones"], np.nan, dtype=np.float32)
    for bi, bn in enumerate(LONG_BONES):
        bm = clean_cc(read_mask(seg_dir, bn, mc), min_vox=40, rel_min=0.05)
        if bn == "sternum" or bn.startswith("humerus"):
            order_ax = (0, 1)  # inferior -> superior (+z)
        elif bn == "clavicula_left":
            order_ax = (2, 1)  # medial -> lateral (+x)
        else:
            order_ax = (2, -1) # medial -> lateral (-x)
        sec = extract_tube_sections(bm, n_pts=10, sp=sp, order_axis=order_ax, min_piece_vox=35)
        if sec is not None:
            lb_can[bi, :, :3] = (sec[:, :3] - c0[None, :]) / L[None, :]
            lb_can[bi, :, 3:5] = sec[:, 3:5] / L_bar
    blocks["long_bones"] = lb_can

    scap_can = np.full(SHAPES["scapulae"], np.nan, dtype=np.float32)
    for si, sn in enumerate(["scapula_left", "scapula_right"]):
        sm = read_mask(seg_dir, sn, mc)
        slabs = extract_scapula_slabs(sm, n_slabs=8, sp=sp)
        if slabs is not None:
            scap_can[si, :, :3] = (slabs[:, :3] - c0[None, :]) / L[None, :]
            scap_can[si, :, 3:6] = slabs[:, 3:6] / L_bar
            scap_can[si, :, 6:8] = slabs[:, 6:8]
    blocks["scapulae"] = scap_can

    sd_cart = local_sdf_mm(cart_mask if cart_mask is not None else np.zeros_like(body), sp, cap_mm=45.0)
    blocks["cartilages"] = (sample_canonical_grid(sd_cart, frame6, DOM_CART, SHAPES["cartilages"], sp, order=1) / L_bar).astype(np.float32)

    # Legacy 8-bone moment block for 1-to-1 comparison with population_pca2.py
    leg_bones_names = ["sternum", "clavicula_left", "clavicula_right", "scapula_left", "scapula_right", "humerus_left", "humerus_right", "costal_cartilages"]
    bones_leg = []
    for bn in leg_bones_names:
        bm = clean_cc(read_mask(seg_dir, bn, mc), min_vox=35, rel_min=0.02)
        if bm is not None and bm.sum() >= 35:
            pts = np.argwhere(bm) * sp[None, :] - org_t1_10[None, :]
            cen = pts.mean(0)
            C = np.cov(pts.T)
            ext = np.sqrt(np.maximum(np.linalg.eigvalsh(C)[::-1], 0.0))
            bb_b = _tight_bbox(bm)
            sub_bm = bm[bb_b[0][0]:bb_b[1][0], bb_b[0][1]:bb_b[1][1], bb_b[0][2]:bb_b[1][2]]
            edt_r = float(ndi.distance_transform_edt(sub_bm, sampling=sp)[sub_bm].mean() + 0.5 * sp[1])
            bones_leg.append(np.concatenate([cen, ext, [edt_r]]))
        else:
            bones_leg.append(np.full(7, np.nan))

    # 5. Central Airways (24 x 4), GI Gas, Soft-Tissue Organ HU Contrast, and Materials
    aw = extract_airway_24(trach, lung_L, lung_R, ct, sp)
    aw_can = np.full(SHAPES["airways"], np.nan, dtype=np.float32)
    if aw is not None:
        aw_can[:, :3] = (aw[:, :3] - c0[None, :]) / L[None, :]
        aw_can[:, 3] = aw[:, 3] / L_bar
    blocks["airways"] = aw_can

    # GI Gas (air inside body outside lungs and outside trachea/bronchi) on 2x subsampled grid
    aw_mask = trach if trach is not None else np.zeros_like(body)
    gi_vox_s = (body_s & (~ndi.binary_dilation((lungs_all | aw_mask)[:, ::2, ::2], iterations=1)) & (ct_s < -350.0)).astype(np.float32)
    gi_sm = np.clip(ndi.gaussian_filter(gi_vox_s, sigma=(1.8, 1.4, 1.4)), 0.0, 1.0)
    blocks["gi_gas"] = sample_canonical_grid(gi_sm, frame6, DOM_TORSO, SHAPES["gi_gas"], sp_sub, order=1)

    # Material physical HU constants (10) calibrated directly to working-grid bone shell & core HU
    all_bone_m = np.zeros_like(body)
    for side in ("left", "right"):
        for i in range(1, 13):
            m = read_mask(seg_dir, f"rib_{side}_{i}", mc)
            if m is not None:
                all_bone_m |= m
    for vn in VERT_NAMES:
        m = read_mask(seg_dir, f"vertebrae_{vn}", mc)
        if m is not None:
            all_bone_m |= m
    for bn in LONG_BONES + ["scapula_left", "scapula_right"]:
        m = read_mask(seg_dir, bn, mc)
        if m is not None:
            all_bone_m |= m
    if cord is not None:
        all_bone_m &= (~cord)
    bone_core = ndi.binary_erosion(all_bone_m, iterations=1)
    bone_shell = all_bone_m & (~bone_core) & (ct > 100.0)

    # Use L2-optimal mean HU on working grid (accounts for 1.5x1.5x2.0 mm partial volume on thin ribs!)
    hu_cort = float(np.clip(np.mean(ct[bone_shell]) if bone_shell.sum() > 50 else 340.0, 220.0, 620.0))
    hu_trab = float(np.clip(np.mean(ct[bone_core & (ct > 50.0)]) if (bone_core & (ct > 50.0)).sum() > 50 else 185.0, 100.0, 310.0))
    hu_cart = float(np.clip(np.median(ct[cart_mask & (ct > 20.0) & (ct < 350.0)]) if (cart_mask is not None and (cart_mask & (ct > 20.0)).sum() > 30) else 130.0, 75.0, 240.0))
    all_bone_s = all_bone_m[:, ::2, ::2]
    lean_m_s = (sd_fascia_s < -2.0) & (~lungs_s) & (~all_bone_s) & (ct_s > -10.0) & (ct_s < 105.0)
    hu_lean = float(np.clip(np.median(ct_s[lean_m_s]) if lean_m_s.sum() > 100 else 44.0, 20.0, 72.0))
    fat_m = is_fat & (ct > -160.0) & (ct < -45.0)
    hu_fat = float(np.clip(np.median(ct[fat_m]) if fat_m.sum() > 200 else -96.0, -125.0, -65.0))
    blood_m = ((heart if heart is not None else False) | (aorta if aorta is not None else False)) & (ct > -5.0) & (ct < 120.0)
    hu_blood = float(np.clip(np.median(ct[blood_m]) if blood_m.sum() > 100 else hu_lean + 2.0, 20.0, 85.0))
    liv_m = (liver & (ct > 5.0) & (ct < 120.0)) if liver is not None else np.zeros_like(body)
    hu_liver = float(np.clip(np.median(ct[liv_m]) if liv_m.sum() > 100 else hu_lean + 12.0, 30.0, 95.0))
    par_m = lungs_all & (ct < -450.0) & (ct > -995.0)
    hu_lung_med = float(np.clip(np.median(ct[par_m]) if par_m.sum() > 200 else -825.0, -940.0, -620.0))
    tr_core = ndi.binary_erosion(trach, iterations=1) if trach is not None else np.zeros_like(body)
    hu_air = float(np.clip(np.median(ct[tr_core]) if tr_core.sum() > 20 else -990.0, -1015.0, -940.0))
    derm_m = body & (sd_skin_mm > -2.5) & (ct > -60.0) & (ct < 80.0)
    hu_derm = float(np.clip(np.median(ct[derm_m]) if derm_m.sum() > 100 else 14.0, -25.0, 50.0))

    blocks["mat"] = np.array([hu_cort, hu_trab, hu_cart, hu_lean, hu_fat, hu_blood, hu_liver, hu_lung_med, hu_air, hu_derm], dtype=np.float32)

    # Smooth soft-tissue organ HU residual on 2x subsampled grid
    soft_resid_s = np.zeros_like(ct_s, dtype=np.float32)
    soft_valid_s = (sd_fascia_s < -2.0) & (~lungs_s) & (~all_bone_s) & (ct_s > -30.0) & (ct_s < 115.0)
    soft_resid_s[soft_valid_s] = np.clip(ct_s[soft_valid_s] - hu_lean, -38.0, 42.0)
    soft_sm = ndi.gaussian_filter(soft_resid_s, sigma=(2.0, 1.8, 1.8))
    blocks["organ_hu"] = sample_canonical_grid(soft_sm, frame6, DOM_TORSO, SHAPES["organ_hu"], sp_sub, order=1)

    # 6. Canonical Intra-Lung Parenchymal + Central-Vascular HU Field & Vessel Topological Stats
    # Smoothly extrapolate inside each lung so pleural interpolation never leaks +40 HU chest wall into lung!
    lung_hu_grids = []
    for side_m, dom in ((lung_L, DOM_LUNG_L), (lung_R, DOM_LUNG_R)):
        er_m = ndi.binary_erosion(side_m, iterations=1)
        if not er_m.any():
            er_m = side_m
        # Normalized convolution inside eroded lung avoids +40 HU chest-wall boundary bleed
        val_in = np.where(er_m, np.clip(ct, -1000.0, 80.0) - hu_lung_med, 0.0).astype(np.float32)
        w_in = er_m.astype(np.float32)
        num_l = ndi.gaussian_filter(val_in, sigma=(1.8, 2.2, 2.2))
        den_l = ndi.gaussian_filter(w_in, sigma=(1.8, 2.2, 2.2))
        field = np.where(den_l > 0.03, num_l / np.maximum(den_l, 0.03), 0.0)
        lung_hu_grids.append(sample_canonical_grid(field, frame6, dom, SHAPES["lung_density"][1:], sp, order=1))
    blocks["lung_density"] = np.stack(lung_hu_grids, axis=0).astype(np.float32)

    idx_L = np.argwhere(lung_L) * sp[None, :]
    idx_R = np.argwhere(lung_R) * sp[None, :]
    boxes_mm = {
        "left": (idx_L.min(0), idx_L.max(0)),
        "right": (idx_R.min(0), idx_R.max(0)),
    }
    blocks["vessels_stat"] = vessel_stats_from_branches(vessel_branches, boxes_mm)

    # 7. Legacy 7-block vector in mm / HU for exact apple-to-apple benchmark against population_pca2.py
    # Skin: 12 levels between T10 and T1 x (centroid 2, 32 radii)
    z0_t, z1_t = sorted([t_centers[10][0], t_centers[1][0]])
    th = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    sk_leg = []
    for zm in np.linspace(z0_t, z1_t, 12):
        zi = int(np.clip(round(zm / sp[0]), 0, ct.shape[0] - 1))
        yx = np.argwhere(body[zi]) * sp[None, 1:3]
        if len(yx) < 10:
            sk_leg.extend([np.nan] * 34)
            continue
        cen = yx.mean(0)
        rel = yx - cen
        ang = np.arctan2(rel[:, 0], rel[:, 1])
        rr = np.hypot(rel[:, 0], rel[:, 1])
        # Mark rays hitting a clipped lateral FOV boundary as NaN on 256x256 scans if fov is clipped
        sk_leg.extend(list(cen - org_t1_10[1:3]))
        for t_ang in th:
            sel = np.abs(np.angle(np.exp(1j * (ang - t_ang)))) < (np.pi / 32.0)
            sk_leg.append(float(rr[sel].max(initial=0.0)))

    lu_leg = []
    for nm, m_sh in [("lung_left", lung_L), ("lung_right", lung_R)] + [(lb, lobes[lb]) for lb in LOBE_NAMES]:
        cc, co = sh_hull_12(m_sh, sp=sp, L=12, N=2400)
        lu_leg.append(np.concatenate([cc - org_t1_10, co]))

    legacy7 = {
        "ribs": np.concatenate(ribs_leg).astype(np.float32),
        "vert": np.concatenate(vert_leg).astype(np.float32),
        "bones": np.concatenate(bones_leg).astype(np.float32),
        "skin": np.array(sk_leg, dtype=np.float32),
        "lungs": np.concatenate(lu_leg).astype(np.float32),
        "vessels": blocks["vessels_stat"].copy(),
        "mat": blocks["mat"].copy(),
    }
    return frame6.astype(np.float32), org_t1_10.astype(np.float32), blocks, legacy7


def pack_blocks(blocks):
    return np.concatenate([np.asarray(blocks[b], np.float32).ravel() for b in BLOCK_ORDER])


def unpack_blocks(vec):
    out = {}
    o = 0
    for b in BLOCK_ORDER:
        sz = BLOCK_SIZES[b]
        out[b] = np.asarray(vec[o:o + sz], np.float32).reshape(SHAPES[b])
        o += sz
    return out


def _fast_alpha(sd, sigma):
    """Fast float32 C1 cubic smoothstep approximation to 0.5 * erfc(sd / (sqrt(2) * sigma))."""
    inv_w = np.float32(1.0 / (3.1 * float(sigma)))
    t = np.clip(np.float32(0.5) - sd * inv_w, np.float32(0.0), np.float32(1.0))
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def _stamp_tube_sdf(sd_bone, sec_mm, sp, ds=1.2):
    """Update minimum signed distance sd_bone (mm, negative inside) via narrow-band stencil (~100x faster)."""
    if sec_mm is None or np.isnan(sec_mm).any():
        return
    P = sec_mm[:, :3]
    ab = np.maximum(sec_mm[:, 3:5], 1.2)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if s[-1] < 2.0:
        return
    g = np.arange(0.0, s[-1] + 1e-6, ds)
    dense = np.stack([np.interp(g, s, P[:, k]) for k in range(3)], axis=1)
    a = np.interp(g, s, ab[:, 0])
    b = np.interp(g, s, ab[:, 1])
    t, n1, n2 = _frames(dense)

    rmax = float(ab.max()) + 2.6
    lo = np.maximum(np.floor((P.min(0) - rmax) / sp).astype(int), 0)
    hi = np.minimum(np.ceil((P.max(0) + rmax) / sp).astype(int) + 1, sd_bone.shape)
    if np.any(lo >= hi):
        return
    box_sh = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
    # Narrow-band stencil around dense centerline points avoids querying empty 3D diagonal box voxels
    near_m = np.zeros(box_sh, dtype=bool)
    pad_vox = np.ceil(rmax / sp).astype(int)
    ijk_c = np.round(dense / sp[None, :]).astype(int) - lo[None, :]
    for pt_i in ijk_c[::2]:
        z0, z1 = max(pt_i[0] - pad_vox[0], 0), min(pt_i[0] + pad_vox[0] + 1, box_sh[0])
        y0, y1 = max(pt_i[1] - pad_vox[1], 0), min(pt_i[1] + pad_vox[1] + 1, box_sh[1])
        x0, x1 = max(pt_i[2] - pad_vox[2], 0), min(pt_i[2] + pad_vox[2] + 1, box_sh[2])
        if z0 < z1 and y0 < y1 and x0 < x1:
            near_m[z0:z1, y0:y1, x0:x1] = True
    zyx_loc = np.argwhere(near_m)
    if len(zyx_loc) == 0:
        return
    V = (zyx_loc + lo[None, :]) * sp[None, :]
    _, k = cKDTree(dense).query(V)
    d = V - dense[k]
    w = np.abs((d * t[k]).sum(1))
    u = (d * n1[k]).sum(1)
    v = (d * n2[k]).sum(1)
    rho = np.sqrt((u / a[k]) ** 2 + (v / b[k]) ** 2)
    r_eq = np.sqrt(a[k] * b[k])
    sd_rad = (rho - 1.0) * r_eq
    end_mask = (k == 0) | (k == len(g) - 1)
    sd_end = np.where(end_mask, w - 0.8, -100.0)
    sd_vals = np.maximum(sd_rad, sd_end).astype(np.float32)

    sub = sd_bone[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    cur = sub[zyx_loc[:, 0], zyx_loc[:, 1], zyx_loc[:, 2]]
    sub[zyx_loc[:, 0], zyx_loc[:, 1], zyx_loc[:, 2]] = np.minimum(cur, sd_vals)


def _stamp_ellipsoids_sdf(sd_bone, parts_mm, sp, oriented_2d=False):
    """Update sd_bone (mm) for axis-aligned (N, 6) or YX-oriented (N, 8) ellipsoids."""
    if parts_mm is None:
        return
    for row in parts_mm:
        if np.isnan(row).any():
            continue
        cen = row[:3]
        ax = np.maximum(row[3:6], 1.5)
        rmax = float(ax.max()) + 3.0
        lo = np.maximum(np.floor((cen - rmax) / sp).astype(int), 0)
        hi = np.minimum(np.ceil((cen + rmax) / sp).astype(int) + 1, sd_bone.shape)
        if np.any(lo >= hi):
            continue
        zz, yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        D = np.stack([zz * sp[0] - cen[0], yy * sp[1] - cen[1], xx * sp[2] - cen[2]], -1)
        if oriented_2d:
            phi = 0.5 * float(np.arctan2(row[7], row[6]))
            c, s = np.cos(phi), np.sin(phi)
            u = c * D[..., 1] + s * D[..., 2]
            v = -s * D[..., 1] + c * D[..., 2]
            rho = np.sqrt((D[..., 0] / ax[0]) ** 2 + (u / ax[1]) ** 2 + (v / ax[2]) ** 2)
        else:
            rho = np.sqrt((D[..., 0] / ax[0]) ** 2 + (D[..., 1] / ax[1]) ** 2 + (D[..., 2] / ax[2]) ** 2)
        r_eq = float((ax[0] * ax[1] * ax[2]) ** (1.0 / 3.0))
        sd_loc = ((rho - 1.0) * r_eq).astype(np.float32)
        sub = sd_bone[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        np.minimum(sub, sd_loc, out=sub)


def _render_vessel_branches_3d(ct_vol, lung_alpha, branches_dict, hu_blood, sp=SP_DEFAULT, sigma_xy=0.75, d_fiss=None):
    """Fast narrow-band 3D partial-volume calibrated pulmonary vessel renderer on working grid."""
    sp = np.asarray(sp, float)
    vox_eff = float((sp[0] * sp[1] * sp[2]) ** (1.0 / 3.0))
    for side in ("left", "right"):
        # Concatenate all dense samples of side into one cKDTree + narrow-band stencil (~20x faster than per-branch!)
        all_dense = []
        all_r = []
        for br in branches_dict.get(side, []):
            pts = np.asarray(br, float)
            if len(pts) < 2:
                continue
            P = pts[:, :3]
            # Calibrate 1.5mm-EDT radii: subtract 0.45mm half-voxel overestimate for thin sub-2mm twigs
            R = np.where(pts[:, 3] < 2.2, np.clip(pts[:, 3] * 0.62, 0.42, 1.45), np.clip(pts[:, 3] * 0.85, 1.3, 8.5))
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            if s[-1] < 1.0:
                continue
            g = np.arange(0.0, s[-1] + 1e-6, 1.1)
            all_dense.append(np.stack([np.interp(g, s, P[:, k]) for k in range(3)], 1))
            all_r.append(np.interp(g, s, R))
        if not all_dense:
            continue
        D_pts = np.vstack(all_dense)
        D_rad = np.concatenate(all_r)
        near_m = np.zeros(ct_vol.shape, dtype=bool)
        ijk_c = np.round(D_pts / sp[None, :]).astype(int)
        pad_r = np.ceil((D_rad + 1.8) / sp.min()).astype(int)
        for pt_i, pr in zip(ijk_c, pad_r):
            pr = min(int(pr), 5)
            z0, z1 = max(pt_i[0] - pr, 0), min(pt_i[0] + pr + 1, ct_vol.shape[0])
            y0, y1 = max(pt_i[1] - pr, 0), min(pt_i[1] + pr + 1, ct_vol.shape[1])
            x0, x1 = max(pt_i[2] - pr, 0), min(pt_i[2] + pr + 1, ct_vol.shape[2])
            if z0 < z1 and y0 < y1 and x0 < x1:
                near_m[z0:z1, y0:y1, x0:x1] = True
        near_m &= (lung_alpha > 0.05)
        zyx = np.argwhere(near_m)
        if len(zyx) == 0:
            continue
        V = zyx * sp[None, :]
        dist, k = cKDTree(D_pts).query(V)
        r_loc = D_rad[k]
        # Partial-volume occupancy including sub-voxel cross-section attenuation on 2.0x1.5x1.5mm grid
        sd_v = (dist - r_loc).astype(np.float32)
        pv_scale = np.clip((r_loc / (0.82 * vox_eff)) ** 1.35, 0.14, 1.0).astype(np.float32)
        occ = _fast_alpha(sd_v, sigma_xy) * pv_scale * lung_alpha[zyx[:, 0], zyx[:, 1], zyx[:, 2]]
        if d_fiss is not None:
            # Preserve avascular inter-lobar fissure plane inside lungs
            df_loc = d_fiss[zyx[:, 0], zyx[:, 1], zyx[:, 2]]
            occ *= np.clip((df_loc - np.float32(0.55)) / np.float32(0.75), np.float32(0.0), np.float32(1.0))
        cur = ct_vol[zyx[:, 0], zyx[:, 1], zyx[:, 2]]
        target = cur * (1.0 - occ) + np.float32(hu_blood) * occ
        ct_vol[zyx[:, 0], zyx[:, 1], zyx[:, 2]] = np.maximum(cur, target)


def render_canonical_ct(frame6, blocks_or_vec, out_shape, sp=SP_DEFAULT, fov_interior=None, vessel_branches=None):
    """Render a full 3D Synthetic CT volume (and 3D binary masks) directly from (frame6, canonical_blocks)."""
    blocks = unpack_blocks(blocks_or_vec) if isinstance(blocks_or_vec, np.ndarray) else blocks_or_vec
    sp = np.asarray(sp, float)
    c0, L = np.asarray(frame6[:3], float), np.asarray(frame6[3:6], float)
    L_bar = float((L[0] * L[1] * L[2]) ** (1.0 / 3.0))

    hu_cort, hu_trab, hu_cart, hu_lean, hu_fat, hu_blood, hu_liver, hu_lung_med, hu_air, hu_derm = [float(x) for x in blocks["mat"]]

    # 1. Exterior Skin, Dermis, Subcutaneous Fat, Deep Muscular Fascia, and Visceral Fat
    sd_skin = eval_canonical_grid_on_volume(blocks["skin_sdf"] * L_bar, frame6, DOM_TORSO, out_shape, sp, order=1, mode="nearest")
    d_fat = np.clip(eval_canonical_grid_on_volume(blocks["d_fat"] * L_bar, frame6, DOM_TORSO, out_shape, sp, order=1, mode="nearest"), 2.0, 70.0)
    f_visc = np.clip(eval_canonical_grid_on_volume(blocks["f_visc"], frame6, DOM_TORSO, out_shape, sp, order=1, mode="constant", cval=0.0), 0.0, 1.0)
    organ_off = eval_canonical_grid_on_volume(blocks["organ_hu"], frame6, DOM_TORSO, out_shape, sp, order=1, mode="constant", cval=0.0)
    gi_gas = np.clip(eval_canonical_grid_on_volume(blocks["gi_gas"], frame6, DOM_TORSO, out_shape, sp, order=1, mode="constant", cval=0.0), 0.0, 1.0)

    # Anisotropic partial-volume body alpha & dermis (fast float32 smoothstep)
    alpha_body = _fast_alpha(sd_skin, 1.15)
    sd_fascia = sd_skin + d_fat
    alpha_lean_core = _fast_alpha(sd_fascia, 1.60)
    w_derm = _fast_alpha(-2.4 - sd_skin, 0.85)

    hu_subq = w_derm * hu_derm + (1.0 - w_derm) * hu_fat
    hu_deep = f_visc * hu_fat + (1.0 - f_visc) * (hu_lean + organ_off)
    hu_soft = alpha_lean_core * hu_deep + (1.0 - alpha_lean_core) * hu_subq
    # GI gas pockets inside deep fascia
    hu_soft = (1.0 - gi_gas * alpha_lean_core) * hu_soft + (gi_gas * alpha_lean_core) * (-950.0)

    # 2. Articulated Two-Compartment Skeleton (24 Ribs + 15 Hollow-Canal Vertebrae + Long Bones + Scapulae + Cartilages)
    sd_bone = np.full(out_shape, 30.0, dtype=np.float32)
    ribs_mm = blocks["ribs"].copy()
    ribs_mm[:, :, :3] = ribs_mm[:, :, :3] * L[None, None, :] + c0[None, None, :]
    ribs_mm[:, :, 3:5] *= L_bar
    for r in range(24):
        _stamp_tube_sdf(sd_bone, ribs_mm[r], sp, ds=1.1)

    vert_mm = blocks["vert"].copy()
    vert_mm[:, :, :3] = vert_mm[:, :, :3] * L[None, None, :] + c0[None, None, :]
    vert_mm[:, :, 3:6] *= L_bar
    for v in range(15):
        _stamp_ellipsoids_sdf(sd_bone, vert_mm[v], sp, oriented_2d=False)

    lb_mm = blocks["long_bones"].copy()
    lb_mm[:, :, :3] = lb_mm[:, :, :3] * L[None, None, :] + c0[None, None, :]
    lb_mm[:, :, 3:5] *= L_bar
    for b in range(5):
        _stamp_tube_sdf(sd_bone, lb_mm[b], sp, ds=1.1)

    scap_mm = blocks["scapulae"].copy()
    scap_mm[:, :, :3] = scap_mm[:, :, :3] * L[None, None, :] + c0[None, None, :]
    scap_mm[:, :, 3:6] *= L_bar
    for s_i in range(2):
        _stamp_ellipsoids_sdf(sd_bone, scap_mm[s_i], sp, oriented_2d=True)

    # Cortical outer shell (0 to -1.15 mm) + trabecular marrow core (< -1.15 mm)
    alpha_bone = _fast_alpha(sd_bone, 0.85)
    w_trab = _fast_alpha(sd_bone + np.float32(1.15), 0.65)
    hu_bone_val = (1.0 - w_trab) * hu_cort + w_trab * hu_trab

    sd_cart = eval_canonical_grid_on_volume(blocks["cartilages"] * L_bar, frame6, DOM_CART, out_shape, sp, order=1, mode="constant", cval=0.25 * L_bar)
    alpha_cart = np.clip(_fast_alpha(sd_cart, 1.0) * (1.0 - alpha_bone), 0.0, 1.0)

    hu_tissue = hu_soft * (1.0 - alpha_cart) + hu_cart * alpha_cart
    hu_tissue = hu_tissue * (1.0 - alpha_bone) + hu_bone_val * alpha_bone

    # 3. Extrapulmonary Central Airways (Trachea + Carina + L/R Main Bronchi)
    sd_aw = np.full(out_shape, 20.0, dtype=np.float32)
    aw_mm = blocks["airways"].copy()
    if not np.isnan(aw_mm).any():
        aw_mm[:, :3] = aw_mm[:, :3] * L[None, :] + c0[None, :]
        aw_mm[:, 3] *= L_bar
        for seg in (aw_mm[:12], aw_mm[11:18], np.vstack([aw_mm[11:12], aw_mm[18:24]])):
            sec5 = np.c_[seg[:, :3], seg[:, 3], seg[:, 3]]
            _stamp_tube_sdf(sd_aw, sec5, sp, ds=1.0)
    alpha_aw = _fast_alpha(sd_aw, 0.90)
    hu_tissue = hu_tissue * (1.0 - alpha_aw) + hu_air * alpha_aw

    # 4. Bilateral Lungs & 5 Lobes with 2.0 mm Pleural/Diaphragm Slice-Profile Partial Volume
    sd_L = eval_canonical_grid_on_volume(blocks["lungs_sdf"][0] * L_bar, frame6, DOM_LUNG_L, out_shape, sp, order=1, mode="constant", cval=0.30 * L_bar)
    sd_R = eval_canonical_grid_on_volume(blocks["lungs_sdf"][1] * L_bar, frame6, DOM_LUNG_R, out_shape, sp, order=1, mode="constant", cval=0.30 * L_bar)
    sd_lung = np.minimum(sd_L, sd_R)
    alpha_lung = _fast_alpha(sd_lung, 1.15)

    par_L = eval_canonical_grid_on_volume(blocks["lung_density"][0], frame6, DOM_LUNG_L, out_shape, sp, order=1, mode="nearest")
    par_R = eval_canonical_grid_on_volume(blocks["lung_density"][1], frame6, DOM_LUNG_R, out_shape, sp, order=1, mode="nearest")
    hu_lung_field = hu_lung_med + np.where(sd_L <= sd_R, par_L, par_R)
    hu_lung_field = np.clip(hu_lung_field, -995.0, 60.0)

    # Reconstructed 5-lobe SDFs & inter-lobar visceral pleural fissure membrane sheets (L_bar-scaled mm)
    lobe_sds = []
    for li, nm in enumerate(LOBE_NAMES):
        dom = DOM_LUNG_L if "left" in nm else DOM_LUNG_R
        lobe_sds.append(eval_canonical_grid_on_volume(blocks["lobes_sdf"][li] * L_bar, frame6, dom, out_shape, sp, order=1, mode="constant", cval=0.30 * L_bar))
    lobe_sds = np.stack(lobe_sds, axis=0)

    d_fiss_L = np.where(sd_L < -1.5, 0.5 * np.abs(lobe_sds[0] - lobe_sds[1]), 25.0)
    sR_part = np.partition(lobe_sds[2:], 1, axis=0)
    d_fiss_R = np.where(sd_R < -1.5, 0.5 * (sR_part[1] - sR_part[0]), 25.0)
    d_fiss = np.where(sd_L <= sd_R, d_fiss_L, d_fiss_R).astype(np.float32)

    w_in_fiss = np.clip((-sd_lung - np.float32(1.5)) / np.float32(2.5), np.float32(0.0), np.float32(1.0))
    sig_fiss = np.float32(1.05)
    alpha_fiss = np.clip(
        w_in_fiss * (np.float32(0.44) / (np.sqrt(np.float32(2.0 * np.pi)) * sig_fiss))
        * np.exp(-np.float32(0.5) * (d_fiss / sig_fiss) ** 2),
        np.float32(0.0), np.float32(0.32),
    )
    hu_lung_with_fiss = ((1.0 - alpha_fiss) * hu_lung_field + alpha_fiss * hu_lean).astype(np.float32)

    # If explicit 3D vessel branches are provided (Full Code), blend sharp tubes on parenchyma+fissure base
    if vessel_branches is not None:
        hu_par_base = np.minimum(hu_lung_with_fiss, hu_lung_med + 55.0).astype(np.float32)
        hu_par_base = ((1.0 - alpha_fiss) * hu_par_base + alpha_fiss * hu_lean).astype(np.float32)
        _render_vessel_branches_3d(hu_par_base, alpha_lung.astype(np.float32), vessel_branches, hu_blood=hu_blood, sp=sp, d_fiss=d_fiss)
        hu_lung_final = hu_par_base
    else:
        hu_lung_final = hu_lung_with_fiss

    hu_inside = hu_tissue * (1.0 - alpha_lung) + hu_lung_final * alpha_lung
    ct_syn = (alpha_body * hu_inside + (1.0 - alpha_body) * (-1000.0)).astype(np.float32)
    if fov_interior is not None:
        ct_syn = np.where(fov_interior, ct_syn, -1000.0)

    # Partition left lung into LUL (0) vs LLL (1), right lung into RUL (2), RML (3), RLL (4)
    lobe_id = np.zeros(out_shape, dtype=np.uint8)
    in_L = sd_L < 0.0
    in_R = (sd_R < 0.0) & (~in_L)
    lobe_id[in_L] = np.argmin(lobe_sds[:2, in_L], axis=0) + 1
    lobe_id[in_R] = np.argmin(lobe_sds[2:, in_R], axis=0) + 3

    masks_out = {
        "body": (sd_skin < 0.0) & (fov_interior if fov_interior is not None else True),
        "lung_L": in_L,
        "lung_R": in_R,
        "lungs": in_L | in_R,
        "bone": sd_bone < 0.0,
        "lobe_id": lobe_id,
    }
    return ct_syn, masks_out
