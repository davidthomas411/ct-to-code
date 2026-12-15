"""Lung interior motion from the observed motion of its neighbors (ribs, diaphragm organs, heart), scored on the DIR-Lab landmarks.

Usage: python scripts/lungmotion.py CASE [CASE ...]            writes results/lm_copdNN.json and results/lm_copdNN_<variant>.npz
Drivers observed from the two scans (TotalSegmentator masks, not from the registration):
  chest wall    displacement of the nearest rib centerline point (exhale to inhale, same rib label, matched by relative arc length); beyond 25 mm of any rib: the rigid spine motion
  diaphragm     boundary points whose neighbor 4 mm outside is liver, spleen, stomach, kidney, adrenal, colon or pancreas: closest-point displacement of that organ union, exhale surface to inhale surface
  mediastinum   boundary points next to heart, great vessels, trachea or esophagus: the same closest-point displacement for that union
Interior: smoothest (harmonic) displacement inside the exhale lung on a 3x coarser grid (Jacobi sweeps), no slip (full vector imposed) or sliding (only the normal component imposed).
Score: target registration error on the 300 landmarks; RMS difference to the GPU registration field over the lung.
"""
import sys, os, json, time, numpy as np, scipy.ndimage as ndi, SimpleITK as sitk
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH, LOBES, IN_PLANE
try:
    from local_config import TS4D
except ImportError:
    TS4D = os.environ.get("TS4D_DIR", "../ts4d")
from skeleton import rib_sections, kabsch
SP = np.array([2.0, 1.5, 1.5]); F = 3; SPC = SP * F; R = "results"; VERT = ["C7"] + [f"T{i}" for i in range(1, 13)] + ["L1"]
HEART = ["heart", "aorta", "superior_vena_cava", "inferior_vena_cava", "pulmonary_vein", "trachea", "esophagus", "brachiocephalic_trunk", "subclavian_artery_left", "subclavian_artery_right"]
ORGAN = ["liver", "spleen", "stomach", "kidney_left", "kidney_right", "adrenal_gland_left", "adrenal_gland_right", "colon", "pancreas"]


class Case:
    def __init__(self, case, kind="copd"):
        """kind copd: DIR-Lab COPDgene breath-hold pair. kind d4: DIR-Lab 4DCT, exhale = T50 and inhale = T00, TotalSegmentator output under TS4D (local_config)."""
        self.case = case; self.kind = kind; self.c = f"copd_{case:02d}" if kind == "copd" else f"d4_case{case:02d}"
        self.segdir = (lambda ph: f"{DIBH}/seg_copd/{self.c}_{ph}") if kind == "copd" else (lambda ph: f"{TS4D}/seg/case{case:02d}_{'T50' if ph == 'exp' else 'T00'}")
        self.rd = {ph: (lambda n, ph=ph: (sitk.GetArrayFromImage(sitk.ReadImage(f"{self.segdir(ph)}/{n}.nii.gz")) > 0) if os.path.exists(f"{self.segdir(ph)}/{n}.nii.gz") else None) for ph in ("exp", "insp")}
        self.shape = self.rd["exp"](LOBES[0]).shape
    def union(self, ph, names):
        m = np.zeros(self.shape, bool)
        for n in names:
            a = self.rd[ph](n)
            if a is not None: m |= a
        return m
    def landmarks(self):
        if self.kind == "d4":
            import dirlab4d as D4; nz = D4.load(self.case, 50).shape[0]; sc = D4.SPACING[self.case]
            f = lambda p: np.stack([(nz - p[:, 2]) * 2.5, (p[:, 1] - 1) * sc, (p[:, 0] - 1) * sc], 1)
            return f(D4.landmarks(self.case, 50)), f(D4.landmarks(self.case, 0))
        s = IN_PLANE[self.case - 1]; sp = (s, s, 2.5); src = f"{DIBH}/data/dirlab_copd/copd{self.case}/copd{self.case}/copd{self.case}"; nz = os.path.getsize(src + "_eBHCT.img") // (512 * 512 * 2)
        lm = lambda tag: (lambda q: np.stack([(q[:, 0] - 1) * sp[0], (q[:, 1] - 1) * sp[1], (nz - q[:, 2]) * sp[2]], 1))(np.loadtxt(f"{src}_300_{tag}_xyz_r1.txt")[:, :3])
        pe, pi = lm("eBH"), lm("iBH"); return pe[:, ::-1].copy(), pi[:, ::-1].copy()
    def ribs(self):
        """Exhale rib points, their displacement to the inhale rib, and the rigid spine transform; cached."""
        f = f"{R}/lmcache_{self.c}_ribs.npz"
        if os.path.exists(f): z = np.load(f); return z["E"], z["D"], z["Rs"], z["ts"]
        cen = {ph: {} for ph in ("exp", "insp")}
        for ph in cen:
            for n in VERT:
                m = self.rd[ph](f"vertebrae_{n}")
                if m is not None and m.sum() > 100: cen[ph][n] = np.argwhere(m).mean(0) * SP
        com = [n for n in VERT if n in cen["exp"] and n in cen["insp"]]; Rs, ts = kabsch(np.array([cen["exp"][n] for n in com]), np.array([cen["insp"][n] for n in com])); E, D = [], []
        for side in ("left", "right"):
            for i in range(1, 13):
                vn = f"T{i}"
                if vn not in com: continue
                me, mi = self.rd["exp"](f"rib_{side}_{i}"), self.rd["insp"](f"rib_{side}_{i}")
                if me is None or mi is None or me.sum() < 100 or mi.sum() < 100: continue
                try: se = rib_sections(me, SP, cen["exp"][vn])[:, :3]; si = rib_sections(mi, SP, cen["insp"][vn])[:, :3]
                except Exception: continue            # a rib mask too small or fragmented to skeletonize
                j = np.round(np.arange(len(se)) * (len(si) - 1) / max(len(se) - 1, 1)).astype(int); E.append(se); D.append(si[j] - se)
        E, D = np.concatenate(E), np.concatenate(D); np.savez_compressed(f, E=E, D=D, Rs=Rs, ts=ts); return E, D, Rs, ts


def closest_point_displacement(pts, mask_i):
    """Displacement taking each point to the nearest point of the inhale mask surface (positive distance outside the mask)."""
    sd = ndi.distance_transform_edt(~mask_i, sampling=SP) - ndi.distance_transform_edt(mask_i, sampling=SP); sd = ndi.gaussian_filter(sd.astype(np.float32), 1.0)
    g = np.stack(np.gradient(sd, *SP), -1); g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-6)
    idx = (pts / SP).T; s = ndi.map_coordinates(sd, idx, order=1, mode="nearest"); n = np.stack([ndi.map_coordinates(g[..., k], idx, order=1, mode="nearest") for k in range(3)], 1)
    return -s[:, None] * n


def prepare(C):
    M = C.union("exp", LOBES); Mc = M[::F, ::F, ::F]; Mc = ndi.binary_closing(Mc, iterations=1) | Mc; bd = Mc & ~ndi.binary_erosion(Mc); Bi = np.argwhere(bd); xb = Bi * SPC
    g = np.stack(np.gradient(ndi.gaussian_filter(Mc.astype(np.float32), 1.0), *SPC), -1); nb = -g[tuple(Bi.T)]; nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-9)
    heart_e, organ_e = C.union("exp", HEART), C.union("exp", ORGAN); q = np.round((xb + 4.0 * nb) / SP).astype(int).clip(0, np.array(C.shape) - 1)
    cls = np.where(heart_e[tuple(q.T)], 1, np.where(organ_e[tuple(q.T)], 2, 0)); return dict(M=M, Mc=Mc, bd=bd, Bi=Bi, xb=xb, nb=nb, cls=cls)


def drivers(C, P):
    """Observed boundary displacement for every coarse boundary point."""
    xb, cls = P["xb"], P["cls"]; E, D, Rs, ts = C.ribs(); tgt = np.zeros_like(xb); dist, k = cKDTree(E).query(xb); wall = cls == 0
    tgt[wall] = np.where((dist[wall] <= 25.0)[:, None], D[k[wall]], (xb[wall] @ Rs.T + ts) - xb[wall])
    for c_id, names in ((1, HEART), (2, ORGAN)):
        m = cls == c_id
        if m.any(): tgt[m] = closest_point_displacement(xb[m], C.union("insp", names))
    return tgt


def rigid_from_masks(me, mi, iters=30):
    """Rigid motion (R, t) of a structure between phases: centroid shift, then iterated closest-point matching of surface points with a trimmed Kabsch step."""
    if me is None or mi is None or me.sum() < 200 or mi.sum() < 200: return None
    surf = lambda m: np.argwhere(m & ~ndi.binary_erosion(m)) * SP
    a, b = surf(me), surf(mi); a = a[:: max(len(a) // 4000, 1)]; tb = cKDTree(b); R_, t_ = np.eye(3), (np.argwhere(mi).mean(0) - np.argwhere(me).mean(0)) * SP
    for _ in range(iters):
        q = a @ R_.T + t_; d, j = tb.query(q); keep = d <= np.percentile(d, 80)
        Rn, tn = kabsch(a[keep], b[j[keep]]); R_, t_ = Rn, tn
    return R_, t_


def drivers2(C, P):
    """Boundary displacement from the observed rigid motion of the neighboring structures and the observed rib motion, blended by inverse squared distance."""
    xb = P["xb"]; E, D, Rs, ts = C.ribs(); names = {"spine": ([f"vertebrae_{n}" for n in VERT], None), "sternum": (["sternum", "costal_cartilages"], None), "heart": (["heart"], None), "liver": (["liver"], None), "spleen": (["spleen"], None), "stomach": (["stomach"], None)}
    cands, info = [], {}
    tr = cKDTree(E); d_r, k_r = tr.query(xb); cands.append((d_r, D[k_r]))
    for nm, (lst, _) in names.items():
        me, mi = C.union("exp", lst), C.union("insp", lst); rt = rigid_from_masks(me, mi)
        if rt is None: continue
        R_, t_ = rt; surf = np.argwhere(me & ~ndi.binary_erosion(me)) * SP; surf = surf[:: max(len(surf) // 6000, 1)]; d, j = cKDTree(surf).query(xb); disp = xb @ R_.T + t_ - xb
        cands.append((d, disp)); info[nm] = dict(shift_mm=[round(float(v), 1) for v in t_ + (R_ - np.eye(3)) @ (surf.mean(0))])
    W = np.stack([1.0 / (np.maximum(d, 1.0) ** 2) for d, _ in cands], 1); U = np.stack([u for _, u in cands], 1); tgt = (W[..., None] * U).sum(1) / W.sum(1, keepdims=True); return tgt, info


def solve(P, target, slip, iters=3000):
    Mc, Bi, nb = P["Mc"], P["Bi"], P["nb"]; K = np.zeros((3, 3, 3)); K[1, 1, 0] = K[1, 1, 2] = K[1, 0, 1] = K[1, 2, 1] = K[0, 1, 1] = K[2, 1, 1] = 1.0
    cnt = ndi.convolve(Mc.astype(np.float32), K, mode="constant"); inside = Mc & (cnt > 0); u = np.zeros(Mc.shape + (3,), np.float32); tn = nb * (nb * target).sum(1, keepdims=True)
    u[tuple(Bi.T)] = tn if slip else target
    for it in range(iters):
        s = np.stack([ndi.convolve(u[..., k] * Mc, K, mode="constant") for k in range(3)], -1); un = np.where(inside[..., None], s / np.maximum(cnt, 1)[..., None], 0)
        if slip: ub = un[tuple(Bi.T)]; un[tuple(Bi.T)] = ub - nb * (nb * ub).sum(1, keepdims=True) + tn
        else: un[tuple(Bi.T)] = target
        u = un.astype(np.float32)
    return u


def slide_fit(P, u0, mask_i, outer=10, inner=400):
    """Sliding surface fit: boundary points may move freely along the surface but must end on the inhale lung surface; interior is the smoothest displacement.
    Each outer step moves every boundary point along the inhale surface normal by its signed distance to that surface, then relaxes the interior."""
    Mc, Bi = P["Mc"], P["Bi"]; xb = P["xb"]; K = np.zeros((3, 3, 3)); K[1, 1, 0] = K[1, 1, 2] = K[1, 0, 1] = K[1, 2, 1] = K[0, 1, 1] = K[2, 1, 1] = 1.0
    cnt = ndi.convolve(Mc.astype(np.float32), K, mode="constant"); inside = Mc & (cnt > 0)
    sd = ndi.distance_transform_edt(~mask_i, sampling=SP) - ndi.distance_transform_edt(mask_i, sampling=SP); sd = ndi.gaussian_filter(sd.astype(np.float32), 1.0); g = np.stack(np.gradient(sd, *SP), -1); g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-6)
    u = u0.copy(); hist = []
    for o in range(outer):
        ub = u[tuple(Bi.T)]; y = xb + ub; idx = (y / SP).T; s_ = ndi.map_coordinates(sd, idx, order=1, mode="nearest"); ni = np.stack([ndi.map_coordinates(g[..., k], idx, order=1, mode="nearest") for k in range(3)], 1)
        ni /= np.maximum(np.linalg.norm(ni, axis=1, keepdims=True), 1e-9); sn = (ni * ub).sum(1) - s_; hist.append(float(np.median(np.abs(s_))))
        for it in range(inner):
            sm = np.stack([ndi.convolve(u[..., k] * Mc, K, mode="constant") for k in range(3)], -1); un = np.where(inside[..., None], sm / np.maximum(cnt, 1)[..., None], 0)
            b = un[tuple(Bi.T)]; un[tuple(Bi.T)] = b - ni * (ni * b).sum(1, keepdims=True) + ni * sn[:, None]; u = un.astype(np.float32)
    ub = u[tuple(Bi.T)]; idx = ((xb + ub) / SP).T; hist.append(float(np.median(np.abs(ndi.map_coordinates(sd, idx, order=1, mode="nearest"))))); return u, hist


def landmark_errors(C, P, u, pe, pi):
    idx = ndi.distance_transform_edt(~P["Mc"], return_indices=True, return_distances=False); uf = u[tuple(idx)]
    lm = np.stack([ndi.map_coordinates(uf[..., k], (pe / SPC).T, order=1, mode="nearest") for k in range(3)], 1); return np.linalg.norm(pe + lm - pi, axis=1)


st = lambda e: dict(mean=round(float(e.mean()), 2), median=round(float(np.median(e)), 2), p95=round(float(np.percentile(e, 95)), 2), max=round(float(e.max()), 2))
if __name__ == "__main__":
    for case in [int(a) for a in sys.argv[1:]]:
        kind = os.environ.get("KIND", "copd"); t0 = time.time(); C = Case(case, kind); P = prepare(C); pe, pi = C.landmarks(); tgt = drivers(C, P)
        if kind == "copd":
            dvf = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/{C.c}_dvf_ca3.npy").astype(np.float32)[::F, ::F, ::F]; ug = np.stack([dvf[..., 2], dvf[..., 1], dvf[..., 0]], -1)
        else: ug = np.zeros(P["Mc"].shape + (3,), np.float32)
        res = dict(case=case, no_registration=st(np.linalg.norm(pe - pi, axis=1)), boundary_points=int(len(P["xb"])), by_class={k: int((P["cls"] == v).sum()) for k, v in (("chest_wall", 0), ("mediastinal", 1), ("diaphragmatic", 2))})
        ub_gpu = ug[tuple(P["Bi"].T)]; res["driver_vs_field_boundary_rms_mm"] = {k: round(float(np.sqrt(((tgt[P["cls"] == v] - ub_gpu[P["cls"] == v]) ** 2).sum(1).mean())), 2) for k, v in (("chest_wall", 0), ("mediastinal", 1), ("diaphragmatic", 2)) if (P["cls"] == v).any()}
        tgt2, info2 = drivers2(C, P); res["rigid_structure_motion"] = info2; res["driver2_vs_field_boundary_rms_mm"] = round(float(np.sqrt(((tgt2 - ub_gpu) ** 2).sum(1).mean())), 2)
        variants = (("observed_drivers_no_slip", tgt, False), ("observed_drivers_sliding", tgt, True), ("blended_drivers_no_slip", tgt2, False), ("blended_drivers_sliding", tgt2, True), ("registration_boundary_no_slip", ub_gpu, False))
        if os.environ.get("FAST"): variants = variants[2:]
        if kind != "copd": variants = (("blended_drivers_no_slip", tgt2, False), ("blended_drivers_sliding", tgt2, True))
        for name, target, slip in variants:
            fcache = f"{R}/lm_{C.c}_{name}.npz"
            u = np.load(fcache)["u"].astype(np.float32) if os.path.exists(fcache) and os.environ.get("REUSE") else solve(P, target, slip); e = landmark_errors(C, P, u, pe, pi); d = np.linalg.norm(u - ug, axis=-1)[P["Mc"]]
            res[name] = dict(tre=st(e), rms_difference_to_field_mm=round(float(np.sqrt((d ** 2).mean())), 2)); np.savez_compressed(f"{R}/lm_{C.c}_{name}.npz", u=u.astype(np.float16), mask=P["Mc"]); print(case, name, res[name], flush=True)
        if "blended_drivers_sliding" in res:
            u0 = np.load(f"{R}/lm_{C.c}_blended_drivers_sliding.npz")["u"].astype(np.float32); u, hist = slide_fit(P, u0, C.union("insp", LOBES)); e = landmark_errors(C, P, u, pe, pi); d = np.linalg.norm(u - ug, axis=-1)[P["Mc"]]
            res["sliding_surface_fit_to_inhale_lung"] = dict(tre=st(e), rms_difference_to_field_mm=round(float(np.sqrt((d ** 2).mean())), 2), median_distance_to_inhale_surface_by_outer_step_mm=[round(h, 2) for h in hist]); np.savez_compressed(f"{R}/lm_{C.c}_sliding_surface_fit.npz", u=u.astype(np.float16), mask=P["Mc"]); print(case, "sliding_surface_fit", res["sliding_surface_fit_to_inhale_lung"], flush=True)
        res["seconds"] = round(time.time() - t0); json.dump(res, open(f"{R}/lm_{C.c}.json", "w"), indent=1)
