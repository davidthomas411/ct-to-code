"""Low-dimensional motion model of the lungs, exhale -> inhale, scored on the 300 DIR-Lab landmarks.

Usage: python scripts/motion_model.py CASE out_prefix
Model: each lung is a star-shaped body, radial surface r(d) in spherical harmonics about its center c (lungsurface.py). A point x inside a lung maps to
x' = c' + s r'(d) d  with  d = (x - c) / |x - c|,  s = |x - c| / r(d)  (same relative radius, same direction), where primed quantities are inhale.
The inhale surface is the exhale surface plus the difference of the coefficients up to degree Lm (the numbers that move): Lm = 0 is a shift and an isotropic scale, etc.
Scores: target registration error on the 300 landmarks (exhale position mapped to the inhale scan), against no registration and the GPU registration field.
Landmarks: 1-based voxel indices of the original CT; conversion as in dibh-itv copd_tre.py.
"""
import sys, os, json, numpy as np, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from sh import fib, basis, read_surfaces
from native import DIBH, IN_PLANE
case, out = int(sys.argv[1]), sys.argv[2]; R = "results"; c_ = f"copd_{case:02d}"


def landmarks():
    s = IN_PLANE[case - 1]; sp = (s, s, 2.5); src = f"{DIBH}/data/dirlab_copd/copd{case}/copd{case}/copd{case}"; nz = os.path.getsize(src + "_eBHCT.img") // (512 * 512 * 2)
    lm = lambda tag: (lambda q: np.stack([(q[:, 0] - 1) * sp[0], (q[:, 1] - 1) * sp[1], (nz - q[:, 2]) * sp[2]], 1))(np.loadtxt(f"{src}_300_{tag}_xyz_r1.txt")[:, :3])
    pe, pi = lm("eBH"), lm("iBH"); return pe[:, ::-1].copy(), pi[:, ::-1].copy()          # (z, y, x) mm


def lung_map(pts, E, I, Lm):
    """Map exhale points to inhale with the two-lung radial model; Lm = None keeps the full inhale surface, -1 keeps only the shift of the centers."""
    best_s = np.full(len(pts), np.inf); xn = np.zeros_like(pts)
    for nm in ("lung_left", "lung_right"):
        e, i = E[nm], I[nm]; v = pts - e["c"]; rho = np.linalg.norm(v, axis=1); d = v / np.maximum(rho[:, None], 1e-9); B = basis(d, e["L"])
        re = B @ e["coef"]; delta = i["coef"] - e["coef"]
        if Lm is not None: delta = np.where(np.arange(len(delta)) < ((Lm + 1) ** 2 if Lm >= 0 else 0), delta, 0.0)
        ri = re + B @ delta; s = rho / np.maximum(re, 1e-6); upd = s < best_s; best_s[upd] = s[upd]; xn[upd] = (i["c"] + (s[:, None] * ri[:, None] * d))[upd]
    return xn, best_s


if __name__ == "__main__":
    E, I = read_surfaces(f"{R}/{c_}_lungsurface_exp.py"), read_surfaces(f"{R}/{c_}_lungsurface_insp.py"); pe, pi = landmarks(); SP = np.array([2.0, 1.5, 1.5])
    dvf = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/{c_}_dvf_ca3.npy").astype(np.float32); uz = np.stack([dvf[..., 2], dvf[..., 1], dvf[..., 0]], -1)
    ugpu = np.stack([ndi.map_coordinates(uz[..., k], (pe / SP).T, order=1, mode="nearest") for k in range(3)], 1)
    st = lambda e: dict(mean=round(float(e.mean()), 2), median=round(float(np.median(e)), 2), p95=round(float(np.percentile(e, 95)), 2), max=round(float(e.max()), 2))
    res = dict(case=case, landmarks=len(pe), no_registration=st(np.linalg.norm(pe - pi, axis=1)), gpu_registration=st(np.linalg.norm(pe + ugpu - pi, axis=1)), lung_model={})
    _, s_in = lung_map(pe, E, I, None); res["landmarks_with_relative_radius_above_1"] = int((s_in > 1).sum())
    for Lm in (-1, 0, 1, 2, 3, 4, 6, 8, 12):
        xn, _ = lung_map(pe, E, I, Lm); n_par = 6 + ((Lm + 1) ** 2 if Lm >= 0 else 0) * 2; res["lung_model"][str(Lm)] = dict(parameters_changed=n_par, **st(np.linalg.norm(xn - pi, axis=1)))
        print(Lm, res["lung_model"][str(Lm)], flush=True)
    print("none", res["no_registration"], "gpu", res["gpu_registration"]); json.dump(res, open(out + ".json", "w"), indent=1)
