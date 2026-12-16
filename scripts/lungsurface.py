"""Lung surface program: each lobe, and each whole lung, as a radial surface r(direction) in real spherical harmonics about its centroid.

Usage: python scripts/lungsurface.py CASE out_prefix
Per structure: center (mm) and (L+1)^2 coefficients; voxel (z, y, x) is inside if its distance from the center is at most r(direction).
Directions use the polar axis z; azimuth = atan2(y, x). Rays are cast on 3000 Fibonacci directions; r is the distance to the first exit
('first') or the last inside voxel ('hull'); the better of the two by Dice is kept per structure. Reference = TotalSegmentator lobe masks.
Writes <out>.json (scores per structure, degree and phase), <out>_exp.py and <out>_insp.py (programs at degree 12), <out>_L12.npz (rendered lung masks for the floor).
"""
import sys, os, json, time, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
from scipy import special
sys.path.insert(0, os.path.dirname(__file__)); from native import DIBH, LOBES
case, out = int(sys.argv[1]), sys.argv[2]; SP = np.array([2.0, 1.5, 1.5]); t0 = time.time()


def fib(n):
    i = np.arange(n) + 0.5; cz = 1 - 2 * i / n; ph = np.pi * (1 + 5 ** 0.5) * i; s = np.sqrt(1 - cz ** 2); return np.stack([cz, s * np.sin(ph), s * np.cos(ph)], 1)   # (z, y, x)


def basis(n, L):
    pol = np.arccos(np.clip(n[:, 0], -1, 1)); az = np.arctan2(n[:, 1], n[:, 2]); cols = []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            Y = special.sph_harm_y(l, abs(m), pol, az) if hasattr(special, "sph_harm_y") else special.sph_harm(abs(m), l, az, pol)
            cols.append(np.sqrt(2) * (Y.real if m >= 0 else Y.imag) if m != 0 else Y.real)
    return np.stack(cols, 1)


def rays(mask, c_mm, dirs, step=1.0, rmax=260.0):
    r = np.arange(0, rmax, step); P = c_mm[None, None, :] + r[None, :, None] * dirs[:, None, :]; idx = (P / SP).reshape(-1, 3).T
    ins = ndi.map_coordinates(mask.astype(np.uint8), idx, order=0, mode="constant").reshape(len(dirs), len(r)) > 0
    first = np.where((~ins).any(1), np.argmax(~ins, axis=1), len(r)) * step; last = (len(r) - 1 - np.argmax(ins[:, ::-1], axis=1)) * step * ins.any(1)
    return first - step, last


def fit(mask, L, N=3000):
    c = np.argwhere(mask).mean(0) * SP; d = fib(N); rf, rl = rays(mask, c, d); B = basis(d, L); lam = 1e-3; res = {}
    for k, r in (("first", rf), ("hull", rl)):
        res[k] = np.linalg.solve(B.T @ B + lam * np.eye(B.shape[1]), B.T @ np.maximum(r, 0))
    return c, res


_LOOK = {}


def render(c, coef, L, shape):
    """Evaluate r(direction) once on 60,000 Fibonacci directions, then give each voxel the r of its nearest direction (angular step about 3 mm at 100 mm radius)."""
    from scipy.spatial import cKDTree
    if "t" not in _LOOK: _LOOK["d"] = fib(60000); _LOOK["t"] = cKDTree(_LOOK["d"])
    d, t = _LOOK["d"], _LOOK["t"]; rdir = basis(d, L) @ coef
    r_max = float(rdir.max()) + 3; lo = np.maximum(np.floor((c - r_max) / SP).astype(int), 0); hi = np.minimum(np.ceil((c + r_max) / SP).astype(int) + 1, shape)
    zz, yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]; V = np.stack([zz, yy, xx], -1).reshape(-1, 3) * SP - c; rho = np.linalg.norm(V, axis=1)
    near = rho < r_max; ins = np.zeros(len(V), bool); n = V[near] / np.maximum(rho[near, None], 1e-9); _, k = t.query(n, workers=-1); ins[near] = rho[near] <= rdir[k]
    out = np.zeros(shape, bool); out[tuple(np.round((V[ins] + c) / SP).astype(int).T)] = True; return out


dice = lambda a, b: float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(p)) > 0
res = dict(case=case, scores=[]); lines = {}; L12 = {}
for ph in ("exp", "insp"):
    seg = (os.environ["SEG_TEMPLATE"].format(case=case, ph={"exp": os.environ.get("PH_EXP", "exp"), "insp": os.environ.get("PH_INSP", "insp")}[ph]) if os.environ.get("SEG_TEMPLATE") else f"{DIBH}/seg_copd/copd_{case:02d}_{ph}"); M = {l: rd(f"{seg}/{l}.nii.gz") for l in LOBES}
    M["lung_left"] = M["lung_upper_lobe_left"] | M["lung_lower_lobe_left"]; M["lung_right"] = M["lung_upper_lobe_right"] | M["lung_middle_lobe_right"] | M["lung_lower_lobe_right"]; shape = M["lung_left"].shape
    lines[ph] = ["# Lung surfaces, radial real spherical harmonics. surface(name, degree, center_mm(z, y, x), mode, coefficients). Polar axis z, azimuth atan2(y, x)."]
    for nm, m in M.items():
        if os.environ.get("LUNGS_ONLY") and nm not in ("lung_left", "lung_right"): continue
        degs = ((4, 8, 12, 16) if ph == "exp" else (12,)) if not (os.environ.get("LUNGS_ONLY") or os.environ.get("DEGREE12_ONLY")) else (12,)   # DEGREE12_ONLY=1: skip the degree sweep (4, 8, 16), which is only a score table
        for L in degs:
            c, cf = fit(m, L); best = None
            for mode, coef in cf.items():
                R = render(c, coef, L, shape); d = dice(R, m)
                if best is None or d > best[0]: best = (d, mode, coef, R)
            d, mode, coef, R = best
            res["scores"].append(dict(phase=ph, name=nm, degree=L, numbers=3 + (L + 1) ** 2, mode=mode, dice=round(d, 4), volume_L_mask=round(float(m.sum() * 4.5e-6), 3), volume_L_program=round(float(R.sum() * 4.5e-6), 3)))
            print(res["scores"][-1], f"{time.time() - t0:.0f}s", flush=True)
            if L == 12:
                lines[ph].append(f"surface({nm!r}, {L}, {np.round(c, 1).tolist()}, {mode!r}, {np.round(coef, 2).tolist()})"); L12[f"{ph}_{nm}"] = R
    open(f"{out}_{ph}.py", "w").write("\n".join(lines[ph]) + "\n")
np.savez_compressed(out + "_L12.npz", **L12)
sc = res["scores"]
for ph in ("exp", "insp"):
    for nm in ("lung_left", "lung_right"):
        pass
res["median_dice_by_degree_exp"] = {str(L): round(float(np.median([s["dice"] for s in sc if s["phase"] == "exp" and s["degree"] == L])), 3) for L in ((4, 8, 12, 16) if not (os.environ.get("LUNGS_ONLY") or os.environ.get("DEGREE12_ONLY")) else (12,))}
res["median_dice_L12_insp"] = round(float(np.median([s["dice"] for s in sc if s["phase"] == "insp" and s["degree"] == 12])), 3)
json.dump(res, open(out + ".json", "w"), indent=1); print(res["median_dice_by_degree_exp"], res["median_dice_L12_insp"], f"{time.time() - t0:.0f}s")
