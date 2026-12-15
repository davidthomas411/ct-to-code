"""Body contour model: the skin surface as a radial Fourier series in each axial slice, interpolated between knot slices.

Per knot slice: center (y0, x0) and radial function r(theta) = a0 + sum_m (a_m cos m theta + b_m sin m theta), m = 1..M, in mm.
Numbers per knot: 2 + 1 + 2M. Rays are cast from the slice centroid and stop at the first voxel outside the body, so the model is star-shaped per slice
(arms touching the trunk and anything concave are not represented). This is a baseline, not the final body model.

Usage: python scripts/bodymodel.py CASE PHASE out_prefix
Writes <out>.json (Dice for several settings) and <out>.py (the chosen program).
"""
import sys, os, json, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__)); from native import DIBH
SP = np.array([2.0, 1.5, 1.5])


def body_mask(ct):
    b = np.stack([ndi.binary_fill_holes(ndi.binary_opening(s > -300, iterations=2)) for s in ct]); lab, _ = ndi.label(b)
    return lab == (np.bincount(lab.ravel())[1:].argmax() + 1)


def fit(body, knot_mm=20.0, M=10, nth=180):
    zs = np.unique(np.r_[np.arange(0, body.shape[0], max(int(round(knot_mm / SP[0])), 1)), body.shape[0] - 1]); th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    B = np.stack([np.ones(nth)] + [f(m * th) for m in range(1, M + 1) for f in (np.cos, np.sin)], 1); knots = []
    for z in zs:
        m = body[z]
        if m.sum() < 50: knots.append(None); continue
        c = np.array(ndi.center_of_mass(m)); rr = np.arange(0, 400 / 1.5, 0.5); r = np.zeros(nth)
        for i, t in enumerate(th):
            y = c[0] + rr * np.sin(t) * 1.0; x = c[1] + rr * np.cos(t) * 1.0; ok = ndi.map_coordinates(m.astype(np.float32), [y, x], order=0, mode="constant") > 0.5
            first = np.argmax(~ok) if (~ok).any() else len(rr); r[i] = rr[max(first - 1, 0)] * 1.5
        coef = np.linalg.lstsq(B, r, rcond=None)[0]; knots.append(dict(z=int(z), c=(c * SP[1:]).tolist(), coef=coef.tolist()))
    return [k for k in knots if k is not None], M


def render(knots, M, shape):
    z = np.array([k["z"] for k in knots]); C = np.array([k["c"] for k in knots]); A = np.array([k["coef"] for k in knots]); out = np.zeros(shape, bool)
    yy, xx = np.mgrid[0:shape[1], 0:shape[2]]; Y, X = yy * SP[1], xx * SP[2]
    for s in range(shape[0]):
        if s < z[0] or s > z[-1]: continue
        c = np.array([np.interp(s, z, C[:, 0]), np.interp(s, z, C[:, 1])]); a = np.array([np.interp(s, z, A[:, j]) for j in range(A.shape[1])])
        dy, dx = Y - c[0], X - c[1]; rho = np.hypot(dy, dx); t = np.arctan2(dy, dx); r = a[0] + sum(a[2 * m - 1] * np.cos(m * t) + a[2 * m] * np.sin(m * t) for m in range(1, M + 1))
        out[s] = rho <= r
    return out


dice = lambda a, b: 2.0 * (a & b).sum() / max(a.sum() + b.sum(), 1)
if __name__ == "__main__":
    case, phase, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; c = f"copd_{case:02d}_{phase}"
    ct = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/{c}.nii.gz")).astype(np.float32); body = body_mask(ct); rows = []
    for knot_mm in (40.0, 20.0, 10.0):
        for M in (6, 10, 16):
            kn, M_ = fit(body, knot_mm, M); R = render(kn, M_, body.shape); nums = len(kn) * (3 + 2 * M)
            rows.append(dict(knot_spacing_mm=knot_mm, harmonics=M, knots=len(kn), numbers=nums, dice=round(float(dice(R, body)), 4), body_voxels=int(body.sum()), model_voxels=int(R.sum()))); print(rows[-1], flush=True)
    best = [r for r in rows if r["knot_spacing_mm"] == 20.0 and r["harmonics"] == 10][0]; kn, M_ = fit(body, 20.0, 10)
    open(out + ".py", "w").write("# Body contour. knot(z_slice, center_y_mm, center_x_mm, [a0, a1, b1, ..., aM, bM] mm); M = %d\n" % M_ + "\n".join(f"knot({k['z']}, {k['c'][0]:.1f}, {k['c'][1]:.1f}, {np.round(k['coef'], 2).tolist()})" for k in kn) + "\n")
    json.dump(dict(settings=rows, chosen=best), open(out + ".json", "w"), indent=1)
