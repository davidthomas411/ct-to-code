"""Articulated rib cage and spine of one case: program (ribs with elliptic sections, vertebrae as ellipsoids, joints, contacts), and a hinge-angle fit exhale to inhale.

Usage: python scripts/skeleton_program.py CASE out_prefix
Writes <out>_exp.py (the program), <out>_exp.json (scores), <out>_hinge.json (fit), <out>.png (figure).
Hinge fit: rigid transform of the spine from vertebral centroids, then one rotation angle per rib about its hinge axis through the costovertebral joint.
The hinge axis is the rib's own direction over the first 25 mm from the vertebra (a heuristic, not a measured anatomical axis).
Scores use centerline distances to the inspiration rib, not landmarks. Reference masks are TotalSegmentator segmentations.
"""
import sys, os, json, time, numpy as np, SimpleITK as sitk
from scipy.optimize import minimize_scalar, minimize
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH
from skeleton import rib_sections, raster_rib, vertebra_ellipsoids, raster_ellipsoids, kabsch, rot_axis
from tree import dice

case, out = int(sys.argv[1]), sys.argv[2]; SP = np.array([2.0, 1.5, 1.5]); t0 = time.time()
VERT = ["C7"] + [f"T{i}" for i in range(1, 13)] + ["L1"]


def load(phase):
    seg = f"{DIBH}/seg_copd/copd_{case:02d}_{phase}"; ld = lambda n: (sitk.GetArrayFromImage(sitk.ReadImage(f"{seg}/{n}.nii.gz")) > 0) if os.path.exists(f"{seg}/{n}.nii.gz") else None
    return ld


def build(phase):
    ld = load(phase); V, ribs = {}, {}; shape = None
    for n in VERT:
        m = ld(f"vertebrae_{n}")
        if m is None or m.sum() < 100: continue
        shape = m.shape; V[n] = dict(mask=m, cen=np.argwhere(m).mean(0) * SP, ell=vertebra_ellipsoids(m, SP, 12))
    for side in ("left", "right"):
        for i in range(1, 13):
            m = ld(f"rib_{side}_{i}"); vn = f"T{i}"
            if m is None or m.sum() < 100 or vn not in V: continue
            try: sec = rib_sections(m, SP, V[vn]["cen"])
            except (ValueError, IndexError) as e: print(f"rib_{side}_{i} left out: {e}", flush=True); continue          # a fragment too small to give a centerline; the feature vector holds NaN for it
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sec[:, :3], axis=0), axis=1))]; k = max(2, int(np.searchsorted(s, 25.0)))
            ax = sec[min(k, len(sec) - 1), :3] - sec[0, :3]; ax /= np.linalg.norm(ax)
            ribs[(side, i)] = dict(mask=m, sec=sec, joint=sec[0, :3].copy(), axis=ax, parent=vn)
    cart = ld("costal_cartilages"); stn = ld("sternum"); front = (cart if cart is not None else 0) | (stn if stn is not None else 0)
    return V, ribs, shape, front


V, ribs, shape, front = build("exp")
lines = ["# Articulated rib cage and spine. mm, (z, y, x). vertebra(name, parent, joint, ellipsoids=[[center(3), semi-axes(3), rotation(9, columns are axes)], ...])",
         "# rib(side, number, parent, joint, axis, sections=[[z, y, x, a, b, phi], ...]); contact(rib, structure, distance_mm) = anterior end to sternum or costal cartilage."]
order = [n for n in VERT if n in V]; low = order[-1]
for j, n in enumerate(order):
    par = "None" if n == low else repr(order[j + 1])
    ell = [np.round(np.r_[e["center"], e["axes"], e["R"].ravel()], 2).tolist() for e in V[n]["ell"]]
    lines.append(f"vertebra({n!r}, {par}, {np.round(V[n]['cen'], 1).tolist()}, {ell})")
ftree = cKDTree(np.argwhere(front) * SP); rs, vs, nums = [], [], 0
for n in order:
    vs.append(dict(name=n, voxels=int(V[n]["mask"].sum()), ellipsoids=len(V[n]["ell"]), dice=round(float(dice(raster_ellipsoids(V[n]["ell"], shape, SP), V[n]["mask"])), 3))); nums += 15 * len(V[n]["ell"])
for (side, i), r in sorted(ribs.items()):
    R = raster_rib(r["sec"], shape, SP); d, _ = ftree.query(r["sec"][-1, :3]); nums += 6 * len(r["sec"]) + 6
    rs.append(dict(name=f"rib_{side}_{i}", voxels=int(r["mask"].sum()), sections=len(r["sec"]), dice=round(float(dice(R, r["mask"])), 3), anterior_end_to_sternum_or_cartilage_mm=round(float(d), 1), length_mm=round(float(np.linalg.norm(np.diff(r["sec"][:, :3], axis=0), axis=1).sum()), 1)))
    r["raster"] = R
    lines.append(f"rib({side!r}, {i}, {r['parent']!r}, {np.round(r['joint'], 1).tolist()}, {np.round(r['axis'], 3).tolist()}, {np.round(r['sec'], 2).tolist()})")
    lines.append(f"contact('rib_{side}_{i}', 'sternum_or_costal_cartilage', {rs[-1]['anterior_end_to_sternum_or_cartilage_mm']})")
allm = np.zeros(shape, bool); allp = np.zeros(shape, bool)
for r in ribs.values(): allm |= r["mask"]; allp |= r["raster"]
for n in order: allm |= V[n]["mask"]; allp |= raster_ellipsoids(V[n]["ell"], shape, SP)
tot = dict(ribs=len(rs), vertebrae=len(vs), numbers=int(nums), dice_union=round(float(dice(allp, allm)), 3), rib_dice_median=round(float(np.median([r["dice"] for r in rs])), 3),
           vertebra_dice_median=round(float(np.median([v["dice"] for v in vs])), 3), seconds=round(time.time() - t0))
open(out + "_exp.py", "w").write("\n".join(lines) + "\n"); json.dump(dict(total=tot, ribs=rs, vertebrae=vs), open(out + "_exp.json", "w"), indent=1); print(tot, flush=True)
if os.environ.get("EXP_ONLY"): sys.exit(0)      # single-phase scan: skip the exhale-to-inhale hinge fit and the figure

# ---- hinge fit, exhale -> inhale
Vi, ribs_i, _, _ = build("insp"); common = [n for n in order if n in Vi]
A = np.array([V[n]["cen"] for n in common]); B = np.array([Vi[n]["cen"] for n in common]); Rs, ts = kabsch(A, B)
spine = dict(vertebrae=len(common), rms_before_mm=round(float(np.sqrt(((A - B) ** 2).sum(1).mean())), 2), rms_after_mm=round(float(np.sqrt(((A @ Rs.T + ts - B) ** 2).sum(1).mean())), 2))
print(spine, flush=True); fit = []
def cost(E, I, tI, tE):  # mean of the two median nearest-point distances
    return 0.5 * (np.median(tI.query(E)[0]) + np.median(tE.query(I)[0]))
for key, r in sorted(ribs.items()):
    if key not in ribs_i: continue
    I = ribs_i[key]["sec"][:, :3]; tI = cKDTree(I); E0 = r["sec"][:, :3]; c0 = cost(E0, I, tI, cKDTree(E0))
    E1 = E0 @ Rs.T + ts; j1 = r["joint"] @ Rs.T + ts; a1 = Rs @ r["axis"]; c1 = cost(E1, I, tI, cKDTree(E1))
    f = lambda th: cost(j1 + (E1 - j1) @ rot_axis(a1, th).T, I, tI, cKDTree(j1 + (E1 - j1) @ rot_axis(a1, th).T))
    grid = np.linspace(-0.5, 0.5, 41); g = [f(t) for t in grid]; t0_ = grid[int(np.argmin(g))]; o = minimize_scalar(f, bounds=(t0_ - 0.03, t0_ + 0.03), method="bounded"); th = o.x; c2 = o.fun
    def f3(w):
        ang = np.linalg.norm(w); Rm = np.eye(3) if ang < 1e-9 else rot_axis(w, ang); E = j1 + (E1 - j1) @ Rm.T; return cost(E, I, tI, cKDTree(E))
    o3 = minimize(f3, np.zeros(3), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=400)); c3 = o3.fun
    fit.append(dict(name=f"rib_{key[0]}_{key[1]}", none_mm=round(float(c0), 2), spine_rigid_mm=round(float(c1), 2), hinge_mm=round(float(c2), 2), rotation3_mm=round(float(c3), 2), hinge_angle_deg=round(float(np.degrees(th)), 1), rotation3_deg=round(float(np.degrees(np.linalg.norm(o3.x))), 1)))
    print(fit[-1], flush=True)
med = lambda k: round(float(np.median([x[k] for x in fit])), 2)
hres = dict(spine=spine, ribs=len(fit), median_mm=dict(none=med("none_mm"), spine_rigid=med("spine_rigid_mm"), hinge_1dof=med("hinge_mm"), rotation_3dof=med("rotation3_mm")),
            hinge_angle_deg_median_abs=round(float(np.median(np.abs([x["hinge_angle_deg"] for x in fit]))), 1), per_rib=fit)
json.dump(hres, open(out + "_hinge.json", "w"), indent=1); print(hres["median_mm"], hres["hinge_angle_deg_median_abs"], spine)

# ---- figure
ld = load("exp"); import scipy.ndimage as ndi
ct = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/copd_{case:02d}_exp.nii.gz")).astype(np.float32)
zs = np.nonzero(allm.any(axis=(1, 2)))[0]; levels = [int(zs.min() + f * (zs.max() - zs.min())) for f in (0.3, 0.55, 0.8)]; ext = [0, shape[2] * 1.5, 0, shape[1] * 1.5]
fig = plt.figure(figsize=(16, 15)); gs = fig.add_gridspec(3, 3)
for r_, z in enumerate(levels[:2]):
    ax = [fig.add_subplot(gs[0, 2 * 0 + c]) for c in range(3)] if r_ == 0 else None
fig.clf(); gs = fig.add_gridspec(3, 3)
for c_, z in enumerate(levels):
    pr, bm = allp[z], allm[z]; rgb = np.zeros(pr.shape + (3,)); rgb[pr & bm] = .85; rgb[pr & ~bm] = (.85, .25, .1); rgb[~pr & bm] = (.15, .4, .85)
    a = fig.add_subplot(gs[0, c_]); a.imshow(rgb, extent=ext); a.set_title(f"Axial slice {z}: gray both, red program only, blue mask only"); a.axis("off")
a = fig.add_subplot(gs[1, :2]); names = [x["name"].replace("rib_", "").replace("left_", "L").replace("right_", "R") for x in fit]; xx = np.arange(len(fit)); w = 0.2
for k, (lab_, key) in enumerate([("no registration", "none_mm"), ("spine rigid", "spine_rigid_mm"), ("+ hinge angle (1 per rib)", "hinge_mm"), ("+ free rotation (3 per rib)", "rotation3_mm")]):
    a.bar(xx + (k - 1.5) * w, [x[key] for x in fit], w, label=lab_)
a.set_xticks(xx); a.set_xticklabels(names, rotation=90, fontsize=8); a.set_ylabel("rib centerline distance to inspiration, mm"); a.legend(fontsize=8); a.set_title("Exhale rib program against the inspiration rib")
a = fig.add_subplot(gs[1, 2]); a.scatter([int(x["name"].split("_")[-1]) for x in fit], [x["hinge_angle_deg"] for x in fit], c=["#1f4e79" if "left" in x["name"] else "#c0561f" for x in fit]); a.axhline(0, color="#999", lw=.5)
a.set_xlabel("rib number (blue left, orange right)"); a.set_ylabel("fitted hinge angle, degrees"); a.set_title("Hinge angle per rib")
# coronal overlay of rib centerlines: exp, insp, exp after hinge fit
a = fig.add_subplot(gs[2, :]); k0 = {x["name"]: x for x in fit}
for key, r in sorted(ribs.items()):
    if key not in ribs_i: continue
    nm = f"rib_{key[0]}_{key[1]}"; I = ribs_i[key]["sec"][:, :3]; E1 = r["sec"][:, :3] @ Rs.T + ts; j1 = r["joint"] @ Rs.T + ts; a1 = Rs @ r["axis"]; Eh = j1 + (E1 - j1) @ rot_axis(a1, np.radians(k0[nm]["hinge_angle_deg"])).T
    a.plot(r["sec"][:, 2], r["sec"][:, 0], "-", color="#1f4e79", lw=1, label="exhale" if key == ("left", 1) else None); a.plot(I[:, 2], I[:, 0], "-", color="#c0561f", lw=1, label="inhale" if key == ("left", 1) else None)
    a.plot(Eh[:, 2], Eh[:, 0], "--", color="#2e7d5b", lw=1, label="exhale after spine + hinge fit" if key == ("left", 1) else None)
a.set_aspect("equal"); a.legend(fontsize=8); a.set_xlabel("x, mm"); a.set_ylabel("z, mm"); a.set_title("Rib centerlines, coronal view")
fig.suptitle(f"COPDgene case {case}: articulated rib cage and spine"); fig.tight_layout(); fig.savefig(out + ".png", dpi=75); print("wrote", out + ".png")
