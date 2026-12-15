"""Animation of the exhale-to-inhale parameter change of the program (case 1): ribs, spine, lung surfaces, body contour, vessel tree.

Usage: python scripts/animate.py CASE out.gif
Parameters interpolated with t from 0 (exhale) to 1 (inhale):
  ribs      one hinge angle each (t x angle) about the hinge axis through the joint, after the rigid spine transform (rotation and translation interpolated)
  lungs     the spherical-harmonic surface coefficients and centers, linear in t
  body      the contour coefficients and centers of the knot slices, linear in t
  vessels   exhale tree points moved by t x the displacement of the sliding-boundary harmonic lung model (motion_model2.py, variant F; median landmark error about 15 mm)
Faint gray / red dashed lines: the actual exhale and inhale lung masks (TotalSegmentator) in the same plane. Real data.
"""
import sys, os, ast, json, numpy as np, scipy.ndimage as ndi, SimpleITK as sitk
from scipy.spatial.transform import Rotation as Rot, Slerp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from sh import basis, read_surfaces
from native import DIBH, LOBES
from skeleton import rot_axis, kabsch
from bodymodel import body_mask, fit as bfit
case, out = int(sys.argv[1]), sys.argv[2]; R = "results"; c_ = f"copd_{case:02d}"; SP = np.array([2.0, 1.5, 1.5]); rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(p))
E, I = read_surfaces(f"{R}/{c_}_lungsurface_exp.py"), read_surfaces(f"{R}/{c_}_lungsurface_insp.py")
vn = ["C7"] + [f"T{i}" for i in range(1, 13)] + ["L1"]; ce, ci = [], []; seg = lambda n, ph: rd(f"{DIBH}/seg_copd/{c_}_{ph}/{n}.nii.gz") > 0
for n in vn:
    a, b = seg(f"vertebrae_{n}", "exp"), seg(f"vertebrae_{n}", "insp")
    if a.sum() > 100 and b.sum() > 100: ce.append(np.argwhere(a).mean(0) * SP); ci.append(np.argwhere(b).mean(0) * SP)
ce, ci = np.array(ce), np.array(ci); Rs, ts = kabsch(ce, ci); rv = Rot.from_matrix(Rs).as_rotvec(); cen0 = ce.mean(0)
def spine_t(t):                                      # rigid transform at fraction t: rotation about the exhale centroid, translation interpolated
    Rt = Rot.from_rotvec(t * rv).as_matrix(); tt = cen0 + t * ((Rs @ cen0 + ts) - cen0) - Rt @ cen0; return Rt, tt
hinge = {x["name"]: x["hinge_angle_deg"] for x in json.load(open(f"{R}/{c_}_skeleton_hinge.json"))["per_rib"]}; ribs = []; vert = []
for l in open(f"{R}/{c_}_skeleton_exp.py"):
    if l.startswith("rib("):
        a = ast.literal_eval("(" + l[4:l.rindex(")")] + ")"); nm = f"rib_{a[0]}_{a[1]}"
        if nm in hinge: ribs.append(dict(sec=np.array(a[5]), j=np.array(a[3]), ax=np.array(a[4]), ang=np.radians(hinge[nm])))
    elif l.startswith("vertebra("): a = ast.literal_eval("(" + l[9:l.rindex(")")] + ")"); vert.append(np.array(a[2]))
vert = np.array(vert)
def rib_t(r, t):
    Rt, tt = spine_t(1.0)                              # full spine transform, as in the fit; the hinge rotation is scaled by t and the spine part by t below
    Rt, tt = spine_t(t); j = r["j"] @ Rt.T + tt; ax = Rt @ r["ax"]; E1 = r["sec"][:, :3] @ Rt.T + tt; return j + (E1 - j) @ rot_axis(ax, t * r["ang"]).T
# body contour knots
ctE = rd(f"{DIBH}/data/copd_ds/{c_}_exp.nii.gz").astype(np.float32); ctI = rd(f"{DIBH}/data/copd_ds/{c_}_insp.nii.gz").astype(np.float32); bE, bI = body_mask(ctE), body_mask(ctI)
kE, ME = bfit(bE, 20.0, 10); kI, MI = bfit(bI, 20.0, 10); zE = {k["z"]: k for k in kE}; zI = {k["z"]: k for k in kI}; zc = sorted(set(zE) & set(zI))
def contour(z, t):
    zs = np.array(zc); C = np.array([(1 - t) * np.array(zE[k]["c"]) + t * np.array(zI[k]["c"]) for k in zc]); A = np.array([(1 - t) * np.array(zE[k]["coef"]) + t * np.array(zI[k]["coef"]) for k in zc])
    c = np.array([np.interp(z, zs, C[:, 0]), np.interp(z, zs, C[:, 1])]); a = np.array([np.interp(z, zs, A[:, j]) for j in range(A.shape[1])]); th = np.linspace(0, 2 * np.pi, 181)
    r = a[0] + sum(a[2 * m - 1] * np.cos(m * th) + a[2 * m] * np.sin(m * th) for m in range(1, MI + 1)); return c[1] + r * np.cos(th), c[0] + r * np.sin(th)
# vessel tree and displacement field
tree = []
for l in open(f"{R}/{c_}_exp_tree.py"):
    if l.startswith("branch("): a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); tree.append(np.array(a[3]))
tp = np.concatenate(tree); tp = tp[tp[:, 3] >= 1.6]; z_ = np.load(f"{R}/{c_}_motion2_F_kinematic_boundary_sliding.npz"); uc = z_["u"].astype(np.float32); mk = z_["mask"]; f = 3
idx = ndi.distance_transform_edt(~mk, return_indices=True, return_distances=False); uf = uc[tuple(idx)]; U = np.stack([ndi.map_coordinates(uf[..., k], (tp[:, :3] / (SP * f)).T, order=1, mode="nearest") for k in range(3)], 1)
# lung outlines
def lung_outline(t, plane, c_plane):
    xs = []
    for nm in ("lung_left", "lung_right"):
        e, i = E[nm], I[nm]; c = (1 - t) * e["c"] + t * i["c"]; th = np.linspace(0, 2 * np.pi, 181)
        d = np.stack([np.cos(th), np.zeros_like(th), np.sin(th)], 1) if plane == "coronal" else np.stack([np.zeros_like(th), np.sin(th), np.cos(th)], 1)
        r = basis(d, e["L"]) @ ((1 - t) * e["coef"] + t * i["coef"]); P = c + r[:, None] * d; xs.append(P)
    return xs
lungE = np.zeros(ctE.shape, bool); lungI = np.zeros(ctE.shape, bool)
for l in LOBES: lungE |= seg(l, "exp"); lungI |= seg(l, "insp")
yc = int(np.mean([E["lung_left"]["c"][1], E["lung_right"]["c"][1]]) / 1.5); z0 = 150.0; zi0 = int(z0 / 2)
frames = []; ts_ = list(0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 14))); ts_ = ts_ + ts_[::-1][1:-1]
for t in ts_:
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.4), dpi=80)
    a = ax[0]; a.contour(np.arange(lungE.shape[2]) * 1.5, np.arange(lungE.shape[0]) * 2.0, lungE[:, yc], [0.5], colors="#bbbbbb", linewidths=0.8); a.contour(np.arange(lungE.shape[2]) * 1.5, np.arange(lungE.shape[0]) * 2.0, lungI[:, yc], [0.5], colors="#ff3b30", linewidths=0.8, linestyles="--")
    for P in lung_outline(t, "coronal", yc): a.plot(P[:, 2], P[:, 0], "-", color="#1f4e79", lw=2)
    for r in ribs: p = rib_t(r, t); a.plot(p[:, 2], p[:, 0], "-", color="#c0561f", lw=0.8)
    Rt, tt = spine_t(t); vp = vert @ Rt.T + tt; a.plot(vp[:, 2], vp[:, 0], "k.-", lw=1, ms=4)
    pm = tp[:, :3] + t * U; sel = np.abs(pm[:, 1] - yc * 1.5) < 12; a.scatter(pm[sel, 2], pm[sel, 0], s=2 + 4 * tp[sel, 3], c="#2e7d5b", alpha=0.6, linewidths=0)
    a.set_aspect("equal"); a.set_xlim(0, 320); a.set_ylim(0, 310); a.set_title("Coronal", fontsize=10); a.axis("off")
    a = ax[1]; a.contour(np.arange(lungE.shape[2]) * 1.5, np.arange(lungE.shape[1]) * 1.5, lungE[zi0], [0.5], colors="#bbbbbb", linewidths=0.8); a.contour(np.arange(lungE.shape[2]) * 1.5, np.arange(lungE.shape[1]) * 1.5, lungI[zi0], [0.5], colors="#ff3b30", linewidths=0.8, linestyles="--")
    x_, y_ = contour(z0 / 2.0, t); a.plot(x_, y_, "-", color="#555555", lw=1.5)
    for P in lung_outline(t, "axial", z0): a.plot(P[:, 2], P[:, 1], "-", color="#1f4e79", lw=2)
    for r in ribs:
        p = rib_t(r, t); s = np.abs(p[:, 0] - z0) < 5; a.plot(p[s, 2], p[s, 1], ".", color="#c0561f", ms=4)
    a.plot(vp[:, 2][np.abs(vp[:, 0] - z0) < 12], vp[:, 1][np.abs(vp[:, 0] - z0) < 12], "ko", ms=5); sel = np.abs(pm[:, 0] - z0) < 6; a.scatter(pm[sel, 2], pm[sel, 1], s=2 + 4 * tp[sel, 3], c="#2e7d5b", alpha=0.6, linewidths=0)
    a.set_aspect("equal"); a.set_xlim(0, 320); a.set_ylim(300, 0); a.set_title("Axial, z = 150 mm", fontsize=10); a.axis("off")
    fig.suptitle(f"t = {t:.2f}  (0 exhale, 1 inhale).  blue: lung surfaces, orange: ribs, green: vessels, black: spine, dark gray: body. Gray / red dashed: actual exhale / inhale lung masks", fontsize=8)
    fig.canvas.draw(); frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).convert("P", palette=Image.ADAPTIVE, colors=128)); plt.close(fig)
frames[0].save(out, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True); print("wrote", out, len(frames), "frames", os.path.getsize(out) // 1024, "kB")
