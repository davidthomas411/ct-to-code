"""Step-by-step figures showing how each term of the program is built, from case 1 data.

Usage: python scripts/term_figures.py NAME     with NAME in body, rib, ribs, vertebra, vessel, fault, lungsh, material, jacobian, hinge, pleura, recon
Each writes results/terms_<NAME>.png (and a .json with the numbers printed on it). Real data only.
"""
import sys, os, json, ast, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH, LOBES
SP = np.array([2.0, 1.5, 1.5]); C = "copd_01"; R = "results"
rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(p))
ct_e = lambda: rd(f"{DIBH}/data/copd_ds/{C}_exp.nii.gz").astype(np.float32)
seg = lambda n, ph="exp": rd(f"{DIBH}/seg_copd/{C}_{ph}/{n}.nii.gz") > 0
dice = lambda a, b: float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
name = sys.argv[1]; out = f"{R}/terms_{name}"; info = {}


def save(fig, extra=None):
    fig.tight_layout(); fig.savefig(out + ".png", dpi=70); json.dump(extra or info, open(out + ".json", "w"), indent=1, default=float); print("wrote", out)


if name == "body":
    from bodymodel import body_mask, fit
    ct = ct_e(); body = body_mask(ct); fig, ax = plt.subplots(3, 3, figsize=(16, 14)); zs = [30, 75, 120]; th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    for r, z in enumerate(zs):
        m = body[z]; c = np.array(ndi.center_of_mass(m)); rr = np.arange(0, 400 / 1.5, 0.5); meas = np.zeros(len(th))
        for i, t in enumerate(th):
            ok = ndi.map_coordinates(m.astype(np.float32), [c[0] + rr * np.sin(t), c[1] + rr * np.cos(t)], order=0, mode="constant") > 0.5
            f = np.argmax(~ok) if (~ok).any() else len(rr); meas[i] = rr[max(f - 1, 0)] * 1.5
        B = lambda M: np.stack([np.ones(len(th))] + [f(m_ * th) for m_ in range(1, M + 1) for f in (np.cos, np.sin)], 1)
        ax[r, 0].imshow(ct[z], cmap="gray", vmin=-1000, vmax=400, extent=[0, 319.5, 319.5, 0]); ax[r, 0].plot(c[1] * 1.5, c[0] * 1.5, "r+", ms=14)
        for i in range(0, 180, 12): ax[r, 0].plot([c[1] * 1.5, c[1] * 1.5 + meas[i] * np.cos(th[i])], [c[0] * 1.5, c[0] * 1.5 + meas[i] * np.sin(th[i])], "-", color="#ffd60a", lw=0.7)
        ax[r, 0].set_title(f"Slice {z}: centroid (+), rays to the skin", fontsize=10); ax[r, 0].axis("off")
        ax[r, 1].plot(np.degrees(th), meas, "k-", lw=2, label="measured r(theta)")
        for M, col in ((2, "#c0561f"), (6, "#2e7d5b"), (10, "#1f4e79")):
            co = np.linalg.lstsq(B(M), meas, rcond=None)[0]; ax[r, 1].plot(np.degrees(th), B(M) @ co, "-", color=col, lw=1.2, label=f"{M} harmonics ({1 + 2 * M} numbers), RMS error {np.sqrt(((B(M) @ co - meas) ** 2).mean()):.1f} mm")
            info[f"slice{z}_M{M}_rms_mm"] = float(np.sqrt(((B(M) @ co - meas) ** 2).mean()))
        ax[r, 1].set_xlabel("angle theta, degrees"); ax[r, 1].set_ylabel("radius, mm"); ax[r, 1].legend(fontsize=7); ax[r, 1].set_title("Radius against angle, and its Fourier fits")
        ax[r, 2].imshow(ct[z], cmap="gray", vmin=-1000, vmax=400, extent=[0, 319.5, 319.5, 0])
        for M, col in ((2, "#c0561f"), (10, "#1f4e79")):
            co = np.linalg.lstsq(B(M), meas, rcond=None)[0]; rf = B(M) @ co; ax[r, 2].plot(c[1] * 1.5 + rf * np.cos(th), c[0] * 1.5 + rf * np.sin(th), "-", color=col, lw=1.2, label=f"{M} harmonics")
        ax[r, 2].legend(fontsize=7); ax[r, 2].set_title("Fitted contour on the slice"); ax[r, 2].axis("off")
    fig.suptitle("Body contour: one slice at a time, radius of the skin against angle, then a Fourier series (a0, a1, b1, ..., aM, bM)"); save(fig)

elif name in ("rib", "ribs"):
    from skeleton import longest_path, smooth_resample, rib_sections, raster_rib, _frames
    vc = lambda n: np.argwhere(seg(f"vertebrae_T{n}")).mean(0) * SP
    def parts(side, i):
        m = seg(f"rib_{side}_{i}"); sp_pt = vc(i); sec = rib_sections(m, SP, sp_pt); return m, sec
    if name == "rib":
        m, sec = parts("left", 5); lab, nc = ndi.label(m, np.ones((3, 3, 3))); raw = longest_path(m, SP); sm = smooth_resample(raw, 3.0, 4.0)
        if np.linalg.norm(sm[0] - vc(5)) > np.linalg.norm(sm[-1] - vc(5)): sm = sm[::-1]
        vox = np.argwhere(m) * SP; _, k = cKDTree(sm).query(vox); t, n1, n2 = _frames(sm); zz, yy, xx = np.nonzero(m)
        fig, ax = plt.subplots(2, 4, figsize=(20, 10)); a = ax[0, 0]; a.plot(xx * 1.5, zz * 2.0, "s", color="#cccccc", ms=2.5, mew=0); a.plot(raw[:, 2], raw[:, 0], "r.", ms=2); a.set_aspect("equal"); a.set_title(f"1. Mask of rib_left_5 ({int(m.sum())} voxels, {nc} piece).\nRed: skeleton, longest path ({len(raw)} points)")
        a = ax[0, 1]; a.plot(xx * 1.5, zz * 2.0, "s", color="#eeeeee", ms=2.5, mew=0); a.plot(sm[:, 2], sm[:, 0], "-", color="#1f4e79", lw=1); a.plot(sm[:, 2], sm[:, 0], "o", color="#1f4e79", ms=3)
        a.plot(vc(5)[2], vc(5)[0], "g*", ms=14); a.set_aspect("equal"); a.set_title(f"2. Smoothed, resampled every 3 mm: {len(sm)} sections\nsection 0 = end nearest T5 (green star)", fontsize=10)
        ii = len(sm) // 2; a = ax[0, 2]; sel = np.abs(zz * 2.0 - sm[ii, 0]) < 40; a.plot(xx[sel] * 1.5, zz[sel] * 2.0, "s", color="#dddddd", ms=4, mew=0); a.plot(sm[:, 2], sm[:, 0], "-", color="#1f4e79")
        for vec, col, lab_ in ((t[ii], "r", "t (tangent)"), (n1[ii], "g", "n1"), (n2[ii], "b", "n2")): a.annotate("", xy=(sm[ii, 2] + 15 * vec[2], sm[ii, 0] + 15 * vec[0]), xytext=(sm[ii, 2], sm[ii, 0]), arrowprops=dict(arrowstyle="->", color=col, lw=2)); a.text(sm[ii, 2] + 17 * vec[2], sm[ii, 0] + 17 * vec[0], lab_, color=col, fontsize=8)
        a.set_xlim(sm[ii, 2] - 40, sm[ii, 2] + 40); a.set_ylim(sm[ii, 0] - 40, sm[ii, 0] + 40); a.set_aspect("equal"); a.set_title("3. Frame at one section: tangent t,\nn1 and n2 span the plane across the rib", fontsize=10)
        fr = (0.15, 0.5, 0.85)
        for q, f in enumerate(fr):
            i = int(f * (len(sm) - 1)); v = vox[k == i] - sm[i]; v = v - (v @ t[i])[:, None] * t[i]; uv = np.c_[v @ n1[i], v @ n2[i]]; cen = uv.mean(0)
            a = ax[1, q]; a.scatter(uv[:, 0], uv[:, 1], s=40, c="#888888", label=f"{len(uv)} voxels assigned to section {i}")
            a.plot(*cen, "r+", ms=12); z_ = sec[i]; a.add_patch(Ellipse(cen, 2 * z_[3], 2 * z_[4], angle=np.degrees(z_[5]), fill=False, ec="#1f4e79", lw=2)); a.set_aspect("equal"); a.set_xlim(-12, 12); a.set_ylim(-12, 12); a.grid(alpha=.3)
            a.set_xlabel("offset along n1, mm"); a.set_ylabel("offset along n2, mm"); a.set_title(f"4. Section {i} ({int(100 * f)}% along the rib)\nellipse a = {z_[3]:.1f} mm, b = {z_[4]:.1f} mm, phi = {np.degrees(z_[5]):.0f} deg"); a.legend(fontsize=7, loc="lower right")
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sec[:, :3], axis=0), axis=1))]; a = ax[1, 3]; a.plot(s, sec[:, 3], "-", color="#1f4e79", label="a (major semi-axis)"); a.plot(s, sec[:, 4], "-", color="#c0561f", label="b (minor semi-axis)")
        a.set_xlabel("arc length from the vertebra, mm"); a.set_ylabel("mm"); a.legend(); a.set_title("5. The stored numbers: z, y, x, a, b, phi per section")
        ax[0, 3].axis("off"); R_ = raster_rib(sec, m.shape, SP); info.update(rib="rib_left_5", sections=len(sec), numbers=6 * len(sec), dice=dice(R_, m), mask_voxels=int(m.sum()), program_voxels=int(R_.sum()))
        ax[0, 3].text(0, 0.95, f"6. Draw it back\nFor each voxel near the rib: find the nearest\nsection (0.5 mm steps), express the offset in\nthat section's frame (w, u, v), and call it inside if\n|w| is small and (u'/a)^2 + (v'/b)^2 <= 1.\n\nResult for rib_left_5:\n{len(sec)} sections x 6 numbers = {6 * len(sec)} numbers\nDice against the mask = {info['dice']:.3f}\nprogram voxels {int(R_.sum())}, mask voxels {int(m.sum())}", va="top", fontsize=11, family="monospace")
        fig.suptitle("How one rib is fit: rib_left_5, case 1 exhale"); save(fig)
    else:
        picks = [("left", 2), ("left", 5), ("right", 9), ("right", 12)]; fig, ax = plt.subplots(2, 4, figsize=(20, 10))
        for q, (side, i) in enumerate(picks):
            m, sec = parts(side, i); R_ = raster_rib(sec, m.shape, SP); lab, nc = ndi.label(m, np.ones((3, 3, 3))); zz, yy, xx = np.nonzero(m); pz, py, px = np.nonzero(R_)
            a = ax[0, q]; a.plot(xx * 1.5, zz * 2.0, "s", color="#bbbbbb", ms=2.5, mew=0); a.plot(px * 1.5, pz * 2.0, ",", color="#1f4e79", alpha=0.35); a.plot(sec[:, 2], sec[:, 0], "r-", lw=0.8); a.set_aspect("equal")
            a.set_title(f"rib_{side}_{i}: mask in {nc} piece(s)\nDice {dice(R_, m):.3f}, {len(sec)} sections = {6 * len(sec)} numbers", fontsize=10)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sec[:, :3], axis=0), axis=1))]; b = ax[1, q]; b.plot(s, sec[:, 3], "-", color="#1f4e79", label="a"); b.plot(s, sec[:, 4], "-", color="#c0561f", label="b"); b.set_xlabel("arc length, mm"); b.set_ylabel("mm"); b.legend(fontsize=8)
            b.set_title(f"semi-axes along the rib; length {s[-1]:.0f} mm", fontsize=10); info[f"rib_{side}_{i}"] = dict(pieces=int(nc), sections=len(sec), dice=dice(R_, m), length_mm=float(s[-1]))
        fig.suptitle("Four ribs: gray = mask, blue = program drawn back, red = centerline. Right 9 is broken into pieces in the TotalSegmentator mask; right 12 is short"); save(fig)

elif name == "vertebra":
    from skeleton import vertebra_ellipsoids, raster_ellipsoids
    fig, ax = plt.subplots(3, 4, figsize=(18, 13))
    for r, vn in enumerate(("T5", "T9", "L1")):
        m = seg(f"vertebrae_{vn}"); cz, cy, cx = [int(v) for v in np.argwhere(m).mean(0)]; sc = {}
        for K in (1, 3, 6, 12, 16): e = vertebra_ellipsoids(m, SP, K); sc[K] = (dice(raster_ellipsoids(e, m.shape, SP), m), raster_ellipsoids(e, m.shape, SP), e)
        info[vn] = {str(K): round(v[0], 3) for K, v in sc.items()}
        for c_, (K, ttl) in enumerate(((3, "K = 3"), (12, "K = 12"))):
            a = ax[r, c_]; a.imshow(m[cz], cmap="gray_r", alpha=0.5, extent=[0, m.shape[2] * 1.5, m.shape[1] * 1.5, 0]); a.contour(np.arange(m.shape[2]) * 1.5 + 0.75, np.arange(m.shape[1]) * 1.5 + 0.75, sc[K][1][cz], [0.5], colors="#c0561f", linewidths=1.5)
            for e in sc[K][2]:
                if abs(e["center"][0] - cz * 2.0) < 10: a.plot(e["center"][2], e["center"][1], "b.", ms=6)
            a.set_xlim(cx * 1.5 - 45, cx * 1.5 + 45); a.set_ylim(cy * 1.5 + 45, cy * 1.5 - 45); a.set_title(f"{vn} axial, {ttl} ellipsoids (centers blue), Dice {sc[K][0]:.2f}"); a.set_aspect("equal")
        a = ax[r, 2]; a.imshow(m[:, :, cx], cmap="gray_r", alpha=0.5, extent=[0, m.shape[1] * 1.5, 0, m.shape[0] * 2.0], origin="lower"); a.contour(np.arange(m.shape[1]) * 1.5 + 0.75, np.arange(m.shape[0]) * 2.0 + 1.0, sc[12][1][:, :, cx], [0.5], colors="#c0561f", linewidths=1.5)
        a.set_xlim(cy * 1.5 - 45, cy * 1.5 + 45); a.set_ylim(cz * 2.0 - 40, cz * 2.0 + 40); a.set_title(f"{vn} sagittal, K = 12"); a.set_aspect("equal")
        a = ax[r, 3]; ks = list(sc); a.plot(ks, [sc[k][0] for k in ks], "o-", color="#1f4e79"); [a.text(k, sc[k][0] + 0.01, f"{15 * k}", ha="center", fontsize=8) for k in ks]; a.set_xlabel("ellipsoids per vertebra, K"); a.set_ylabel("Dice vs mask"); a.set_ylim(0.3, 1); a.set_title("Dice against K (labels: numbers stored)")
    fig.suptitle("Vertebrae: k-means splits the mask voxels into K clusters; each cluster's mean and covariance give one ellipsoid (semi-axes = sqrt(5) x sd along each principal axis)"); save(fig)

# ------------------------------------------------------------------ vessels
try:
    from local_config import SCRATCH as SCR      # folder holding the vesselness caches (vesselness.py output)
except ImportError:
    SCR = os.environ.get("SCRATCH_DIR", "scratch")


def tree_branches(suffix=""):
    B = []
    for l in open(f"{R}/{C}_exp_tree{suffix}.py"):
        if l.startswith("branch("): a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); B.append(dict(lung=a[0], id=a[1], parent=a[2], pts=np.array(a[3])))
    return B


if name in ("vessel", "fault"):
    d = np.load(f"{SCR}/c1e_v.npz"); V, S, ctn, lung, vox, org = d["V"], d["S"], d["ct"], d["lung"], float(d["vox"]), np.array(d["origin_mm"]); B = tree_branches()
    allp = np.concatenate([np.c_[b["pts"], np.full(len(b["pts"]), b["id"]), np.full(len(b["pts"]), 0 if b["lung"] == "left" else 1)] for b in B])
    vx = lambda p: (p[:3] - org) / vox
    if name == "vessel":
        from skimage.filters import apply_hysteresis_threshold
        from skimage.morphology import skeletonize
        cand = allp[(allp[:, 3] > 2.5) & (allp[:, 3] < 3.5) & (allp[:, 5] == 0)]; c0 = cand[len(cand) // 2]; cz, cy, cx = [int(v) for v in vx(c0)]; h = int(32 / vox)
        sl = (slice(cz - 3, cz + 4), slice(cy - h, cy + h), slice(cx - h, cx + h)); lungc = lung[sl] > 0
        img = np.where(lungc, ctn[sl], -1000).max(0); Vm = V[sl].max(0); mk = apply_hysteresis_threshold(V[sl], 7, 18) & lungc; sk = skeletonize(mk).max(0); ext = [0, 2 * h * vox, 2 * h * vox, 0]
        fig, ax = plt.subplots(2, 3, figsize=(18, 12)); k = ax.ravel()
        k[0].imshow(img, extent=ext, cmap="gray", vmin=-1000, vmax=-200); k[0].set_title("1. Native CT, lung only, 4.4 mm slab (max), 0.625 mm voxels")
        k[1].imshow(np.clip(Vm, 0, 60), extent=ext, cmap="magma"); k[1].set_title("2. Tube filter V = max over 8 scales of sigma^2 (-l2)(1 - |l3|/|l2|)")
        k[2].imshow(img, extent=ext, cmap="gray", vmin=-1000, vmax=-200); k[2].contour(np.linspace(0, 2 * h * vox, mk.max(0).shape[1]), np.linspace(0, 2 * h * vox, mk.max(0).shape[0]), mk.max(0), [0.5], colors="#ff3b30", linewidths=0.8); k[2].set_title("3. Hysteresis threshold on V (low 7, high 18) = vessel mask (red outline)")
        k[3].imshow(img, extent=ext, cmap="gray", vmin=-1000, vmax=-200); yy, xx = np.nonzero(sk); k[3].plot(xx * vox, yy * vox, "y.", ms=2); k[3].set_title("4. Skeleton of the mask (yellow): one voxel wide centerline")
        k[4].imshow(img, extent=ext, cmap="gray", vmin=-1000, vmax=-200); cm = plt.get_cmap("viridis"); n_br = 0
        for b in B:
            if b["lung"] != "left": continue
            p = b["pts"].copy(); p[:, :3] = (p[:, :3] - org) / vox; inb = (np.abs(p[:, 0] - cz) <= 3) & (np.abs(p[:, 1] - cy) < h) & (np.abs(p[:, 2] - cx) < h)
            if inb.sum() < 2: continue
            n_br += 1; q = p[inb]; k[4].plot((q[:, 2] - cx + h) * vox, (q[:, 1] - cy + h) * vox, "-", color=cm((b["id"] % 17) / 17), lw=1.5)
            for r_ in q: k[4].add_patch(Circle(((r_[2] - cx + h) * vox, (r_[1] - cy + h) * vox), r_[3] * vox, fill=False, ec=cm((b["id"] % 17) / 17), lw=0.5))
        k[4].set_xlim(0, 2 * h * vox); k[4].set_ylim(2 * h * vox, 0); k[4].set_title(f"5. Program: {n_br} branches in view, each a polyline; circles = stored radius")
        k[5].imshow(img, extent=ext, cmap="gray", vmin=-1000, vmax=-200); Sm = np.where(sk, S[sl].max(0), np.nan); sc = k[5].scatter(xx * vox, yy * vox, c=Sm[yy, xx], s=8, cmap="plasma", vmin=0.7, vmax=8); plt.colorbar(sc, ax=k[5], fraction=0.04, label="best filter scale sigma, mm (radius = sqrt(2) sigma)"); k[5].set_title("6. Radius: the scale sigma at which the filter responded most")
        for a in k: a.set_xlabel("mm"); 
        info.update(center_mm=[float(v) for v in c0[:3]], branches_in_view=n_br); fig.suptitle("How the vessel tree is built: one 40 mm region of the left lung, axial, case 1 exhale"); save(fig)
    else:
        Bo = tree_branches("_scale"); allo = np.concatenate([np.c_[b["pts"], np.full(len(b["pts"]), b["id"]), np.full(len(b["pts"]), 0 if b["lung"] == "left" else 1)] for b in Bo]); big = allo[allo[:, 3] >= 8.0]; chosen = []
        for p in big[np.argsort(-big[:, 3])]:
            if all(np.linalg.norm(p[:3] - q[:3]) > 40 for q in chosen): chosen.append(p)
            if len(chosen) == 4: break
        normal = []
        for target in (0.8, 1.2, 2.0, 3.0):
            m = allp[(np.abs(allp[:, 3] - target) < 0.12) & (lung[tuple(np.clip(np.round((allp[:, :3] - org) / vox).astype(int), 0, np.array(lung.shape) - 1).T)] > 0)]; normal.append(m[len(m) // 3])
        fig, ax = plt.subplots(2, 4, figsize=(20, 10)); h = int(30 / vox); cm = plt.get_cmap("tab10")
        for row, (lab, pts, col) in enumerate((("typical radius, new method", normal, "#2e7d5b"), ("old method: r = 11.3 mm (red); new method: separate vessels (green)", chosen, "#ff3b30"))):
            for q, p in enumerate(pts):
                zc, yc, xc = [int(v) for v in vx(p)]; y0, x0 = max(yc - h, 0), max(xc - h, 0); crop = ctn[zc, y0:yc + h, x0:xc + h]; a = ax[row, q]
                a.imshow(crop, cmap="gray", vmin=-1000, vmax=200, extent=[0, crop.shape[1] * vox, crop.shape[0] * vox, 0]); cy_, cx_ = (yc - y0) * vox, (xc - x0) * vox
                if row == 1: a.add_patch(Circle((cx_, cy_), p[3], fill=False, ec="#ff3b30", lw=2))
                else: a.add_patch(Circle((cx_, cy_), p[3], fill=False, ec="#2e7d5b", lw=2))
                n_in = 0
                if row == 1:
                    for r_ in allp:
                        pz, py, px = vx(r_); dz = (pz - zc) * vox
                        if abs(dz) <= r_[3] and abs(py - yc) < h and abs(px - xc) < h: n_in += 1; a.add_patch(Circle(((px - x0) * vox, (py - y0) * vox), np.sqrt(max(r_[3] ** 2 - dz ** 2, 0.04)), fill=False, ec="#2e7d5b", lw=1.5))
                a.set_title(f"{lab}\nold r = {p[3]:.1f} mm" + (f", {n_in} new tree points cut by this slice" if row == 1 else f"; new r = {p[3]:.2f} mm"), fontsize=9); a.set_xlabel("mm")
        info["old_large_points"] = [dict(radius_mm=float(p[3]), branch=int(p[4])) for p in chosen]; info["old_points_r_ge_8mm"] = int((allo[:, 3] >= 8).sum()); info["old_points_total"] = int(len(allo)); info["new_points_r_ge_8mm"] = int((allp[:, 3] >= 8).sum()); info["new_points_total"] = int(len(allp)); info["new_radius_max_mm"] = float(allp[:, 3].max())
        fig.suptitle("Top: typical points, new radius (green). Bottom: the four places where the old method stored 11.3 mm (red); the new tree has separate vessels there (green)", fontsize=11); save(fig)

# ------------------------------------------------------------------ lung surface
if name == "lungsh":
    src = open(os.path.join(os.path.dirname(__file__), "lungsurface.py")).read().split("dice = lambda")[0]; keep = out; sys.argv = ["x", "1", f"{SCR}/dummy"]; exec(src); out = keep
    ls = json.load(open(f"{R}/{C}_lungsurface.json"))["scores"]; fig, ax = plt.subplots(2, 5, figsize=(22, 9)); pol = np.linspace(0.05, np.pi - 0.05, 60); az = np.linspace(-np.pi, np.pi, 120); PP, AA = np.meshgrid(pol, az, indexing="ij")
    dirs = np.stack([np.cos(PP), np.sin(PP) * np.sin(AA), np.sin(PP) * np.cos(AA)], -1).reshape(-1, 3)
    for r, nm in enumerate(("lung_left", "lung_upper_lobe_right")):
        lobes = {"lung_left": ["lung_upper_lobe_left", "lung_lower_lobe_left"], "lung_upper_lobe_right": ["lung_upper_lobe_right"]}[nm]; m = np.zeros(L_ if False else (151, 213, 213), bool) if False else None
        mm = np.zeros(rd(f"{DIBH}/seg_copd/{C}_exp/{LOBES[0]}.nii.gz").shape, bool)
        for l in lobes: mm |= seg(l)
        c = np.argwhere(mm).mean(0) * SP; rf, rl = rays(mm, c, dirs); rr = rl.reshape(PP.shape); a = ax[r, 0]; im = a.imshow(rr, extent=[-180, 180, 180, 0], aspect="auto", cmap="viridis"); plt.colorbar(im, ax=a, fraction=0.04, label="mm")
        a.set_title(f"{nm}: measured radius r(direction), mm\n(distance to the last lung voxel along each ray; hull convention)"); a.set_xlabel("azimuth, degrees"); a.set_ylabel("polar angle from z, degrees")
        d3 = fib(3000); rl3 = rays(mm, c, d3)[1]
        for q, Ld in enumerate((2, 4, 8, 12)):
            B = basis(d3, Ld); coef = np.linalg.solve(B.T @ B + 1e-3 * np.eye(B.shape[1]), B.T @ np.maximum(rl3, 0)); fit_ = (basis(dirs, Ld) @ coef).reshape(PP.shape); a = ax[r, q + 1]
            im = a.imshow(fit_, extent=[-180, 180, 180, 0], aspect="auto", cmap="viridis", vmin=rr.min(), vmax=rr.max()); sc_ = [s for s in ls if s["phase"] == "exp" and s["name"] == nm and s["degree"] == Ld]
            a.set_title(f"degree {Ld}: {(Ld + 1) ** 2} coefficients + center\nRMS error {np.sqrt(((fit_ - rr) ** 2).mean()):.1f} mm" + (f", voxel Dice {sc_[0]['dice']:.3f}" if sc_ else "")); a.set_xlabel("azimuth, degrees")
            info[f"{nm}_L{Ld}_rms_mm"] = float(np.sqrt(((fit_ - rr) ** 2).mean()))
    fig.suptitle("Lung surface: measure the radius in every direction from the centroid, then fit real spherical harmonics (the 3D analogue of the body contour's Fourier series)"); save(fig)

# ------------------------------------------------------------------ material
if name == "material":
    ct = ct_e(); fig, ax = plt.subplots(2, 3, figsize=(17, 9)); items = []
    def er(m): return ndi.binary_erosion(m, iterations=1)
    lungm = np.zeros(ct.shape, bool)
    for l in LOBES: lungm |= seg(l)
    par = ndi.binary_erosion(lungm, iterations=2) & (ct < -500)
    rib = np.zeros(ct.shape, bool)
    for i in range(1, 13):
        for sd in ("left", "right"): rib |= seg(f"rib_{sd}_{i}")
    items = [("lung parenchyma", par), ("liver", er(seg("liver"))), ("heart", er(seg("heart"))), ("skeletal muscle (autochthon, left)", er(seg("autochthon_left"))), ("aorta", er(seg("aorta"))), ("ribs", er(rib))]
    for a, (nm, m) in zip(ax.ravel(), items):
        v = ct[m]; a.hist(v, bins=80, color="#888888"); a.axvline(v.mean(), color="#c0561f", lw=2); a.axvspan(v.mean() - v.std(), v.mean() + v.std(), color="#c0561f", alpha=0.15)
        a.set_title(f"{nm}\n{len(v):,} voxels, mean {v.mean():.0f} HU, SD {v.std():.0f} HU"); a.set_xlabel("HU"); info[nm] = dict(voxels=int(len(v)), mean=float(v.mean()), sd=float(v.std()))
    fig.suptitle("Material term: the HU values inside each TotalSegmentator structure (masks eroded by one voxel). The program stores the mean (orange) and SD (band) per class"); save(fig)

# ------------------------------------------------------------------ expansion J
if name == "jacobian":
    src = open(os.path.join(os.path.dirname(__file__), "ventilation.py")).read().split("zc = int(")[0].replace('np.savez_compressed(out + "_samples.npz"', 'np.savez_compressed(out + "_x.npz"'); keep = out; sys.argv = ["x", "1", f"{SCR}/dummyv"]; exec(src); out = keep
    yc = int(np.argwhere(sel)[:, 1].mean()); fig, ax = plt.subplots(2, 3, figsize=(18, 12)); ext = [0, ct_e_.shape[2] * 1.5 if False else ct_e.shape[2] * 1.5, 0, ct_e.shape[0] * 2.0]; lungm = lung_e[:, yc]
    mag = np.linalg.norm(u, axis=-1)[:, yc][::-1]; Jm = np.where(sel[:, yc], Js[:, yc], np.nan)[::-1]; ez = (Fm[:, yc, :, 2, 2])[::-1]
    for a, (img, ttl, kw) in zip(ax.ravel()[:4], ((np.where(lungm, ct_e[:, yc], np.nan)[::-1], "1. Exhale CT, coronal", dict(cmap="gray", vmin=-1000, vmax=-300)), (np.where(lungm, mag, np.nan), "2. Displacement |u| from the registration field, mm (exhale to inhale)", dict(cmap="viridis")),
                                      (np.where(lungm, ez, np.nan), "3. One entry of F = I + grad u: 1 + d(uz)/dz (stretch along z)", dict(cmap="coolwarm", vmin=0.7, vmax=1.7)), (Jm, "4. J = det(F): local volume ratio inhale / exhale", dict(cmap="viridis", vmin=0.9, vmax=1.9)))):
        im = a.imshow(img, extent=ext, **kw); a.set_title(ttl, fontsize=10); a.axis("off")
        if "cmap" in kw and kw["cmap"] != "gray": plt.colorbar(im, ax=a, fraction=0.04)
    idx = np.argwhere(sel); picks = []
    for f in (0.15, 0.5, 0.85):
        zt = np.quantile(idx[:, 0], f); cand = idx[(idx[:, 0] == int(round(zt))) & (np.abs(idx[:, 1] - yc) < 8)]; picks.append(cand[len(cand) // 2])
    lines = ["5. Worked examples (case 1, parenchyma voxels)\n"]
    info["examples"] = []
    for q, p in enumerate(picks):
        z_, y_, x_ = p; Fv = Fm[z_, y_, x_]; uu = u[z_, y_, x_]
        lines.append(f"voxel (z,y,x) = ({z_},{y_},{x_})\n  u (dx,dy,dz) = ({uu[0]:.1f}, {uu[1]:.1f}, {uu[2]:.1f}) mm\n  diag(F) = ({Fv[0,0]:.2f}, {Fv[1,1]:.2f}, {Fv[2,2]:.2f}),  J = det F = {J[z_, y_, x_]:.2f}  (smoothed {Js[z_, y_, x_]:.2f})\n  HU exhale {ct_e[z_, y_, x_]:.0f}, HU inhale at x+u {ct_w[z_, y_, x_]:.0f}\n  smoothed density rho = (1000+HU)/1000: exhale {rho_e[z_, y_, x_]:.3f}, inhale {rho_w[z_, y_, x_]:.3f}\n  J from density = rho_exhale / rho_inhale = {Jh[z_, y_, x_]:.2f}\n")
        info["examples"].append(dict(voxel=[int(z_), int(y_), int(x_)], u_mm=[float(v) for v in uu], J_field=float(J[z_, y_, x_]), J_field_smoothed=float(Js[z_, y_, x_]), HU_exhale=float(ct_e[z_, y_, x_]), HU_inhale_warped=float(ct_w[z_, y_, x_]), J_density=float(Jh[z_, y_, x_])))
    ax[1, 1].axis("off"); ax[1, 1].text(0, 1, "\n".join(lines), va="top", fontsize=8.5, family="monospace")
    ax[1, 2].axis("off"); ax[1, 2].text(0, 1, "How J is built\n\n1. u(x): registration field, mm, exhale -> inhale\n2. F = I + grad u (3 x 3, derivatives in mm)\n3. J = det F  (volume ratio, > 1 = expansion)\n\nSecond, independent estimate from density\n\n4. rho = (1000 + HU) / 1000\n5. warp the inhale CT to the exhale grid with u\n6. smooth both densities (sigma 2 voxels,\n   parenchyma-weighted)\n7. J_density = rho_exhale / rho_inhale(x + u)\n   (tissue + blood mass per element conserved)\n\nVentilation (fractional volume change) = J - 1", va="top", fontsize=10, family="monospace")
    fig.suptitle("Expansion term J: from the registration field and from CT density"); save(fig)

# ------------------------------------------------------------------ hinge
if name == "hinge":
    src = open(os.path.join(os.path.dirname(__file__), "skeleton_program.py")).read().split("# ---- figure")[0]; keep = out; sys.argv = ["x", "1", f"{SCR}/dummyh"]; exec(src); out = keep
    from skeleton import rot_axis
    picks = [("left", 3), ("left", 7), ("right", 5)]; fig, ax = plt.subplots(1, 3, figsize=(18, 8)); fd = {x["name"]: x for x in fit}
    for a, key in zip(ax, picks):
        r = ribs[key]; nm = f"rib_{key[0]}_{key[1]}"; I = ribs_i[key]["sec"][:, :3]; E0 = r["sec"][:, :3]; E1 = E0 @ Rs.T + ts; j1 = r["joint"] @ Rs.T + ts; a1 = Rs @ r["axis"]; th = np.radians(fd[nm]["hinge_angle_deg"]); Eh = j1 + (E1 - j1) @ rot_axis(a1, th).T
        a.plot(E0[:, 2], E0[:, 0], "-", color="#1f4e79", label="exhale rib"); a.plot(I[:, 2], I[:, 0], "-", color="#c0561f", label="inhale rib"); a.plot(E1[:, 2], E1[:, 0], ":", color="#1f4e79", label="exhale after rigid spine fit"); a.plot(Eh[:, 2], Eh[:, 0], "--", color="#2e7d5b", lw=2, label="after hinge rotation")
        a.plot(j1[2], j1[0], "k*", ms=14, label="joint (costovertebral end)"); a.annotate("", xy=(j1[2] + 40 * a1[2], j1[0] + 40 * a1[0]), xytext=(j1[2], j1[0]), arrowprops=dict(arrowstyle="->", lw=2)); a.text(j1[2] + 42 * a1[2], j1[0] + 42 * a1[0], "hinge axis\n(first 25 mm of the rib)", fontsize=8)
        f_ = fd[nm]; a.set_title(f"{nm}: hinge angle {f_['hinge_angle_deg']:.1f} deg\ndistance to inhale rib, mm: none {f_['none_mm']}, spine {f_['spine_rigid_mm']},\nhinge {f_['hinge_mm']}, free rotation {f_['rotation3_mm']}", fontsize=10); a.set_aspect("equal"); a.legend(fontsize=7); a.set_xlabel("x, mm (coronal view)"); a.set_ylabel("z, mm")
        info[nm] = f_
    fig.suptitle("Rib hinge term: rigid spine fit, then rotate the exhale rib about its hinge axis through the joint by one angle, chosen to minimize the distance to the inhale rib"); save(fig)

# ------------------------------------------------------------------ pleura
if name == "pleura":
    z = np.load(f"{R}/{C}_pleura_points.npz"); ct = ct_e(); pj = json.load(open(f"{R}/{C}_pleura.json")); B_, cls, Pw, nw, u_in, u_rib, ok = z["B"], z["cls"], z["Pw"], z["nw"], z["u_in"], z["u_rib"], z["ok"]
    fig, ax = plt.subplots(1, 3, figsize=(20, 7.5)); zc = int(np.median(B_[:, 0])); a = ax[0]; a.imshow(ct[zc], cmap="gray", vmin=-1000, vmax=400, extent=[0, ct.shape[2] * 1.5, ct.shape[1] * 1.5, 0])
    cols = {0: "#00a0ff", 1: "#ff3b30", 2: "#34c759"}; names = {0: "chest wall", 1: "mediastinal", 2: "diaphragmatic"}; m = B_[:, 0] == zc
    for c_ in (0, 1, 2): mm = m & (cls == c_); a.plot(B_[mm, 2] * 1.5, B_[mm, 1] * 1.5, ".", color=cols[c_], ms=3, label=f"{names[c_]}")
    a.legend(fontsize=8); a.set_title("1. Boundary of the lung mask, split by what lies 4 mm outside it", fontsize=10); a.axis("off")
    a = ax[1]; a.imshow(ct[zc], cmap="gray", vmin=-1000, vmax=400, extent=[0, ct.shape[2] * 1.5, ct.shape[1] * 1.5, 0]); sel = np.nonzero(ok & (np.abs(Pw[:, 0] - zc * 2.0) < 6))[0][::6]
    a.quiver(Pw[sel, 2], Pw[sel, 1], u_in[sel, 2], u_in[sel, 1], color="#ff9500", angles="xy", scale_units="xy", scale=1, width=0.004, label="lung just inside (field)")
    a.quiver(Pw[sel, 2], Pw[sel, 1], u_rib[sel, 2], u_rib[sel, 1], color="#00a0ff", angles="xy", scale_units="xy", scale=1, width=0.004, label="nearest rib (rib program, exhale to inhale)")
    a.legend(fontsize=8, loc="lower right"); a.set_title("2. In-plane displacement at chest-wall points (arrows, 1:1 mm).\nThe tangential difference of the two arrows is the slip", fontsize=10); a.axis("off")
    a = ax[2]; sl = pj["slip_by_height"]; labs = ["inferior", "middle", "superior"]; x = np.arange(3)
    a.bar(x - 0.2, [sl[k]["lung_displacement_median_mm"] for k in labs], 0.4, label="lung displacement"); a.bar(x + 0.2, [sl[k]["slip_vs_rib_median_mm"] for k in labs], 0.4, label="tangential slip against the rib")
    a.plot(x, [sl[k]["slip_field_median_mm"] for k in labs], "k^", label="slip inside vs outside in the field itself"); a.set_xticks(x); a.set_xticklabels(labs); a.set_ylabel("median, mm"); a.legend(fontsize=8)
    s_ = pj["slip"]; a.set_title(f"3. Chest-wall points, thirds of the lung height\noverall median slip {s_['tangential_slip_vs_rib_mm']['median']} mm (p90 {s_['tangential_slip_vs_rib_mm']['p90']}); normal mismatch {s_['normal_mismatch_vs_rib_mm']['median']} mm", fontsize=10)
    fig.suptitle("Pleural interface: the lung is not attached to the chest wall; it moves with it along the normal and slides along the tangent"); save(fig, pj)

# ------------------------------------------------------------------ reconstruction
if name == "recon":
    d = np.load(f"{R}/{C}_exp_full_recon_lungsh_k10_volume.npz"); P = d["P"].astype(np.float32); ct = ct_e(); fig, ax = plt.subplots(3, 3, figsize=(16, 15)); zs = [30, 75, 120]
    for r, zz in enumerate(zs):
        ax[r, 0].imshow(ct[zz], cmap="gray", vmin=-1000, vmax=400); ax[r, 0].set_title(f"Slice {zz}: CT"); ax[r, 1].imshow(P[zz], cmap="gray", vmin=-1000, vmax=400); ax[r, 1].set_title("Program drawn back (HU model per class)")
        im = ax[r, 2].imshow(ct[zz] - P[zz], cmap="coolwarm", vmin=-300, vmax=300); ax[r, 2].set_title("CT minus program, HU"); plt.colorbar(im, ax=ax[r, 2], fraction=0.04)
        for a in ax[r]: a.axis("off")
    rec = json.load(open(f"{R}/{C}_exp_full_recon_lungsh_k10.json")); v = [x for x in rec["variants"] if x["name"].startswith("+ heart")][0]; info.update(R2=v["R2"], RMSE_HU=v["RMSE_HU"], numbers=rec["numbers"])
    fig.suptitle(f"Everything drawn back: contour (1,050 numbers), lung surfaces, ribs, vertebrae, other bones, vessel tree, class-mean HU. R2 {v['R2']}, RMSE {v['RMSE_HU']} HU over the body"); save(fig)
