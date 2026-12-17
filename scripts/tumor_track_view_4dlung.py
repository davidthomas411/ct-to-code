"""Look at the tracked tumor motion of 4D-Lung sessions on the cropped CT (scripts/tumor_roi_4dlung.py).

Usage: python -I scripts/tumor_track_view_4dlung.py OUT_NAME KEY [KEY ...] [--t1 DIR] [--t2 DIR]       KEY = <patient number>_<last 8 characters of the study uid>, for example 109_60832263
Writes results/tumor_track_view_4dlung/OUT_NAME.png. DIR: folders of tracker results (default --t1 results/tumor_track_4dlung, the translation tracker, scripts/tumor_track_4dlung.py or its variants; --t2 results/tumor_track2_4dlung, the deformable tracker,
scripts/tumor_track2_4dlung.py; a folder that does not exist or lacks the session is left out). The reference phase and the displacements are those of the --t1 files.
One block per session: coronal CT (top) and sagittal CT (middle) through the centroid of the clinic's tumor contour on the reference phase, in the reference phase (left) and in the phase where the --t1 tracker puts the tumor farthest from
its reference position in the SI direction (right); the planes are fixed in patient coordinates. Bottom: CT value along the SI line through that centroid, mean over a 9 mm square column, both phases on the same axes.
Cyan: the clinic's tumor contour of the phase shown where it crosses the plane. Yellow: the contour of the reference phase moved by the displacement of the --t1 tracker. Blue dotted: moved by the displacement of the --t2 tracker.
Dashed red line: height of the reference centroid. CT window -1100 to 300 HU. Real CT only (TCIA 4D-Lung); nothing is drawn or simulated except the lines named above.
"""
import sys, os, glob, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROI = "results/tumor_roi_4dlung"; HALF_XY = 50.0; HALF_Z = 45.0


def load(key, d1, d2):
    pid, s8 = key.split("_"); j = glob.glob(f"{ROI}/{pid}_*_{s8}.json")[0]; base = os.path.basename(j)[:-5]; meta = json.load(open(j)); z = np.load(j[:-5] + ".npz")
    rd = lambda d: json.load(open(f"{d}/{base}.json")) if os.path.exists(f"{d}/{base}.json") else None
    return base, meta, z, rd(d1), rd(d2)


def slab(z, p, axis, pos_mm):
    """2D slice of phase p: axis 'y' (coronal: x horizontal) or 'x' (sagittal: y horizontal) at the physical position pos_mm; returns image, mask, horizontal coordinates (mm), vertical coordinates (mm)."""
    o = z[f"origin{p}"]; sp = z[f"spacing{p}"]; ct = z[f"ct{p}"]; mk = z[f"mask{p}"]; assert np.allclose(z[f"direction{p}"], np.eye(3).ravel())
    zz = o[2] + sp[2] * np.arange(ct.shape[0])
    if axis == "y": i = int(np.clip(round((pos_mm - o[1]) / sp[1]), 0, ct.shape[1] - 1)); im = ct[:, i, :]; m = mk[:, i, :]; h = o[0] + sp[0] * np.arange(ct.shape[2])
    else: i = int(np.clip(round((pos_mm - o[0]) / sp[0]), 0, ct.shape[2] - 1)); im = ct[:, :, i]; m = mk[:, :, i]; h = o[1] + sp[1] * np.arange(ct.shape[1])
    return im, m, h, zz


def panel(ax, z, p, ref, axis, c, d1, d2, title):
    pos = c[1] if axis == "y" else c[0]; im, m, h, zz = slab(z, p, axis, pos); hc = c[0] if axis == "y" else c[1]; dh = h[1] - h[0]; dz = zz[1] - zz[0]
    ax.imshow(im, cmap="gray", vmin=-1100, vmax=300, origin="lower", extent=(h[0] - dh / 2, h[-1] + dh / 2, zz[0] - dz / 2, zz[-1] + dz / 2), aspect="equal", interpolation="nearest")
    if m.any(): ax.contour(h, zz, m.astype(float), levels=[0.5], colors="#00e5ff", linewidths=1.0)
    for d, col, ls in ((d1, "#ffd400", "-"), (d2, "#4d7cff", ":")):
        if d is None: continue
        imr, mr, hr, zr = slab(z, ref, axis, pos - (d[1] if axis == "y" else d[0]))      # the reference contour in the plane that the displacement carries into the plane shown
        if mr.any(): ax.contour(hr + (d[0] if axis == "y" else d[1]), zr + d[2], mr.astype(float), levels=[0.5], colors=col, linewidths=1.2, linestyles=ls)
    ax.axhline(c[2], color="#ff3030", lw=0.8, ls="--"); ax.set_xlim(hc - HALF_XY, hc + HALF_XY); ax.set_ylim(c[2] - HALF_Z, c[2] + HALF_Z); ax.set_title(title, fontsize=7.5); ax.set_xticks([]); ax.set_yticks([])


def profile(z, p, c, half=4.5):
    o = z[f"origin{p}"]; sp = z[f"spacing{p}"]; ct = z[f"ct{p}"].astype(float); i0 = int(round((c[0] - o[0]) / sp[0])); j0 = int(round((c[1] - o[1]) / sp[1])); n = int(round(half / sp[0]))
    col = ct[:, max(j0 - n, 0):j0 + n + 1, max(i0 - n, 0):i0 + n + 1].mean((1, 2)); return o[2] + sp[2] * np.arange(ct.shape[0]), col


def session_figure(axs, key, d1, d2):
    base, meta, z, t1, t2 = load(key, d1, d2); ref = t1["reference_phase"]; ph = meta["phases"]; mk = z[f"mask{ref}"].astype(bool); idx = np.argwhere(mk); c = np.array(z[f"origin{ref}"]) + np.array(z[f"spacing{ref}"]) * idx.mean(0)[::-1]
    D1 = {p: np.array(t1["phases"][str(p)]["displacement_mm"]) for p in ph}; D2 = {p: np.array(t2["phases"][str(p)]["displacement_mm"]) for p in ph} if t2 and t2.get("error") is None and t2.get("reference_phase") == ref else {}
    ext = max(ph, key=lambda p: abs(D1[p][2])); cl = meta["clinic_tumor_centroid_by_phase"]; rng_c = np.ptp([cl[str(p)][2] for p in ph]) if all(cl.get(str(p)) for p in ph) else float("nan")
    for r, axis in enumerate(("y", "x")):
        for k, p in enumerate((ref, ext)):
            s = f"{p}%" + (" (reference)" if p == ref else f", tracker dz {D1[p][2]:+.1f} mm" + (f", deformable {D2[p][2]:+.1f}" if p in D2 else ""))
            panel(axs[r][k], z, p, ref, axis, c, D1[p] if p != ref else None, D2.get(p) if p != ref else None, ("coronal " if axis == "y" else "sagittal ") + s)
    ax = axs[2]
    for p, col, lab in ((ref, "#000", f"{ref}% (reference)"), (ext, "#d00", f"{ext}%")):
        zz, v = profile(z, p, c); ax.plot(zz - c[2], v, color=col, lw=1.1, label=lab)
    ax.axvline(0, color="#ff3030", lw=0.8, ls="--"); ax.set_xlim(-HALF_Z, HALF_Z); ax.set_xlabel("z minus reference centroid z (mm)", fontsize=7); ax.set_ylabel("HU, 9 mm column", fontsize=7); ax.legend(fontsize=7, frameon=False); ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    axs[0][0].set_ylabel(f"{key}: contour SI range {rng_c:.1f} mm,\ntracker {np.ptp([D1[p][2] for p in ph]):.1f} mm" + (f", deformable {np.ptp([D2[p][2] for p in ph]):.1f} mm" if D2 else ""), fontsize=7.5)


if __name__ == "__main__":
    a = sys.argv[1:]; d1 = "results/tumor_track_4dlung"; d2 = "results/tumor_track2_4dlung"
    if "--t1" in a: i = a.index("--t1"); d1 = a[i + 1]; del a[i:i + 2]
    if "--t2" in a: i = a.index("--t2"); d2 = a[i + 1]; del a[i:i + 2]
    name = a[0]; keys = a[1:]; os.makedirs("results/tumor_track_view_4dlung", exist_ok=True); nrow = len(keys)
    fig = plt.figure(figsize=(8.4, 8.4 * nrow)); gs = fig.add_gridspec(nrow, 1, hspace=0.12)
    for i, key in enumerate(keys):
        sub = gs[i].subgridspec(3, 2, wspace=0.05, hspace=0.25, height_ratios=[1, 1, 0.7]); axs = [[fig.add_subplot(sub[r, k]) for k in range(2)] for r in range(2)] + [fig.add_subplot(sub[2, :])]
        session_figure(axs, key, d1, d2)
    fig.savefig(f"results/tumor_track_view_4dlung/{name}.png", dpi=105, bbox_inches="tight"); print("wrote", f"results/tumor_track_view_4dlung/{name}.png")
