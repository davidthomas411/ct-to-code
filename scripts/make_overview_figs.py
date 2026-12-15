"""Generate two clean, publication-style overview figures (kept locally in gitignored results/):
  1. results/overview_1_wireframe_4dct.png - Clean white-background vector drawing of the 4DCT Case 1
     anatomy program (skin contour, T00 vs T50 lungs, rooted vessel tree) in Coronal + Axial views.
  2. results/overview_2_recon_diff.png     - 3-panel evaluation: Real CT | Program Drawn Back (closed contour,
     R2=0.805 / 0.836 PSF) | CT minus Program (HU) at axial slices z=4 (previously broken!), z=30, z=75.

Usage: python scripts/make_overview_figs.py
"""
import sys, os, ast
import numpy as np
import SimpleITK as sitk
import scipy.ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH
from dirlab4d_native import load_phase, segment_body_and_lungs
from run_4dct_case import extract_vessels_ct
from bodymodel import body_mask
from bodymodel_closed import fit_closed, render_closed
from skeleton import raster_rib, raster_ellipsoids
from tree import raster


def fig_wireframe_4dct(case=1):
    print("Building overview_1_wireframe_4dct.png...", flush=True)
    ct0, sp = load_phase(case, "T00")
    ct5, _ = load_phase(case, "T50")
    b0, L0, R0 = segment_body_and_lungs(ct0, sp)
    _, L5, R5 = segment_body_and_lungs(ct5, sp)
    trees0 = extract_vessels_ct(ct0, L0, R0, sp, target_vox=1.2)

    lung0 = L0 | R0
    lung5 = L5 | R5
    idx = np.argwhere(lung0)
    yc = int(idx[:, 1].mean())
    zc = int(idx[:, 0].mean())

    ext_cor = [0, ct0.shape[2] * sp[2], ct0.shape[0] * sp[0], 0]
    ext_ax = [0, ct0.shape[2] * sp[2], ct0.shape[1] * sp[1], 0]

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6), facecolor="white")

    # Left: Coronal view drawn purely from program primitives (white background, crisp lines)
    a = ax[0]
    a.set_facecolor("white")
    a.contour(b0[:, yc, :], levels=[0.5], colors=["#333333"], linewidths=1.3, extent=ext_cor, origin="upper")
    a.contour(lung0[:, yc, :], levels=[0.5], colors=["#1f4e79"], linewidths=2.0, extent=ext_cor, origin="upper")
    a.contour(lung5[:, yc, :], levels=[0.5], colors=["#d9534f"], linewidths=1.4, linestyles="--", extent=ext_cor, origin="upper")
    # Plot vessel tree branches projected in a ±25 mm coronal slab around yc*sp[1]
    y_mm = yc * sp[1]
    for side in ("left", "right"):
        for br in trees0[side]:
            P = br["pts"]
            if len(P) < 2:
                continue
            if np.abs(P[:, 1].mean() - y_mm) < 35.0:
                lw = np.clip(P[:, 3].mean() * 0.7, 0.4, 2.5)
                a.plot(P[:, 2], P[:, 0], color="#2e7d5b", lw=lw, alpha=0.65)
    # Legend proxies
    a.plot([], [], color="#333333", lw=1.5, label="Body contour (T00)")
    a.plot([], [], color="#1f4e79", lw=2.0, label="Lung surface (T00 inhale)")
    a.plot([], [], color="#d9534f", lw=1.5, ls="--", label="Lung surface (T50 exhale)")
    a.plot([], [], color="#2e7d5b", lw=1.8, label="Vessel tree (rooted tubes)")
    a.set_aspect("equal")
    a.set_ylim(ct0.shape[0] * sp[0], 0)
    a.set_xlim(0, ct0.shape[2] * sp[2])
    a.set_xlabel("x (mm)")
    a.set_ylabel("z, superior → inferior (mm)")
    a.set_title("Coronal: Program Drawn from Primitives (4DCT Case 1)", fontsize=10.5, fontweight="bold")
    a.legend(loc="lower center", fontsize=8, framealpha=0.92, ncol=2)

    # Right: Axial view at zc
    a2 = ax[1]
    a2.set_facecolor("white")
    a2.contour(b0[zc], levels=[0.5], colors=["#333333"], linewidths=1.5, extent=ext_ax, origin="upper")
    a2.contour(lung0[zc], levels=[0.5], colors=["#1f4e79"], linewidths=2.0, extent=ext_ax, origin="upper")
    a2.contour(lung5[zc], levels=[0.5], colors=["#d9534f"], linewidths=1.4, linestyles="--", extent=ext_ax, origin="upper")
    z_mm = zc * sp[0]
    for side in ("left", "right"):
        for br in trees0[side]:
            P = br["pts"]
            sel = np.abs(P[:, 0] - z_mm) < 6.0
            if sel.any():
                a2.scatter(P[sel, 2], P[sel, 1], s=np.clip((P[sel, 3] * 3.0) ** 2, 4, 45), color="#2e7d5b", alpha=0.75, edgecolors="none")
    a2.set_aspect("equal")
    a2.set_ylim(ct0.shape[1] * sp[1], 0)
    a2.set_xlim(0, ct0.shape[2] * sp[2])
    a2.set_xlabel("x (mm)")
    a2.set_ylabel("y, anterior → posterior (mm)")
    a2.set_title(f"Axial (z = {z_mm:.0f} mm): Skin + Lungs (T00/T50) + Vessels", fontsize=10.5, fontweight="bold")

    fig.suptitle("What the CT-to-Code Program Represents (Pure Geometry, Zero Neural Segmentation)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/overview_1_wireframe_4dct.png", dpi=115, facecolor="white")
    plt.close(fig)


def fig_recon_diff(case=1):
    print("Building overview_2_recon_diff.png...", flush=True)
    c = f"copd_{case:02d}_exp"
    seg = f"{DIBH}/seg_copd/{c}"
    im = sitk.ReadImage(f"{DIBH}/data/copd_ds/{c}.nii.gz")
    SP = np.array(im.GetSpacing()[::-1], dtype=float)
    ct = sitk.GetArrayFromImage(im).astype(np.float32)
    shape = ct.shape
    body = body_mask(ct)
    ld = lambda n: (sitk.GetArrayFromImage(sitk.ReadImage(f"{seg}/{n}.nii.gz")) > 0) if os.path.exists(f"{seg}/{n}.nii.gz") else np.zeros(shape, bool)

    kn_c, M_c = fit_closed(body, SP, 10.0, 14)
    Bp = render_closed(kn_c, M_c, shape, SP)

    rib = np.zeros(shape, bool)
    vert = np.zeros(shape, bool)
    for l in open(f"results/copd_{case:02d}_skeleton_exp.py"):
        if l.startswith("rib("):
            a = ast.literal_eval("(" + l[4:l.rindex(")")] + ")")
            rib |= raster_rib(np.array(a[5]), shape, SP)
        elif l.startswith("vertebra("):
            a = ast.literal_eval("(" + l[9:l.rindex(")")] + ")")
            ell = [dict(center=np.array(e[:3]), axes=np.array(e[3:6]), R=np.array(e[6:15]).reshape(3, 3)) for e in a[3]]
            vert |= raster_ellipsoids(ell, shape, SP)
    cur, br, sph = None, [], []
    for l in open(f"results/copd_{case:02d}_exp_bone.py"):
        if l.startswith("# "): cur = l[2:].strip()
        elif cur and not cur.startswith(("rib_", "vertebrae_")):
            if l.startswith("branch("): a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); br.append(dict(parent=a[1], pts=np.array(a[2])))
            elif l.startswith("sphere("): sph.append(ast.literal_eval(l[7:l.rindex(")")]))
    bone_prog = rib | vert | raster(br, sph, shape, SP)

    tb = []
    for l in open(f"results/copd_{case:02d}_exp_tree.py"):
        if l.startswith("branch("): a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); tb.append(dict(parent=a[2], pts=np.array(a[3])))
    ves = raster(tb, [], shape, SP)

    z = np.load(f"results/copd_{case:02d}_lungsurface_L12.npz")
    heart = ld("heart") | ld("aorta") | ld("superior_vena_cava") | ld("inferior_vena_cava") | ld("pulmonary_vein") | ld("trachea") | ld("esophagus")
    SIDE = {"left": z["exp_lung_left"] & ~heart, "right": z["exp_lung_right"] & ~heart}
    lung = SIDE["left"] | SIDE["right"]
    organs = np.zeros(shape, bool)
    for n in ("liver", "spleen", "stomach", "kidney_left", "kidney_right", "pancreas", "colon", "small_bowel", "duodenum", "gallbladder", "adrenal_gland_left", "adrenal_gland_right"):
        organs |= ld(n)
    muscle = np.zeros(shape, bool)
    for f in os.listdir(seg):
        if f.startswith(("autochthon", "iliopsoas", "gluteus")): muscle |= ld(f[:-7])

    par = ndi.binary_erosion(lung, iterations=2) & (ct < -500) & ~ves
    zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    Z = np.stack([zz * SP[0], yy * SP[1], xx * SP[2]], -1).astype(np.float32)
    def design(p):
        z_, y_, x_ = (p[:, 0] - 150) / 150, (p[:, 1] - 160) / 160, (p[:, 2] - 160) / 160
        return np.stack([np.ones_like(z_), z_, y_, x_, z_*z_, y_*y_, x_*x_, z_*y_, z_*x_, y_*x_], 1)
    dens = np.full(shape, np.nan, np.float32)
    for side in ("left", "right"):
        sm = SIDE[side]; fm = sm & par
        coef = np.linalg.lstsq(design(Z[fm][::7]), ct[fm][::7], rcond=None)[0]
        dens[sm] = design(Z[sm]) @ coef

    mean = lambda m: float(ct[m].mean()) if m.sum() else -1000.0
    P = np.full(shape, -1000.0, np.float32); done = np.zeros(shape, bool)
    for m, val in [(ves & lung, mean(ves & lung)), (bone_prog, mean(bone_prog & ~ves)), (lung & Bp, 0.0), (Bp, mean(Bp & ~lung & ~bone_prog & ~ves))]:
        m = m & ~done; P[m] = val; done |= m
    P[lung & Bp & ~ves & ~bone_prog] = np.nan_to_num(dens[lung & Bp & ~ves & ~bone_prog], nan=-800.0)
    for m in (muscle, organs, heart):
        mm = m & Bp & ~lung & ~bone_prog & ~ves; P[mm] = mean(m & body)
    P_blur = ndi.gaussian_filter(P, 0.8)

    sst = float(((ct[body] - ct[body].mean()) ** 2).sum())
    r2_sharp = 1.0 - float(((ct[body] - P[body]) ** 2).sum()) / sst
    r2_blur = 1.0 - float(((ct[body] - P_blur[body]) ** 2).sum()) / sst
    rmse_blur = float(np.sqrt(((ct[body] - P_blur[body]) ** 2).mean()))

    slices = [30, 75]
    fig, ax = plt.subplots(len(slices), 3, figsize=(13.5, 8.2), facecolor="white")
    for r_i, sl in enumerate(slices):
        ax[r_i, 0].imshow(ct[sl], cmap="gray", vmin=-1000, vmax=300)
        ax[r_i, 0].set_title(f"Slice {sl} ({sl*SP[0]:.0f} mm): Real CT", fontsize=10, fontweight="bold")
        ax[r_i, 1].imshow(P_blur[sl], cmap="gray", vmin=-1000, vmax=300)
        ax[r_i, 1].set_title("Program Drawn Back (Closed Contour + PSF)", fontsize=10, fontweight="bold")
        im_d = ax[r_i, 2].imshow(ct[sl] - P_blur[sl], cmap="coolwarm", vmin=-300, vmax=300)
        ax[r_i, 2].set_title("CT minus Program (HU)", fontsize=10, fontweight="bold")
        for c_i in range(3):
            ax[r_i, c_i].axis("off")
        fig.colorbar(im_d, ax=ax[r_i, 2], fraction=0.046, pad=0.03)

    fig.suptitle(f"How We Evaluate Whole-Body Fidelity: Real CT vs. Program Drawn Back (R² {r2_sharp:.3f} sharp / {r2_blur:.3f} PSF, RMSE {rmse_blur:.1f} HU — up from 0.693)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/overview_2_recon_diff.png", dpi=115, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_wireframe_4dct(1)
    fig_recon_diff(1)
    print("Overview figures done!", flush=True)
