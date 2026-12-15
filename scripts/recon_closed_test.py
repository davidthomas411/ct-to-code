"""Test closed parametric body contour + PSF blur in whole-body HU reconstruction, with region-stratified RMSE.

Compares directly against copd_01_exp_full_recon_lungsh_k10.json (radial contour: R2=0.693, RMSE=219.0 HU)
and copd_01_exp_full_recon_lungsh_truebody.json (true CT body mask: R2=0.827, RMSE=164.2 HU).

Usage: python scripts/recon_closed_test.py CASE [out.json]
"""
import sys, os, ast, json, time
import numpy as np
import SimpleITK as sitk
import scipy.ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH, LOBES
from bodymodel import body_mask, fit as fit_radial, render as render_radial
from bodymodel_closed import fit_closed, render_closed
from skeleton import raster_rib, raster_ellipsoids
from tree import raster


def read_nii(p):
    im = sitk.ReadImage(p)
    return sitk.GetArrayFromImage(im), np.array(im.GetSpacing()[::-1], dtype=float)


def run(case=1, out_json=None):
    t0 = time.time()
    c = f"copd_{case:02d}_exp"
    seg = f"{DIBH}/seg_copd/{c}"
    ct_raw, SP = read_nii(f"{DIBH}/data/copd_ds/{c}.nii.gz")
    ct = ct_raw.astype(np.float32)
    shape = ct.shape
    body = body_mask(ct)
    ld = lambda n: (read_nii(f"{seg}/{n}.nii.gz")[0] > 0) if os.path.exists(f"{seg}/{n}.nii.gz") else np.zeros(shape, bool)

    # Programs
    kn_r, M_r = fit_radial(body, 10.0, 16)
    B_rad = render_radial(kn_r, M_r, shape)
    kn_c, M_c = fit_closed(body, SP, 10.0, 14)
    B_cls = render_closed(kn_c, M_c, shape, SP)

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
        if l.startswith("# "):
            cur = l[2:].strip()
        elif cur and not cur.startswith(("rib_", "vertebrae_")):
            if l.startswith("branch("):
                a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")")
                br.append(dict(parent=a[1], pts=np.array(a[2])))
            elif l.startswith("sphere("):
                sph.append(ast.literal_eval(l[7:l.rindex(")")]))
    other_bone = raster(br, sph, shape, SP)
    bone_prog = rib | vert | other_bone

    tb = []
    for l in open(f"results/copd_{case:02d}_exp_tree.py"):
        if l.startswith("branch("):
            a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")")
            tb.append(dict(parent=a[2], pts=np.array(a[3])))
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
        if f.startswith(("autochthon", "iliopsoas", "gluteus")):
            muscle |= ld(f[:-7])

    # Lung density polynomial
    par = ndi.binary_erosion(lung, iterations=2) & (ct < -500) & ~ves
    zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    Z = np.stack([zz * SP[0], yy * SP[1], xx * SP[2]], -1).astype(np.float32)
    def design(p):
        z_, y_, x_ = (p[:, 0] - 150) / 150, (p[:, 1] - 160) / 160, (p[:, 2] - 160) / 160
        return np.stack([np.ones_like(z_), z_, y_, x_, z_*z_, y_*y_, x_*x_, z_*y_, z_*x_, y_*x_], 1)
    dens = np.full(shape, np.nan, np.float32)
    for side in ("left", "right"):
        sm = SIDE[side]
        fm = sm & par
        coef = np.linalg.lstsq(design(Z[fm][::7]), ct[fm][::7], rcond=None)[0]
        dens[sm] = design(Z[sm]) @ coef

    mean = lambda m: float(ct[m].mean()) if m.sum() else -1000.0
    sst = float(((ct[body] - ct[body].mean()) ** 2).sum())

    def render_body(Bp, blur_sigma=0.0):
        P = np.full(shape, -1000.0, np.float32)
        done = np.zeros(shape, bool)
        for m, val in [
            (ves & lung, mean(ves & lung)),
            (bone_prog, mean(bone_prog & ~ves)),
            (lung & Bp, 0.0),
            (Bp, mean(Bp & ~lung & ~bone_prog & ~ves)),
        ]:
            m = m & ~done
            P[m] = val
            done |= m
        P[lung & Bp & ~ves & ~bone_prog] = np.nan_to_num(dens[lung & Bp & ~ves & ~bone_prog], nan=-800.0)
        for m in (muscle, organs, heart):
            mm = m & Bp & ~lung & ~bone_prog & ~ves
            P[mm] = mean(m & body)
        if blur_sigma > 0:
            P = ndi.gaussian_filter(P, blur_sigma)
        sse = float(((ct[body] - P[body]) ** 2).sum())
        # Region-stratified RMSE
        regions = {
            "whole_body": body,
            "lung_parenchyma": par,
            "lung_all": lung & body,
            "bones": bone_prog & body,
            "organs_heart_muscle": (organs | heart | muscle) & body,
            "unsegmented_soft_tissue": body & ~lung & ~bone_prog & ~organs & ~heart & ~muscle,
            "skin_boundary_2vox": body & ~ndi.binary_erosion(body, iterations=2),
        }
        reg_rmse = {k: round(float(np.sqrt(((ct[m] - P[m]) ** 2).mean())), 1) for k, m in regions.items() if m.sum()}
        return dict(
            R2=round(1.0 - sse / sst, 3),
            RMSE_HU=round(float(np.sqrt(((ct[body] - P[body]) ** 2).mean())), 1),
            region_RMSE_HU=reg_rmse,
        )

    res = dict(
        case=case,
        radial_contour_sharp=render_body(B_rad, 0.0),
        closed_contour_sharp=render_body(B_cls, 0.0),
        closed_contour_psf_blur_0p8=render_body(B_cls, 0.8),
        true_body_sharp=render_body(body, 0.0),
        true_body_psf_blur_0p8=render_body(body, 0.8),
        seconds=round(time.time() - t0, 1),
    )
    if out_json:
        json.dump(res, open(out_json, "w"), indent=1)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    case = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    out = sys.argv[2] if len(sys.argv) > 2 else f"results/copd_{case:02d}_recon_closed.json"
    run(case, out)
