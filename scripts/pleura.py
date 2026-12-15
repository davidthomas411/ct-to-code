"""Pleural interface of case 1: where the lung surface program meets the chest wall, and how far the lung slides against it.

Usage: python scripts/pleura.py CASE out_prefix
1. Overlap of the lung surface program (lungsurface.py, degree 12) with the rib and vertebra programs and with TotalSegmentator bone masks; the surface is then clipped by the bones.
2. The boundary of the lung mask is partitioned by what lies 4 mm outside it: heart, great vessels and airway (mediastinal), abdominal organs (diaphragmatic), anything else (chest wall).
3. Slip on the chest-wall part: displacement of the lung just inside the boundary (registration field, exhale -> inhale) minus displacement of the nearest rib
   (exhale rib centerline to inhale rib centerline, same label, matched by relative arc length), split into components along and perpendicular to the pleural normal.
   The same is computed with the registration field sampled just outside the boundary instead of the rib, to see whether the field itself allows sliding.
Reference masks are TotalSegmentator segmentations. Writes <out>.json.
"""
import sys, os, ast, json, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH, LOBES
from skeleton import raster_rib, raster_ellipsoids
case, out = int(sys.argv[1]), sys.argv[2]; SP = np.array([2.0, 1.5, 1.5]); R = "results"; c = f"copd_{case:02d}"
rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(p))
seg = f"{DIBH}/seg_copd/{c}_exp"; ld = lambda n: (rd(f"{seg}/{n}.nii.gz") > 0) if os.path.exists(f"{seg}/{n}.nii.gz") else None
L = np.zeros(rd(f"{seg}/{LOBES[0]}.nii.gz").shape, bool)
for l in LOBES: L |= ld(l)
shape = L.shape; dice = lambda a, b: float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
LS = np.load(f"{R}/{c}_lungsurface_L12.npz"); LSm = LS["exp_lung_left"] | LS["exp_lung_right"]
# --- 1. bones from the program and from the masks
ribp = np.zeros(shape, bool); vertp = np.zeros(shape, bool); ribs = {}
for l in open(f"{R}/{c}_skeleton_exp.py"):
    if l.startswith("rib("):
        a = ast.literal_eval("(" + l[4:l.rindex(")")] + ")"); sec = np.array(a[5]); ribp |= raster_rib(sec, shape, SP); ribs[(a[0], a[1])] = sec
    elif l.startswith("vertebra("):
        a = ast.literal_eval("(" + l[9:l.rindex(")")] + ")"); ell = [dict(center=np.array(e[:3]), axes=np.array(e[3:6]), R=np.array(e[6:15]).reshape(3, 3)) for e in a[3]]; vertp |= raster_ellipsoids(ell, shape, SP)
bonem = np.zeros(shape, bool)
for f in os.listdir(seg):
    n = f[:-7]
    if n.startswith(("rib_", "vertebrae_", "sternum", "costal", "clavicula", "scapula")): bonem |= ld(n)
bdry = lambda m: m & ~ndi.binary_erosion(m)
res = dict(case=case, lung_surface_program=dict(voxels=int(LSm.sum()), inside_rib_program=int((LSm & ribp).sum()), inside_bone_program=int((LSm & (ribp | vertp)).sum()), inside_bone_masks=int((LSm & bonem).sum()),
           boundary_voxels=int(bdry(LSm).sum()), boundary_voxels_inside_bone_masks=int((bdry(LSm) & bonem).sum()), boundary_voxels_within_1_voxel_of_bone_masks=int((bdry(LSm) & ndi.binary_dilation(bonem)).sum())), dice_vs_lung_mask=round(dice(LSm, L), 4))
LSc = LSm & ~(bonem | ribp | vertp); res["lung_surface_clipped_by_bones"] = dict(dice_vs_lung_mask=round(dice(LSc, L), 4), voxels_removed=int(LSm.sum() - LSc.sum()))
res["lung_mask_itself"] = dict(boundary_voxels_within_1_voxel_of_bone_masks=int((bdry(L) & ndi.binary_dilation(bonem)).sum()), boundary_voxels=int(bdry(L).sum()))
# --- 2. partition of the pleural boundary
heart = np.zeros(shape, bool)
for n in ("heart", "aorta", "superior_vena_cava", "inferior_vena_cava", "pulmonary_vein", "trachea", "esophagus", "brachiocephalic_trunk", "brachiocephalic_vein_left", "brachiocephalic_vein_right", "subclavian_artery_left", "subclavian_artery_right", "atrial_appendage_left"):
    m = ld(n); heart |= m if m is not None else False
organ = np.zeros(shape, bool)
for n in ("liver", "spleen", "stomach", "kidney_left", "kidney_right", "adrenal_gland_left", "adrenal_gland_right", "colon", "pancreas"):
    m = ld(n); organ |= m if m is not None else False
Gm = ndi.gaussian_filter(L.astype(np.float32), 1.5); g = np.stack(np.gradient(Gm, SP[0], SP[1], SP[2]), -1); nrm = -g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)
B = np.argwhere(bdry(L)); n = nrm[tuple(B.T)]; P = B * SP
probe = lambda d: np.round((P + d * n) / SP).astype(int).clip(0, np.array(shape) - 1)
q = probe(4.0); cls = np.where(heart[tuple(q.T)], 1, np.where(organ[tuple(q.T)], 2, 0))   # 0 chest wall, 1 mediastinal, 2 diaphragmatic
res["pleural_boundary_voxels"] = dict(total=int(len(B)), chest_wall=int((cls == 0).sum()), mediastinal=int((cls == 1).sum()), diaphragmatic=int((cls == 2).sum()))
# --- 3. slip on the chest-wall part
u = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/{c}_dvf_ca3.npy").astype(np.float32); uz = np.stack([u[..., 2], u[..., 1], u[..., 0]], -1)       # (dz, dy, dx) mm
samp = lambda pts: np.stack([ndi.map_coordinates(uz[..., k], (pts / SP).T, order=1, mode="nearest") for k in range(3)], 1)
sel = np.nonzero(cls == 0)[0]; rs = np.random.RandomState(0); sel = rs.choice(sel, min(30000, len(sel)), replace=False); Pw, nw = P[sel], n[sel]
u_in = samp(Pw - 3.0 * nw); u_out = samp(Pw + 6.0 * nw)
exec(open(os.path.join(os.path.dirname(__file__), "skeleton_program.py")).read().split("# ---- hinge fit")[0].split("V, ribs, shape, front = build(\"exp\")")[0].replace("case, out = int(sys.argv[1]), sys.argv[2];", "case = int(sys.argv[1]);"))
_, ribs_i, _, _ = build("insp"); Ec, Ed = [], []
for key, sec in ribs.items():
    if key not in ribs_i: continue
    I = ribs_i[key]["sec"][:, :3]; E = sec[:, :3]; j = np.round(np.arange(len(E)) * (len(I) - 1) / max(len(E) - 1, 1)).astype(int); Ec.append(E); Ed.append(I[j] - E)
Ec, Ed = np.concatenate(Ec), np.concatenate(Ed); d_r, k_r = cKDTree(Ec).query(Pw); ok = d_r <= 25.0; u_rib = Ed[k_r]
tang = lambda v, nn: v - (v * nn).sum(1, keepdims=True) * nn; nrmc = lambda v, nn: (v * nn).sum(1)
def stats(a): return dict(median=round(float(np.median(a)), 2), p90=round(float(np.percentile(a, 90)), 2), mean=round(float(np.mean(a)), 2))
slip = np.linalg.norm(tang(u_in - u_rib, nw), axis=1)[ok]; slip_dvf = np.linalg.norm(tang(u_in - u_out, nw), axis=1)
res["slip"] = dict(points=int(ok.sum()), rib_within_mm=25.0, lung_displacement_mm=stats(np.linalg.norm(u_in, axis=1)[ok]), rib_displacement_mm=stats(np.linalg.norm(u_rib, axis=1)[ok]),
                   tangential_slip_vs_rib_mm=stats(slip), normal_mismatch_vs_rib_mm=stats(np.abs(nrmc(u_in - u_rib, nw))[ok]), tangential_slip_field_inside_vs_outside_mm=stats(slip_dvf),
                   normal_mismatch_field_inside_vs_outside_mm=stats(np.abs(nrmc(u_in - u_out, nw))))
zr = (Pw[:, 0] - Pw[:, 0].min()) / np.ptp(Pw[:, 0]); thirds = {}
for name, lo_, hi_ in (("inferior", 0, 1 / 3), ("middle", 1 / 3, 2 / 3), ("superior", 2 / 3, 1.01)):
    m = ok & (zr >= lo_) & (zr < hi_); thirds[name] = dict(points=int(m.sum()), slip_vs_rib_median_mm=round(float(np.median(np.linalg.norm(tang(u_in - u_rib, nw), axis=1)[m])), 2), lung_displacement_median_mm=round(float(np.median(np.linalg.norm(u_in, axis=1)[m])), 2),
                                                                        slip_field_median_mm=round(float(np.median(slip_dvf[m])), 2))
res["slip_by_height"] = thirds
ap = Pw[:, 1] < np.median(Pw[:, 1]); res["slip_by_ap"] = {k: dict(points=int((ok & m).sum()), slip_vs_rib_median_mm=round(float(np.median(np.linalg.norm(tang(u_in - u_rib, nw), axis=1)[ok & m])), 2)) for k, m in (("anterior_half", ap), ("posterior_half", ~ap))}
np.savez_compressed(out + "_points.npz", B=B, cls=cls, n=n, Pw=Pw, nw=nw, u_in=u_in, u_out=u_out, u_rib=u_rib, ok=ok, d_rib=d_r)
print(json.dumps(res, indent=1)); json.dump(res, open(out + ".json", "w"), indent=1)
