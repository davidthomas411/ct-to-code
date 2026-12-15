"""Lung motion model with a sliding boundary: the surface moves as the two lung surface programs say, the interior is the harmonic (smoothest) displacement.

Usage: python scripts/motion_model2.py CASE out_prefix
Solved on a grid 3x coarser than the working grid (4.5 x 4.5 x 6 mm) inside the exhale lung mask by Jacobi sweeps (each interior value = mean of its in-mask neighbors).
Boundary conditions (u on the lung boundary):
  A  no slip     full displacement of the surface point given by the radial surface mapping (same direction, same relative radius)
  B  slip        only the component along the surface normal is imposed; the tangential component is free (set by the interior each sweep)
  C  field       boundary taken from the GPU registration field (full displacement), to separate the interior model from the boundary model
Scores: TARGET registration error on the 300 landmarks; RMS difference to the registration field over the lung.
"""
import sys, os, json, numpy as np, scipy.ndimage as ndi, SimpleITK as sitk
sys.path.insert(0, os.path.dirname(__file__))
from motion_model import lung_map, landmarks, read_surfaces, DIBH, case, out, R, c_
from native import LOBES
SP = np.array([2.0, 1.5, 1.5]); f = 3; spc = SP * f
E, I = read_surfaces(f"{R}/{c_}_lungsurface_exp.py"), read_surfaces(f"{R}/{c_}_lungsurface_insp.py"); pe, pi = landmarks()
M = np.zeros(sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/seg_copd/{c_}_exp/{LOBES[0]}.nii.gz")).shape, bool)
for l in LOBES: M |= sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/seg_copd/{c_}_exp/{l}.nii.gz")) > 0
Mc = M[::f, ::f, ::f]; Mc = ndi.binary_closing(Mc, iterations=1) | Mc; bd = Mc & ~ndi.binary_erosion(Mc)
dvf = np.load(f"{DIBH}/surface-internal-motion/results/dirlab_copd/points/{c_}_dvf_ca3.npy").astype(np.float32)[::f, ::f, ::f]; ugpu = np.stack([dvf[..., 2], dvf[..., 1], dvf[..., 0]], -1)
Bi = np.argwhere(bd); xb = Bi * spc; g = np.stack(np.gradient(ndi.gaussian_filter(Mc.astype(np.float32), 1.0), *spc), -1); nb = -g[tuple(Bi.T)]; nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-9)
xn, _ = lung_map(xb, E, I, 12); ut = xn - xb
K = np.zeros((3, 3, 3)); K[1, 1, 0] = K[1, 1, 2] = K[1, 0, 1] = K[1, 2, 1] = K[0, 1, 1] = K[2, 1, 1] = 1.0; cnt = ndi.convolve(Mc.astype(np.float32), K, mode="constant"); inside = Mc & (cnt > 0)


def solve(mode, target, iters=3000):
    u = np.zeros(Mc.shape + (3,), np.float32)
    if mode == "A" or mode == "C": u[tuple(Bi.T)] = target
    else: u[tuple(Bi.T)] = nb * (nb * target).sum(1, keepdims=True)
    for it in range(iters):
        s = np.stack([ndi.convolve(u[..., k] * Mc, K, mode="constant") for k in range(3)], -1); un = np.where(inside[..., None], s / np.maximum(cnt, 1)[..., None], 0)
        if mode in ("A", "C"): un[tuple(Bi.T)] = target
        else: ub = un[tuple(Bi.T)]; un[tuple(Bi.T)] = ub - nb * (nb * ub).sum(1, keepdims=True) + nb * (nb * target).sum(1, keepdims=True)
        u = un.astype(np.float32)
    return u


def at_landmarks(u):
    idx = ndi.distance_transform_edt(~Mc, return_indices=True, return_distances=False); uf = u[tuple(idx)]                       # extend into the neighborhood by nearest interior value
    return np.stack([ndi.map_coordinates(uf[..., k], (pe / spc).T, order=1, mode="nearest") for k in range(3)], 1)


st = lambda e: dict(mean=round(float(e.mean()), 2), median=round(float(np.median(e)), 2), p95=round(float(np.percentile(e, 95)), 2), max=round(float(e.max()), 2))
res = dict(case=case, grid_mm=[float(x) for x in spc], lung_voxels_coarse=int(Mc.sum()), boundary_voxels=int(bd.sum()), no_registration=st(np.linalg.norm(pe - pi, axis=1)))
for mode, target, name in (("A", ut, "no_slip_boundary_from_surface_programs"), ("B", ut, "sliding_boundary_normal_only"), ("C", ugpu[tuple(Bi.T)], "boundary_from_registration_field")):
    u = solve(mode, target); lm = at_landmarks(u); e = np.linalg.norm(pe + lm - pi, axis=1); d = np.linalg.norm(u - ugpu, axis=-1)[Mc]
    res[name] = dict(tre=st(e), rms_difference_to_field_mm=round(float(np.sqrt((d ** 2).mean())), 2)); print(name, res[name], flush=True); np.savez_compressed(f"{out}_{mode}.npz", u=u.astype(np.float16), mask=Mc)
json.dump(res, open(out + ".json", "w"), indent=1)

# ---- D, E: boundary condition = the exhale surface point has to end up on the inhale surface (closest point), from the surface program and from the inhale mask
zmask = np.load(f"{R}/{c_}_lungsurface_L12.npz"); prog_i = zmask["insp_lung_left"] | zmask["insp_lung_right"]
mi = np.zeros(M.shape, bool)
for l in LOBES: mi |= sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/seg_copd/{c_}_insp/{l}.nii.gz")) > 0
def sdf(m): return ndi.distance_transform_edt(~m, sampling=SP) - ndi.distance_transform_edt(m, sampling=SP)     # positive outside
for tag, mask_i in (("D_surface_program", prog_i), ("E_actual_inhale_mask", mi)):
    sd = ndi.gaussian_filter(sdf(mask_i).astype(np.float32), 1.0); gr = np.stack(np.gradient(sd, *SP), -1); gr /= np.maximum(np.linalg.norm(gr, axis=-1, keepdims=True), 1e-6)
    sdc, grc = sd[::f, ::f, ::f], gr[::f, ::f, ::f]; sb = sdc[tuple(Bi.T)]; ni = grc[tuple(Bi.T)]
    for slip in (False, True):
        target = -sb[:, None] * ni                                                                                   # closest-point displacement
        u = np.zeros(Mc.shape + (3,), np.float32)
        for it in range(3000):
            s = np.stack([ndi.convolve(u[..., k] * Mc, K, mode="constant") for k in range(3)], -1); un = np.where(inside[..., None], s / np.maximum(cnt, 1)[..., None], 0)
            if slip: ub = un[tuple(Bi.T)]; un[tuple(Bi.T)] = ub - ni * (ni * ub).sum(1, keepdims=True) + ni * (ni * target).sum(1, keepdims=True)
            else: un[tuple(Bi.T)] = target
            u = un.astype(np.float32)
        lm = at_landmarks(u); e = np.linalg.norm(pe + lm - pi, axis=1); d = np.linalg.norm(u - ugpu, axis=-1)[Mc]; name = f"{tag}_{'sliding' if slip else 'no_slip'}"
        res[name] = dict(tre=st(e), rms_difference_to_field_mm=round(float(np.sqrt((d ** 2).mean())), 2)); print(name, res[name], flush=True); np.savez_compressed(f"{out}_{name}.npz", u=u.astype(np.float16), mask=Mc)
json.dump(res, open(out + ".json", "w"), indent=1)

# ---- F: boundary from the kinematic parameters: ribs (one hinge angle each) for the chest wall, one displacement per diaphragm side, one for the mediastinum
import ast
from skeleton import rot_axis, kabsch
seg_e = f"{DIBH}/seg_copd/{c_}_exp"; rdm = lambda n, ph="exp": (sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/seg_copd/{c_}_{ph}/{n}.nii.gz")) > 0) if os.path.exists(f"{DIBH}/seg_copd/{c_}_{ph}/{n}.nii.gz") else np.zeros(M.shape, bool)
vn = ["C7"] + [f"T{i}" for i in range(1, 13)] + ["L1"]; ce, ci = [], []
for n_ in vn:
    me_, mi_ = rdm(f"vertebrae_{n_}"), rdm(f"vertebrae_{n_}", "insp")
    if me_.sum() > 100 and mi_.sum() > 100: ce.append(np.argwhere(me_).mean(0) * SP); ci.append(np.argwhere(mi_).mean(0) * SP)
Rs, ts = kabsch(np.array(ce), np.array(ci)); hinge = {x["name"]: x["hinge_angle_deg"] for x in json.load(open(f"{R}/{c_}_skeleton_hinge.json"))["per_rib"]}
Epts, Edisp = [], []
for l in open(f"{R}/{c_}_skeleton_exp.py"):
    if l.startswith("rib("):
        a = ast.literal_eval("(" + l[4:l.rindex(")")] + ")"); nm = f"rib_{a[0]}_{a[1]}"
        if nm not in hinge: continue
        sec = np.array(a[5])[:, :3]; j1 = np.array(a[3]) @ Rs.T + ts; ax = Rs @ np.array(a[4]); E1 = sec @ Rs.T + ts; Eh = j1 + (E1 - j1) @ rot_axis(ax, np.radians(hinge[nm])).T; Epts.append(sec); Edisp.append(Eh - sec)
Epts, Edisp = np.concatenate(Epts), np.concatenate(Edisp); from scipy.spatial import cKDTree
heart = np.zeros(M.shape, bool)
for n_ in ("heart", "aorta", "superior_vena_cava", "inferior_vena_cava", "pulmonary_vein", "trachea", "esophagus", "brachiocephalic_trunk", "subclavian_artery_left", "subclavian_artery_right"): heart |= rdm(n_)
organ = np.zeros(M.shape, bool)
for n_ in ("liver", "spleen", "stomach", "kidney_left", "kidney_right", "adrenal_gland_left", "adrenal_gland_right", "colon", "pancreas"): organ |= rdm(n_)
left = np.zeros(M.shape, bool)
for l in LOBES:
    if l.endswith("left"): left |= rdm(l)
qi = np.round((xb + 4.0 * nb) / SP).astype(int).clip(0, np.array(M.shape) - 1); cls = np.where(heart[tuple(qi.T)], 1, np.where(organ[tuple(qi.T)], 2, 0)); isleft = left[tuple(np.round(xb / SP).astype(int).clip(0, np.array(M.shape) - 1).T)]
tgt = np.zeros_like(xb); dist, k = cKDTree(Epts).query(xb); wall = cls == 0
tgt[wall] = np.where((dist[wall] <= 30)[:, None], Edisp[k[wall]], (xb[wall] @ Rs.T + ts) - xb[wall])
params = dict(hinge_angles=len(hinge), spine_rigid=6)
for c_id, nm in ((1, "mediastinal"),):
    m_ = cls == c_id; tgt[m_] = ugpu[tuple(Bi[m_].T)].mean(0); params[nm] = 3
for side, sd_ in ((True, "left"), (False, "right")):
    m_ = (cls == 2) & (isleft == side)
    if m_.sum(): tgt[m_] = ugpu[tuple(Bi[m_].T)].mean(0); params[f"diaphragm_{sd_}"] = 3
res["parameters_in_kinematic_boundary_model"] = dict(params, total=int(sum(params.values()))); res["boundary_points_by_class"] = dict(chest_wall=int(wall.sum()), mediastinal=int((cls == 1).sum()), diaphragm=int((cls == 2).sum()))
for slip in (False, True):
    u = np.zeros(Mc.shape + (3,), np.float32)
    for it in range(3000):
        s = np.stack([ndi.convolve(u[..., k_] * Mc, K, mode="constant") for k_ in range(3)], -1); un = np.where(inside[..., None], s / np.maximum(cnt, 1)[..., None], 0)
        if slip: ub = un[tuple(Bi.T)]; un[tuple(Bi.T)] = ub - nb * (nb * ub).sum(1, keepdims=True) + nb * (nb * tgt).sum(1, keepdims=True)
        else: un[tuple(Bi.T)] = tgt
        u = un.astype(np.float32)
    lm = at_landmarks(u); e = np.linalg.norm(pe + lm - pi, axis=1); d = np.linalg.norm(u - ugpu, axis=-1)[Mc]; name = f"F_kinematic_boundary_{'sliding' if slip else 'no_slip'}"
    res[name] = dict(tre=st(e), rms_difference_to_field_mm=round(float(np.sqrt((d ** 2).mean())), 2)); print(name, res[name], flush=True); np.savez_compressed(f"{out}_{name}.npz", u=u.astype(np.float16), mask=Mc)
json.dump(res, open(out + ".json", "w"), indent=1)
