"""Posed SMPL-X fit to the CT skin of one case, compared with the per-slice contour program.

Usage: python scripts/smplx_fit2.py CASE PHASE MODEL_DIR out_prefix
Differences from smplx_fit.py: left-right and arm convention from the data (patient left is +x in the array; the humeral heads sit at the top of the field of view with the shafts
leaving it, so the arms are overhead); mesh surface samples instead of vertices; staged optimization; free parameters: scale (1), rotation (3), translation (3), shape (10),
pose of spine1-3, neck, both collars, shoulders and elbows (30): 47 numbers.
Loss: trimmed (85%) one-sided distances CT surface -> mesh samples, plus mesh samples inside the CT z range -> CT surface; light priors on shape and pose.
"""
import sys, os, json, time, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
import torch, smplx, trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
from skimage.draw import polygon as skpoly
from skimage.measure import marching_cubes
sys.path.insert(0, os.path.dirname(__file__)); from native import DIBH; from bodymodel import body_mask, fit as cfit, render as crender
case, phase, mdir, out = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]; SP = np.array([2.0, 1.5, 1.5]); t0 = time.time()
ct = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/copd_{case:02d}_{phase}.nii.gz")).astype(np.float32); body = body_mask(ct); shape = body.shape
verts, faces, _, _ = marching_cubes(body.astype(np.float32), 0.5, spacing=tuple(SP)); ctpts = verts.astype(np.float32); print("CT surface points", len(ctpts), flush=True)
model = smplx.create(mdir, model_type="smplx", gender="neutral", num_betas=10, use_pca=False, ext="npz", batch_size=1); F = model.faces
def smpl_verts(b, scale, tr, rot, flip):
    v = model(betas=b[None], return_verts=True).vertices[0] * scale * 1000.0                   # mm, SMPL-X axes: x left, y up, z front
    ct_zyx = torch.stack([v[:, 1], -v[:, 2], (-v[:, 0] if flip else v[:, 0])], 1)           # to (z up, y posterior, x)
    ang = rot; Rx = torch.tensor([[1, 0, 0], [0, torch.cos(ang[0]), -torch.sin(ang[0])], [0, torch.sin(ang[0]), torch.cos(ang[0])]]); Ry = torch.tensor([[torch.cos(ang[1]), 0, torch.sin(ang[1])], [0, 1, 0], [-torch.sin(ang[1]), 0, torch.cos(ang[1])]]); Rz = torch.tensor([[torch.cos(ang[2]), -torch.sin(ang[2]), 0], [torch.sin(ang[2]), torch.cos(ang[2]), 0], [0, 0, 1]])
    return ct_zyx @ (Rz @ Ry @ Rx).T + tr
zmax = shape[0] * SP[0]; C_ct = torch.tensor(ctpts); sub = torch.tensor(ctpts[::8])
def loss_fn(V):
    d1 = torch.cdist(sub, V).min(1).values; k = int(0.85 * len(d1)); l1 = torch.sort(d1).values[:k].mean()
    inz = V[(V[:, 0] > 0) & (V[:, 0] < zmax)]
    if len(inz) < 50: return l1 + 1000.0
    d2 = torch.cdist(inz[::4], C_ct[::8]).min(1).values; k2 = int(0.85 * len(d2)); return l1 + torch.sort(d2).values[:k2].mean()

import torch.nn.functional as Fn
rs = np.random.RandomState(0); fidx = rs.randint(0, len(F), 15000); bc = rs.dirichlet([1, 1, 1], 15000).astype(np.float32); Ft = torch.tensor(np.asarray(F, dtype=np.int64)); fi = Ft[torch.tensor(fidx)]; bct = torch.tensor(bc)
FREE = [2, 5, 8, 11, 12, 13, 15, 16, 17, 18]       # spine1, spine2, spine3, neck, collars, shoulders, elbows (body_pose joint index - 1)
def build_pose(p30, arms_up=True):
    bp = torch.zeros(63); idx = torch.tensor([3 * j + k for j in FREE for k in range(3)]); bp = bp.index_put((idx,), p30)
    return bp[None]
def verts(b, p30, scale, tr, rot):
    v = model(betas=b[None], body_pose=build_pose(p30), return_verts=True).vertices[0] * scale * 1000.0
    c = torch.stack([v[:, 1], -v[:, 2], v[:, 0]], 1)                                   # CT array axes (z up, y posterior, x patient left)
    Rx = torch.stack([torch.stack([torch.ones(()), torch.zeros(()), torch.zeros(())]), torch.stack([torch.zeros(()), torch.cos(rot[0]), -torch.sin(rot[0])]), torch.stack([torch.zeros(()), torch.sin(rot[0]), torch.cos(rot[0])])])
    Ry = torch.stack([torch.stack([torch.cos(rot[1]), torch.zeros(()), torch.sin(rot[1])]), torch.stack([torch.zeros(()), torch.ones(()), torch.zeros(())]), torch.stack([-torch.sin(rot[1]), torch.zeros(()), torch.cos(rot[1])])])
    Rz = torch.stack([torch.stack([torch.cos(rot[2]), -torch.sin(rot[2]), torch.zeros(())]), torch.stack([torch.sin(rot[2]), torch.cos(rot[2]), torch.zeros(())]), torch.stack([torch.zeros(()), torch.zeros(()), torch.ones(())])])
    return c @ (Rz @ Ry @ Rx).T + tr
def samples(V): return (V[fi] * bct[..., None]).sum(1)
zmax = shape[0] * SP[0]; sub = torch.tensor(ctpts[::25]); C_all = torch.tensor(ctpts[::12])
def loss_fn(V):
    Ms = samples(V); d1 = torch.cdist(sub, Ms).min(1).values; l1 = torch.sort(d1).values[: int(0.85 * len(d1))].mean()
    inz = Ms[(Ms[:, 0] > 0) & (Ms[:, 0] < zmax)]
    if len(inz) < 200: return l1 + 1000.0
    d2 = torch.cdist(inz[::2], C_all).min(1).values; return l1 + torch.sort(d2).values[: int(0.85 * len(d2))].mean()
arm = 1.4; p0 = torch.zeros(30); names = [(j, k) for j in FREE for k in range(3)]; p0[names.index((15, 2))] = arm; p0[names.index((16, 2))] = -arm
cen = torch.tensor(ctpts.mean(0)); b0 = torch.zeros(10); rot0 = torch.zeros(3)
with torch.no_grad():
    best = (1e9, None)
    for scl in (0.85, 0.95, 1.05):
        for dz in np.arange(-100, 900, 25.0):
            V0 = verts(b0, p0, scl, torch.zeros(3), rot0); sel = (V0[:, 0] + dz > 0) & (V0[:, 0] + dz < zmax)
            if sel.sum() < 100: continue
            off = torch.tensor([float(dz), float(cen[1] - V0[sel, 1].mean()), float(cen[2] - V0[sel, 2].mean())]); l = float(loss_fn(verts(b0, p0, scl, off, rot0)))
            if l < best[0]: best = (l, (scl, off))
    print("init search", best[0], best[1], flush=True); scl0, off0 = best[1]
b = torch.zeros(10, requires_grad=True); p = p0.clone().requires_grad_(True); sc = torch.tensor(float(scl0), requires_grad=True); tr = off0.clone().requires_grad_(True); rot = torch.zeros(3, requires_grad=True)
for stage, (params, iters) in enumerate((([sc, tr, rot], 120), ([sc, tr, rot, b, p], 250))):
    opt = torch.optim.Adam([{"params": [x for x in params if x is sc], "lr": 0.003}, {"params": [x for x in params if x is tr], "lr": 1.0}, {"params": [x for x in params if x is rot], "lr": 0.004}] + ([{"params": [b], "lr": 0.04}, {"params": [p], "lr": 0.01}] if stage else []))
    for it in range(iters):
        opt.zero_grad(); V = verts(b, p, sc, tr, rot); L = loss_fn(V) + (0.02 * (b ** 2).sum() + 0.5 * ((p - p0) ** 2).sum() if stage else 0); L.backward(); opt.step()
        if it % 50 == 0: print(f"stage {stage} it {it}: loss {float(L):.2f}, {time.time() - t0:.0f}s", flush=True)
V = verts(b, p, sc, tr, rot).detach().numpy(); Lb = float(loss_fn(torch.tensor(V))); sc_ = float(sc); mesh = trimesh.Trimesh(V, F, process=False)
flip = False; bvals = b.detach(); pose_final = p.detach().clone()
# --- voxelize slice by slice
S = np.zeros(shape, bool)
for z in range(shape[0]):
    pl = trimesh.intersections.slice_mesh_plane if False else None
    sec = mesh.section(plane_origin=[z * SP[0], 0, 0], plane_normal=[1, 0, 0])
    if sec is None: continue
    polys = [Polygon(p) for p in sec.discrete if len(p) > 3]
    if not polys: continue
    img = np.zeros(shape[1:], bool)
    for pg in sorted(polys, key=lambda q: -q.area):
        xy = np.array(pg.exterior.coords); rr, cc = skpoly(xy[:, 1] / SP[1], xy[:, 2] / SP[2], shape[1:]); img[rr, cc] = ~img[rr, cc]   # even-odd fill
    S[z] = img
dice = lambda a, b_: float(2 * (a & b_).sum() / max(a.sum() + b_.sum(), 1))
res = dict(case=case, phase=phase, parameters=47, scale=round(sc_, 3), betas=[round(float(x), 2) for x in bvals], pose_free=[round(float(x), 2) for x in pose_final], loss_mm=round(Lb, 2), dice_vs_ct_body_mask=round(dice(S, body), 4),
           smplx_voxels=int(S.sum()), ct_body_voxels=int(body.sum()))
d_s = cKDTree(V).query(ctpts)[0]; res["ct_surface_to_smplx_mm"] = dict(median=round(float(np.median(d_s)), 1), p90=round(float(np.percentile(d_s, 90)), 1))
# --- hybrid: SMPL-X contour (zero numbers stored beyond the 17) + per-knot Fourier residual
kn_ref, _ = cfit(body, 20.0, 10); knz = [k["z"] for k in kn_ref]; th = np.linspace(0, 2 * np.pi, 180, endpoint=False); rr_ = np.arange(0, 400 / 1.5, 0.5)
def rcast(m, c):
    r = np.zeros(len(th))
    for i, t in enumerate(th):
        ok = ndi.map_coordinates(m.astype(np.float32), [c[0] + rr_ * np.sin(t), c[1] + rr_ * np.cos(t)], order=0, mode="constant") > 0.5; f = np.argmax(~ok) if (~ok).any() else len(rr_); r[i] = rr_[max(f - 1, 0)] * 1.5
    return r
hyb = {}
for M in (0, 2, 4, 6):
    B = np.stack([np.ones(len(th))] + [f(m_ * th) for m_ in range(1, M + 1) for f in (np.cos, np.sin)], 1); Hm = np.zeros(shape, bool); data = []
    for z in knz:
        if body[z].sum() < 50 or S[z].sum() < 50: data.append(None); continue
        c = np.array(ndi.center_of_mass(body[z])); rc = rcast(body[z], c); rs = rcast(S[z], c); co = np.linalg.lstsq(B, rc - rs, rcond=None)[0]; data.append((z, c, rs, co))
    ok = [d for d in data if d is not None]; zz = np.array([d[0] for d in ok])
    yy, xx = np.mgrid[0:shape[1], 0:shape[2]]
    for z in range(shape[0]):
        if z < zz[0] or z > zz[-1]: continue
        j = np.searchsorted(zz, z); j0 = max(j - 1, 0); j1 = min(j, len(zz) - 1); w = 0 if j1 == j0 else (z - zz[j0]) / (zz[j1] - zz[j0])
        c = (1 - w) * ok[j0][1] + w * ok[j1][1]; rs = (1 - w) * ok[j0][2] + w * ok[j1][2]; co = (1 - w) * ok[j0][3] + w * ok[j1][3]; rt = rs + B @ co
        dy, dx = (yy - c[0]) * 1.5, (xx - c[1]) * 1.5; rho = np.hypot(dy, dx); a = np.mod(np.arctan2(dy, dx), 2 * np.pi); idx = np.minimum((a / (2 * np.pi) * len(th)).astype(int), len(th) - 1)
        Hm[z] = rho <= rt[idx]
    hyb[M] = dict(numbers_per_knot=3 + 2 * M if M else 3, knots=len(ok), numbers=len(ok) * (3 + 2 * M if M else 3), dice=round(dice(Hm, body), 4))
res["hybrid_smplx_plus_fourier_residual"] = {str(k): v for k, v in hyb.items()}
pure = {}
for M in (2, 4, 6, 10):
    kn, M_ = cfit(body, 20.0, M); pure[str(M)] = dict(numbers=len(kn) * (3 + 2 * M), dice=round(dice(crender(kn, M_, shape), body), 4))
res["pure_fourier_contour_20mm_knots"] = pure; print(json.dumps(res, indent=1)); json.dump(res, open(out + ".json", "w"), indent=1); np.savez_compressed(out + "_mask.npz", smplx=S)
