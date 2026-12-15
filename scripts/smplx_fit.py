"""Fit SMPL-X to the CT skin of one case and compare with the per-slice contour program.

Usage: python scripts/smplx_fit.py CASE PHASE MODEL_DIR out_prefix
MODEL_DIR holds SMPLX_NEUTRAL.npz (downloaded by the user from the SMPL-X project site; not distributed here).
Fitted parameters: 10 shape coefficients, one global scale, 3 translations, 3 rotation angles (pose fixed at the model's zero pose). Total 17 numbers.
Loss: trimmed one-sided distances from CT body-surface points to the SMPL-X mesh vertices, plus SMPL-X vertices inside the CT z-range to the CT surface.
The axis map from SMPL-X (x, y up, z front) to the CT array (z, y, x) is tried with both left-right orientations; the better fit is kept.
Scores: Dice of the SMPL-X body (cut by the CT z range) against the CT body mask; chamfer distance; then a hybrid: SMPL-X contour plus a Fourier residual per knot slice.
Writes <out>.json.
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
best = None
for flip in (False, True):
    b = torch.zeros(10, requires_grad=True); sc = torch.tensor(1.0, requires_grad=True); rot = torch.zeros(3, requires_grad=True)
    cen = torch.tensor(ctpts.mean(0))
    with torch.no_grad():
        v0 = smpl_verts(b, sc, torch.zeros(3), rot, flip); zs = np.arange(-300, 700, 25.0); ls = []
        for dz in zs:
            tr = torch.tensor([float(dz), 0.0, 0.0], dtype=torch.float32); ls.append(float(loss_fn(smpl_verts(b, sc, tr + torch.tensor([0, float(cen[1] - v0[:, 1].mean()), float(cen[2] - v0[:, 2].mean())], dtype=torch.float32), rot, flip))))
        dz0 = zs[int(np.argmin(ls))]
    tr = torch.tensor([float(dz0), float(cen[1] - v0[:, 1].mean()), float(cen[2] - v0[:, 2].mean())], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([{"params": [b], "lr": 0.05}, {"params": [sc], "lr": 0.005}, {"params": [tr], "lr": 1.0}, {"params": [rot], "lr": 0.005}])
    for it in range(250):
        opt.zero_grad(); V = smpl_verts(b, sc, tr, rot, flip); L = loss_fn(V) + 0.01 * (b ** 2).sum(); L.backward(); opt.step()
    print(f"flip {flip}: loss {float(L):.2f} mm, {time.time() - t0:.0f}s", flush=True)
    if best is None or float(L) < best[0]: best = (float(L), flip, b.detach().clone(), float(sc), tr.detach().clone(), rot.detach().clone())
Lb, flip, b, sc, tr, rot = best; V = smpl_verts(b, torch.tensor(sc), tr, rot, flip).detach().numpy(); mesh = trimesh.Trimesh(V, F, process=False)
# --- voxelize slice by slice
S = np.zeros(shape, bool)
for z in range(shape[0]):
    pl = trimesh.intersections.slice_mesh_plane if False else None
    sec = mesh.section(plane_origin=[z * SP[0], 0, 0], plane_normal=[1, 0, 0])
    if sec is None: continue
    polys = [Polygon(p) for p in sec.discrete if len(p) > 3]
    if not polys: continue
    img = np.zeros(shape[1:], bool)
    for p in sorted(polys, key=lambda q: -q.area):
        xy = np.array(p.exterior.coords); rr, cc = skpoly(xy[:, 1] / SP[1], xy[:, 2] / SP[2], shape[1:]); img[rr, cc] = ~img[rr, cc]   # even-odd fill
    S[z] = img
dice = lambda a, b_: float(2 * (a & b_).sum() / max(a.sum() + b_.sum(), 1))
res = dict(case=case, phase=phase, flip_left_right=bool(flip), parameters=17, scale=round(sc, 3), betas=[round(float(x), 2) for x in b], loss_mm=round(Lb, 2), dice_vs_ct_body_mask=round(dice(S, body), 4),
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
