"""Fixed-length description of each case's program and a PCA over cases (a first SMPL-style shape space).

Usage: python scripts/population_pca.py          reads results/copd_NN_* program files, writes results/population_pca.json
Blocks (every case gets the same numbers in the same order):
  spine   joint of T1 to T10 vertebrae, mm
  ribs    the ribs present in every case, centerlines, 8 points each, mm
  lungs   whole left and right lung surface: degree 12 real spherical-harmonic coefficients (169 each) and center, mm
  body    skin contour sampled at 6 levels between the T10 and T1 vertebrae, 24 angles each (distance from that level's centroid), mm
  mat     mean HU of the 10 TotalSegmentator groups
Position: every point is expressed relative to the mean of the spine joints (translation only; all scans are supine). Rotation and scale are not removed.
Each block is divided by the square root of its total variance so every block counts equally in the joint PCA.
"""
import sys, os, ast, json, numpy as np, SimpleITK as sitk
sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH
from bodymodel import body_mask
R = "results"; cases = [c for c in range(1, 11) if os.path.exists(f"{R}/copd_{c:02d}_skeleton_exp.py")]


def parse(path, key):
    out = []
    for l in open(path):
        if l.startswith(key + "("): out.append(ast.literal_eval("(" + l[len(key) + 1:l.rindex(")")] + ")"))
    return out


def resample(P, n):
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; g = np.linspace(0, s[-1], n)
    return np.stack([np.interp(g, s, P[:, k]) for k in range(P.shape[1])], 1)


RIBS = None


def features(c):
    sk = f"{R}/copd_{c:02d}_skeleton_exp.py"; V = {a[0]: np.array(a[2]) for a in parse(sk, "vertebra")}
    names = [f"T{i}" for i in range(1, 11)]   # T1 to T10 are present in every case (chest scans stop at different levels)
    spine = np.stack([V[n] for n in names]); org = spine.mean(0)
    ribs = {(a[0], a[1]): np.array(a[5])[:, :3] for a in parse(sk, "rib")}
    rb = np.stack([resample(ribs[(s, i)], 8) for s in ("left", "right") for i in RIBS]) - org
    ls = {a[0]: a for a in parse(f"{R}/copd_{c:02d}_lungsurface_exp.py", "surface")}
    lu = []
    for nm in ("lung_left", "lung_right"):
        a = ls[nm]; lu += [np.array(a[2]) - org, np.array(a[4])]
    ct = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/copd_{c:02d}_exp.nii.gz")).astype(np.float32); body = body_mask(ct); SP = np.array([2.0, 1.5, 1.5])
    z0, z1 = sorted([V["T10"][0], V["T1"][0]]); th = np.linspace(0, 2 * np.pi, 24, endpoint=False); bd = []
    for z in np.linspace(z0, z1, 6):
        m = body[int(round(z / SP[0]))]; yx = np.argwhere(m) * SP[1:]; cen = yx.mean(0); rel = yx - cen; ang = np.arctan2(rel[:, 0], rel[:, 1]); rr = np.hypot(rel[:, 0], rel[:, 1])
        bd += [cen - org[1:]] + [[max(rr[np.abs(np.angle(np.exp(1j * (ang - t)))) < np.pi / 24].max(initial=0), 0)] for t in th]
    hu = json.load(open(f"{R}/copd_{c:02d}_exp_hu_classes.json")); mat = [g["mean_HU"] for g in hu["groups"]]
    return dict(spine=(spine - org).ravel(), ribs=rb.ravel(), lungs=np.concatenate([np.ravel(x) for x in lu]), body=np.concatenate([np.ravel(x) for x in bd]), mat=np.array(mat), lung_vol=None)


sets = [{(a[0], a[1]) for a in parse(f"{R}/copd_{c:02d}_skeleton_exp.py", "rib")} for c in cases]; common = set.intersection(*sets); RIBS = sorted({i for (_, i) in common if all((s_, i) in common for s_ in ("left", "right"))}); print("cases", cases, "ribs in every case, both sides:", RIBS)
F = {c: features(c) for c in cases}; blocks = ["spine", "ribs", "lungs", "body", "mat"]
X = {b: np.stack([F[c][b] for c in cases]) for b in blocks}; n = len(cases)
scale = {b: float(np.sqrt(((X[b] - X[b].mean(0)) ** 2).sum() / n)) for b in blocks}
J = np.concatenate([(X[b] - X[b].mean(0)) / scale[b] for b in blocks], 1)
U, S, Vt = np.linalg.svd(J, full_matrices=False); var = S ** 2 / (S ** 2).sum()
out = dict(cases=cases, numbers_per_block={b: int(X[b].shape[1]) for b in blocks}, total_numbers=int(sum(X[b].shape[1] for b in blocks)), cumulative_variance=[round(float(v), 3) for v in np.cumsum(var)])
# leave one case out: mean and K directions from the other cases, project the held-out vector, reconstruct; error in the original units per block
def loo(K):
    err = {b: [] for b in blocks}
    for i in range(n):
        tr = [j for j in range(n) if j != i]; M = {b: X[b][tr].mean(0) for b in blocks}; Jt = np.concatenate([(X[b][tr] - M[b]) / scale[b] for b in blocks], 1)
        _, _, Vk = np.linalg.svd(Jt, full_matrices=False); Vk = Vk[:K]; j = np.concatenate([(X[b][i] - M[b]) / scale[b] for b in blocks]); rec = Vk.T @ (Vk @ j); o = 0
        for b in blocks:
            w = X[b].shape[1]; e = (rec[o:o + w] - j[o:o + w]) * scale[b]; err[b].append(float(np.sqrt((e ** 2).mean()))); o += w
    return {b: round(float(np.mean(err[b])), 2) for b in blocks}
out["leave_one_out_rmse_per_number"] = {f"K={K}": loo(K) for K in (0, 1, 2, 3, 5, min(7, n - 2))}
out["note"] = "RMSE per number in mm for spine, ribs, lungs (center in mm, coefficients in mm), body; HU for mat. K=0 is the mean program."
json.dump(out, open(f"{R}/population_pca.json", "w"), indent=1); print(json.dumps(out, indent=1))
