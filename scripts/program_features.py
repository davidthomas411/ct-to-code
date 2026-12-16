"""Fixed-length description of one scan's program (the blocks listed in population_pca2.py). features(c, R, DIBH) reads R/copd_CC_* program files and DIBH/{data,seg_copd} for case c."""
import sys, os, ast, json, numpy as np, SimpleITK as sitk
from scipy import special, ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH as DIBH
from bodymodel import body_mask
SP = np.array([2.0, 1.5, 1.5])
LOBES = ["lung_left", "lung_right", "lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
BONES = ["sternum", "clavicula_left", "clavicula_right", "scapula_left", "scapula_right", "humerus_left", "humerus_right", "costal_cartilages"]


def parse(path, key):
    return [ast.literal_eval("(" + l[len(key) + 1:l.rindex(")")] + ")") for l in open(path) if l.startswith(key + "(")]


def resample(P, n):
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1))]; g = np.linspace(0, s[-1], n)
    return np.stack([np.interp(g, s, P[:, k]) for k in range(P.shape[1])], 1)


def fib(n):
    i = np.arange(n) + 0.5; cz = 1 - 2 * i / n; ph = np.pi * (1 + 5 ** 0.5) * i; s = np.sqrt(1 - cz ** 2); return np.stack([cz, s * np.sin(ph), s * np.cos(ph)], 1)


def basis(n, L):
    pol = np.arccos(np.clip(n[:, 0], -1, 1)); az = np.arctan2(n[:, 1], n[:, 2]); cols = []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            Y = special.sph_harm_y(l, abs(m), pol, az) if hasattr(special, "sph_harm_y") else special.sph_harm(abs(m), l, az, pol)
            cols.append(np.sqrt(2) * (Y.real if m >= 0 else Y.imag) if m != 0 else Y.real)
    return np.stack(cols, 1)


def sh_hull(mask, L=12, N=3000):
    """Radial surface to the farthest inside point along each direction (the same mode for every structure), degree-L coefficients and the center in mm."""
    c = np.argwhere(mask).mean(0) * SP; d = fib(N); r = np.arange(0, 260.0, 1.0); P = c[None, None, :] + r[None, :, None] * d[:, None, :]; idx = (P / SP).reshape(-1, 3).T
    ins = ndi.map_coordinates(mask.astype(np.uint8), idx, order=0, mode="constant").reshape(len(d), len(r)) > 0
    last = (len(r) - 1 - np.argmax(ins[:, ::-1], axis=1)) * ins.any(1); B = basis(d, L)
    return c, np.linalg.solve(B.T @ B + 1e-3 * np.eye(B.shape[1]), B.T @ last.astype(float))


def moments(P):
    P = np.asarray(P, float); c = P.mean(0); C = np.cov(P.T) if len(P) > 3 else np.zeros((3, 3)); return c, np.sqrt(np.maximum(np.linalg.eigvalsh(C)[::-1], 0))   # center and the three extents (sqrt of covariance eigenvalues), mm


def features(c, R="results", DIBH=DIBH):
    sk = f"{R}/copd_{c:02d}_skeleton_exp.py"; V = {a[0]: a for a in parse(sk, "vertebra")}; org = np.mean([V[f"T{i}"][2] for i in range(1, 11)], 0); NaN = np.nan; F = {}
    rib = {(a[0], a[1]): a for a in parse(sk, "rib")}; blk = []
    for s in ("left", "right"):
        for i in range(1, 13):
            if (s, i) in rib: S = np.array(rib[(s, i)][5])[:, [0, 1, 2, 3, 4]]; S[:, :3] -= org; blk.append(resample(S, 20).ravel())
            else: blk.append(np.full(100, NaN))
    F["ribs"] = np.concatenate(blk); blk = []
    for i in range(1, 13):
        n = f"T{i}"
        if n in V:
            a = V[n]; E = np.array(a[3]); cen, cov = moments(E[:, :3] - org); blk.append(np.concatenate([np.array(a[2]) - org, cen, cov, E[:, 3:6].mean(0)]))
        else: blk.append(np.full(12, NaN))
    F["vert"] = np.concatenate(blk)
    ob = {}; cur = None
    for l in open(f"{R}/copd_{c:02d}_exp_bone.py"):
        if l.startswith("# "): cur = l[2:].strip(); ob[cur] = []
        elif cur and l.startswith("branch("): ob[cur] += [p for p in ast.literal_eval("(" + l[7:l.rindex(")")] + ")")[2]]
        elif cur and l.startswith("sphere("): ob[cur].append(ast.literal_eval(l[7:l.rindex(")")]))
    blk = []
    for b in BONES:
        if b in ob and len(ob[b]) > 3:
            P = np.array(ob[b]); cen, cov = moments(P[:, :3] - org); blk.append(np.concatenate([cen, cov, [P[:, 3].mean()]]))
        else: blk.append(np.full(7, NaN))
    F["bones"] = np.concatenate(blk)
    ct = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/copd_{c:02d}_exp.nii.gz")).astype(np.float32); body = body_mask(ct)
    z0, z1 = sorted([V["T10"][2][0], V["T1"][2][0]]); th = np.linspace(0, 2 * np.pi, 32, endpoint=False); sk_ = []
    for z in np.linspace(z0, z1, 12):
        yx = np.argwhere(body[int(round(z / SP[0]))]) * SP[1:]; cen = yx.mean(0); rel = yx - cen; ang = np.arctan2(rel[:, 0], rel[:, 1]); rr = np.hypot(rel[:, 0], rel[:, 1])
        sk_ += list(cen - org[1:]) + [float(rr[np.abs(np.angle(np.exp(1j * (ang - t)))) < np.pi / 32].max(initial=0)) for t in th]
    F["skin"] = np.array(sk_)
    sg = f"{DIBH}/seg_copd/copd_{c:02d}_exp"; M = {nm: sitk.GetArrayFromImage(sitk.ReadImage(f"{sg}/{nm}.nii.gz")) > 0 for nm in LOBES[2:]}
    M["lung_left"] = M["lung_upper_lobe_left"] | M["lung_lower_lobe_left"]; M["lung_right"] = M["lung_upper_lobe_right"] | M["lung_middle_lobe_right"] | M["lung_lower_lobe_right"]; lu = []; boxes = {}
    for nm in LOBES:
        m = M[nm]; cc, co = sh_hull(m); lu.append(np.concatenate([cc - org, co]))
        if nm in ("lung_left", "lung_right"): idx = np.argwhere(m) * SP; boxes[nm] = (idx.min(0), idx.max(0))
    F["lungs"] = np.concatenate(lu); tr = {"left": [], "right": []}
    for a in parse(f"{R}/copd_{c:02d}_exp_tree.py", "branch"): tr[a[0]].append(np.array(a[3]))
    vs = []
    for side in ("left", "right"):
        lo, hi = boxes[f"lung_{side}"]; seg_len, seg_r, seg_mid, blen = [], [], [], []
        for p in tr[side]:
            d = np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1); seg_len += list(d); seg_r += list((p[1:, 3] + p[:-1, 3]) / 2); seg_mid += list((p[1:, :3] + p[:-1, :3]) / 2); blen.append(d.sum())
        seg_len, seg_r, seg_mid = np.array(seg_len), np.array(seg_r), np.array(seg_mid); bins = np.digitize(seg_r, [0.8, 1.2, 2.0, 3.5]); byr = [seg_len[bins == k].sum() / seg_len.sum() for k in range(5)]
        g = np.clip(((seg_mid - lo) / (hi - lo + 1e-9) * 4).astype(int), 0, 3); H = np.zeros((4, 4, 4)); np.add.at(H, (g[:, 0], g[:, 1], g[:, 2]), seg_len)
        vs.append(np.concatenate([[len(tr[side]), seg_len.sum() / 1000], byr, [np.average(seg_r, weights=seg_len), seg_r.max(), np.median(blen)], (H / H.sum()).ravel()]))
    F["vessels"] = np.concatenate(vs)
    F["mat"] = np.array([g["mean_HU"] for g in json.load(open(f"{R}/copd_{c:02d}_exp_hu_classes.json"))["groups"]])
    return F


