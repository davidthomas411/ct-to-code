"""HU statistics per TotalSegmentator structure, and how much of the CT's HU variance a piecewise-constant model explains.

Usage: python scripts/hu_classes.py CASE PHASE out.json
Working grid. Voxels are taken from masks eroded by one voxel (less partial volume). Overlaps go to the smaller structure.
Model A: every structure = its mean HU, unsegmented body voxels = their own mean. Model B: same with structures merged into the groups below.
R2 = 1 - residual sum of squares / total sum of squares, over body voxels. Reference masks are a segmentation, not ground truth."""
import sys, os, json, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__)); from native import DIBH
case, phase, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
ct = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/copd_{case:02d}_{phase}.nii.gz")).astype(np.float32); seg = f"{DIBH}/seg_copd/copd_{case:02d}_{phase}"
body = np.stack([ndi.binary_fill_holes(ndi.binary_opening(s > -300, iterations=2)) for s in ct]); lab, _ = ndi.label(body); body = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
def group(n):
    if n.startswith("lung_"): return "lung"
    if n.startswith(("rib_", "vertebrae_", "sternum", "clavicula", "scapula", "humerus", "femur", "hip_", "sacrum", "skull", "costal")): return "bone"
    if n in ("heart", "atrial_appendage_left"): return "heart"
    if n in ("aorta", "superior_vena_cava", "inferior_vena_cava", "pulmonary_vein", "brachiocephalic_trunk", "brachiocephalic_vein_left", "brachiocephalic_vein_right", "subclavian_artery_left", "subclavian_artery_right", "common_carotid_artery_left", "common_carotid_artery_right", "portal_vein_and_splenic_vein", "iliac_artery_left", "iliac_artery_right", "iliac_vena_left", "iliac_vena_right"): return "large vessels"
    if n in ("trachea", "esophagus"): return "airway and esophagus"
    if n.startswith(("autochthon", "iliopsoas", "gluteus")): return "skeletal muscle"
    if n in ("stomach", "small_bowel", "duodenum", "colon"): return "bowel and stomach"
    if n in ("liver", "spleen", "pancreas", "gallbladder") or n.startswith(("kidney", "adrenal")): return "solid organs"
    return "other structure"
items = []
for f in sorted(os.listdir(seg)):
    m = sitk.GetArrayFromImage(sitk.ReadImage(f"{seg}/{f}")) > 0
    if m.sum() >= 50: items.append((f[:-7], m))
items.sort(key=lambda t: t[1].sum()); lbl = -np.ones(ct.shape, np.int32)
for i, (n, m) in enumerate(items): lbl[ndi.binary_erosion(m, iterations=1) & (lbl < 0)] = i
res = []; modelA = np.zeros(ct.shape, np.float32); modelB = np.zeros(ct.shape, np.float32); G = {}
for i, (n, m) in enumerate(items):
    v = ct[lbl == i]
    if len(v) < 20: continue
    res.append(dict(name=n, group=group(n), voxels=int(len(v)), mean_HU=round(float(v.mean()), 1), sd_HU=round(float(v.std()), 1))); modelA[lbl == i] = v.mean(); G.setdefault(group(n), []).append(ct[lbl == i])
for g, vs in G.items():
    v = np.concatenate(vs); gm = v.mean()
    for i, (n, m) in enumerate(items):
        if group(n) == g: modelB[lbl == i] = gm
rest = body & (lbl < 0); rm = ct[rest].mean(); modelA[rest] = rm; modelB[rest] = rm
tot = float(((ct[body] - ct[body].mean()) ** 2).sum()); r2 = lambda M: round(1 - float(((ct[body] - M[body]) ** 2).sum()) / tot, 3)
grp = []
for g, vs in sorted(G.items(), key=lambda kv: -sum(len(x) for x in kv[1])):
    v = np.concatenate(vs); grp.append(dict(group=g, structures=len(vs), voxels=int(len(v)), mean_HU=round(float(v.mean()), 1), sd_HU=round(float(v.std()), 1)))
grp.append(dict(group="unsegmented body", structures=0, voxels=int(rest.sum()), mean_HU=round(float(rm), 1), sd_HU=round(float(ct[rest].std()), 1)))
R = dict(body_voxels=int(body.sum()), structures=len(res), groups=grp, per_structure=res, r2_per_structure_mean=r2(modelA), r2_group_mean=r2(modelB),
         rmse_per_structure_mean_HU=round(float(np.sqrt(((ct[body] - modelA[body]) ** 2).mean())), 1), body_HU_sd=round(float(ct[body].std()), 1))
print(json.dumps({k: v for k, v in R.items() if k != "per_structure"}, indent=1)); json.dump(R, open(out, "w"), indent=1)
