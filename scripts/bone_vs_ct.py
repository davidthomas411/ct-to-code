"""Bone program drawn from its code against the CT, plus the share of the body each class of tissue holds.

Usage: python scripts/bone_vs_ct.py CASE PHASE bone_program.py out_prefix
Writes <out>.png and <out>.json. Working grid 1.5 x 1.5 x 2 mm. Class membership uses TotalSegmentator masks (a segmentation, not ground truth).
"""
import sys, os, ast, json, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from tree import raster, dice
from native import DIBH
case, phase, prog, out = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]; SP = np.array([2.0, 1.5, 1.5])
ct = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/copd_{case:02d}_{phase}.nii.gz")).astype(np.float32); seg = f"{DIBH}/seg_copd/copd_{case:02d}_{phase}"
br, sph = [], []
for l in open(prog):
    if l.startswith("branch("): a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); br.append(dict(parent=a[1], pts=np.array(a[2])))
    elif l.startswith("sphere("): sph.append(ast.literal_eval(l[7:l.rindex(")")]))
R = raster(br, sph, ct.shape, SP); print("bone program voxels", int(R.sum()), "branches", len(br), "spheres", len(sph))
def union(names):
    u = np.zeros(ct.shape, bool)
    for n in names:
        f = f"{seg}/{n}.nii.gz"
        if os.path.exists(f): u |= sitk.GetArrayFromImage(sitk.ReadImage(f)) > 0
    return u
ls = os.listdir(seg); has = lambda pre: [f[:-7] for f in ls if f.startswith(pre)]
bone = union(has("rib_") + has("vertebrae_") + ["sternum", "clavicula_left", "clavicula_right", "scapula_left", "scapula_right", "humerus_left", "humerus_right", "costal_cartilages"])
lung = union(has("lung_")); heart = union(["heart", "aorta", "superior_vena_cava", "inferior_vena_cava", "pulmonary_vein", "brachiocephalic_trunk", "subclavian_artery_left", "subclavian_artery_right", "esophagus", "trachea"])
organs = union(["liver", "spleen", "stomach", "kidney_left", "kidney_right", "pancreas", "adrenal_gland_left", "adrenal_gland_right", "gallbladder", "colon", "small_bowel", "duodenum"])
muscle = union(has("autochthon") + has("iliopsoas") + has("gluteus"))
body = np.stack([ndi.binary_fill_holes(ndi.binary_opening(sl > -300, iterations=2)) for sl in ct]); lab, k = ndi.label(body); body = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
other = body & ~(bone | lung | heart | organs | muscle)
share = {n: int((m & body).sum()) for n, m in dict(bone=bone, lung=lung, heart_vessels_airway=heart, abdominal_organs=organs, muscle=muscle, other_unsegmented=other).items()}
tot = int(body.sum()); table = {k: dict(voxels=v, percent_of_body=round(100 * v / tot, 1)) for k, v in share.items()}
res = dict(body_voxels=tot, classes=table, bone_program_dice_vs_union=round(float(dice(R, bone)), 3), bone_program_voxels=int(R.sum()), bone_union_voxels=int(bone.sum())); print(json.dumps(res, indent=1))
json.dump(res, open(out + ".json", "w"), indent=1)
# Figure: three axial slices. CT (bone window), the program in the same slice, and the agreement with the TotalSegmentator bone mask
zs = np.nonzero(bone.any(axis=(1, 2)))[0]; levels = [int(zs.min() + f * (zs.max() - zs.min())) for f in (0.2, 0.5, 0.8)]
fig, ax = plt.subplots(3, 3, figsize=(15, 15)); ext = [0, ct.shape[2] * 1.5, 0, ct.shape[1] * 1.5]
for r, z in enumerate(levels):
    pr = R[z]; bm = bone[z]; rgb = np.zeros(pr.shape + (3,)); rgb[pr & bm] = (0.85, 0.85, 0.85); rgb[pr & ~bm] = (0.85, 0.25, 0.1); rgb[~pr & bm] = (0.15, 0.4, 0.85)
    ax[r, 0].imshow(ct[z], extent=ext, cmap="gray", vmin=-400, vmax=800); ax[r, 0].set_title(f"Axial slice {z}: CT, window -400 to 800 HU")
    ax[r, 1].imshow(pr, extent=ext, cmap="gray", vmin=0, vmax=1); ax[r, 1].set_title("Bone program in the same slice")
    ax[r, 2].imshow(rgb, extent=ext); ax[r, 2].set_title("Gray both, red program only, blue mask only")
    for a in ax[r]: a.axis("off")
fig.suptitle(f"COPDgene case {case}, {phase}: bone program against CT"); fig.tight_layout(); fig.savefig(out + ".png", dpi=75); print("wrote", out + ".png")
