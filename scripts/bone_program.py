"""Bone masks -> program of rooted tube trees plus residual spheres, scored per bone against the TotalSegmentator mask.

Usage: python scripts/bone_program.py CASE PHASE out_prefix
Working grid 1.5 x 1.5 x 2 mm. Reference = TotalSegmentator mask (a segmentation, not ground truth).
Writes <out>.py (branch(...) and sphere(...) lines, mm) and <out>.json (per-bone scores).
"""
import sys, os, json, time, numpy as np, SimpleITK as sitk
sys.path.insert(0, os.path.dirname(__file__))
from tree import build_tree, raster, fill_spheres, dice
from native import DIBH

case, phase, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; SP = np.array([2.0, 1.5, 1.5]); seg = f"{DIBH}/seg_copd/copd_{case:02d}_{phase}"
names = [f"rib_{s}_{i}" for s in ("left", "right") for i in range(1, 13)] + [f"vertebrae_{v}" for v in [f"C{i}" for i in range(1, 8)] + [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]] \
      + ["sternum", "clavicula_left", "clavicula_right", "scapula_left", "scapula_right", "humerus_left", "humerus_right", "costal_cartilages"]
lines = ["# Bone program. branch(id, parent, [[z, y, x, r], ...]) and sphere([z, y, x, r]) in mm; ids are per structure."]; res = []; t0 = time.time(); allref = None; allcov = None
for nm in names:
    f = f"{seg}/{nm}.nii.gz"
    if not os.path.exists(f): continue
    m = sitk.GetArrayFromImage(sitk.ReadImage(f)) > 0
    if m.sum() < 30: continue
    if allref is None: allref = np.zeros(m.shape, bool); allcov = np.zeros(m.shape, bool)
    br, info = build_tree(m, SP, spur_mm=4.0, step=3, gap_mm=0.0)
    tube = raster(br, [], m.shape, SP); sph, cov = fill_spheres(m, tube, SP, stop_frac=0.02, max_spheres=400)
    nums = sum(len(b["pts"]) * 4 for b in br) + 4 * len(sph)
    res.append(dict(name=nm, voxels=int(m.sum()), branches=len(br), spheres=len(sph), numbers=int(nums), dice_tubes=round(float(dice(tube, m)), 3), dice_all=round(float(dice(cov, m)), 3)))
    allref |= m; allcov |= cov
    lines.append(f"# {nm}")
    for i, b in enumerate(br): lines.append(f"branch({i}, {b['parent']}, {np.round(b['pts'], 1).tolist()})")
    for s in sph: lines.append(f"sphere({np.round(s, 1).tolist()})")
    print(f"{nm:18s} vox {m.sum():6d} branches {len(br):3d} spheres {len(sph):3d} dice tubes {res[-1]['dice_tubes']:.3f} all {res[-1]['dice_all']:.3f}", flush=True)
tot = dict(structures=len(res), voxels=int(allref.sum()), numbers=int(sum(r["numbers"] for r in res)), dice_union=round(float(dice(allcov, allref)), 3),
           median_dice_all=round(float(np.median([r["dice_all"] for r in res])), 3), seconds=round(time.time() - t0))
print(tot); open(out + ".py", "w").write("\n".join(lines) + "\n"); json.dump(dict(total=tot, per_bone=res), open(out + ".json", "w"), indent=1)
