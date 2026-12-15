"""Vessel tree from the native-resolution CT: one rooted tree per lung with parent-child links.

Usage: python scripts/native_tree.py cache.npz out_prefix [low high]
cache.npz comes from vesselness.py. Vessel mask = hysteresis threshold on the tube filter V inside each lung (default 7 / 18), pieces under 60 voxels dropped.
Radius: image-based by default (environment RADIUS=boundary, see below); RADIUS=scale gives sqrt(2) * sigma of the best tube-filter scale (the earlier method). Root = skeleton point with the largest radius in the lung.
Program lines: branch(lung, id, parent, [[z, y, x, r], ...]) in mm on the same coordinates as the working grid (origin 0, z up from slice 0).
"""
import sys, os, json, time, numpy as np, scipy.ndimage as ndi
from skimage.filters import apply_hysteresis_threshold
sys.path.insert(0, os.path.dirname(__file__))
from tree import build_tree

cache, out = sys.argv[1:3]; lo, hi = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (7.0, 18.0)
d = np.load(cache); V, S, lung = d["V"], d["S"], d["lung"]; vox = float(d["vox"]); org = np.array(d["origin_mm"]); sp = (vox,) * 3; t0 = time.time()
m = apply_hysteresis_threshold(V, lo, hi) & (lung > 0)
lab, k = ndi.label(m, np.ones((3, 3, 3))); sz = np.bincount(lab.ravel()); m = np.isin(lab, np.nonzero(sz >= 60)[0][1:])
R = np.maximum(np.sqrt(2.0) * S, 0.5 * vox)
if os.environ.get("RADIUS", "boundary") == "boundary":
    # Image-based radius (validated on a phantom, scripts/radius_phantom.py): where the CT itself shows the vessel (above -400 HU, the half-maximum between blood and lung, within 2.5 mm of a
    # filter detection) the mask and the radius come from the image: radius = distance to the mask boundary + half a voxel. Thin vessels the threshold misses keep the filter mask and
    # radius = sqrt(2) x scale - 0.5 mm (only filter voxels with scale <= 2 mm; larger scales are the merged-blob responses that caused the earlier fault). A group of neighboring vessels therefore stays a group of separate vessels.
    ct = d["ct"].astype(np.float32); lg = lung > 0; it = lambda mm: int(round(mm / vox))
    near = ndi.binary_dilation(m, iterations=it(2.5)) & (ct > -400) & lg
    M = near | (m & (S <= 2.0)); lab, k = ndi.label(M, np.ones((3, 3, 3))); sz = np.bincount(lab.ravel()); M = np.isin(lab, np.nonzero(sz >= 60)[0][1:])
    edt = ndi.distance_transform_edt(M, sampling=vox) + 0.5 * vox; R = np.where(near, edt, np.maximum(np.sqrt(2.0) * S - 0.5, 0.5 * vox)).astype(np.float32); m = M
lines = ["# Lung vessel tree, native CT. branch(lung, id, parent, [[z, y, x, r], ...]) in mm; parent -1 = root branch."]; stats = {}
for side, name in ((1, "left"), (2, "right")):
    ms = m & (lung == side); br, info = build_tree(ms, sp, spur_mm=3.0, step=4, gap_mm=float(os.environ.get("GAP", 8.0)), min_len_mm=8.0, radius_map=R)
    L = [float(np.linalg.norm(np.diff(b["pts"][:, :3], axis=0), axis=1).sum()) for b in br]
    def root_of(i):
        while br[i]["parent"] >= 0: i = br[i]["parent"]
        return i
    key = lambda i: tuple(np.round(br[root_of(i)]["pts"][0, :3], 1))        # root branches that start at the same point belong to one tree
    kk = [key(i) for i in range(len(br))]; ids = {k_: j for j, k_ in enumerate(dict.fromkeys(kk))}; rt = np.array([ids[k_] for k_ in kk]); tl = {r: sum(L[i] for i in np.nonzero(rt == r)[0]) for r in set(rt)}
    main = max(tl, key=tl.get); all_len = sum(L); keep = np.nonzero(rt == main)[0]; remap = {int(o): j for j, o in enumerate(keep)}
    dropped = dict(trees_dropped=len(tl) - 1, length_dropped_m=round((all_len - tl[main]) / 1000, 2))
    br = [dict(pts=br[i]["pts"], parent=remap.get(br[i]["parent"], -1)) for i in keep]; L = [L[i] for i in keep]
    depth = np.zeros(len(br), int)
    for i, b in enumerate(br):
        j, dd = b["parent"], 0
        while j >= 0: dd += 1; j = br[j]["parent"]
        depth[i] = dd
    rad = np.concatenate([b["pts"][:, 3] for b in br])
    stats[name] = dict(mask_voxels=int(ms.sum()), skeleton_voxels=info.get("skeleton_voxels"), pieces_before_linking=info.get("pieces"), trees_rooted=info.get("roots"), branches=len(br),
                       root_branches=int(sum(b["parent"] < 0 for b in br)), total_length_m=round(sum(L) / 1000, 2), max_depth=int(depth.max()), **dropped, median_branch_mm=round(float(np.median(L)), 1),
                       radius_mm_median=round(float(np.median(rad)), 2), radius_mm_p95=round(float(np.percentile(rad, 95)), 2), radius_mm_max=round(float(rad.max()), 2))
    lines.append(f"# {name}")
    for i, b in enumerate(br):
        p = b["pts"].copy(); p[:, :3] += org; lines.append(f"branch('{name}', {i}, {b['parent']}, {np.round(p, 1).tolist()})")
    print(name, stats[name], f"{time.time() - t0:.0f}s", flush=True)
open(out + ".py", "w").write("\n".join(lines) + "\n"); json.dump(dict(thresholds=[lo, hi], voxel_mm=vox, **stats), open(out + ".json", "w"), indent=1)
