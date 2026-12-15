"""Draw the program from its code: vessel tree as polylines with radius, a zoomed subtree with its points, and one rib with its tubes and spheres.
Usage: python scripts/representation_fig.py tree.py bone.py CASE PHASE out.png   (coronal view, mm, z up). Real data only."""
import sys, os, ast, numpy as np, SimpleITK as sitk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle
sys.path.insert(0, os.path.dirname(__file__)); from native import DIBH
tree_f, bone_f, case, phase, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
B = []
for l in open(tree_f):
    if l.startswith("branch("): a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); B.append(dict(lung=a[0], id=a[1], parent=a[2], pts=np.array(a[3])))
left = [b for b in B if b["lung"] == "left"]; byid = {b["id"]: b for b in left}
kids = {}; [kids.setdefault(b["parent"], []).append(b["id"]) for b in left]
def sub(i):
    out = [i]; [out.extend(sub(k)) for k in kids.get(i, [])]; return out
gen = {}
def setgen(i, g): gen[i] = g; [setgen(k, g + 1) for k in kids.get(i, [])]
import sys as _s; _s.setrecursionlimit(10000); [setgen(b["id"], 0) for b in left if b["parent"] < 0]
fig, ax = plt.subplots(1, 3, figsize=(17, 9))
for b in left: ax[0].plot(b["pts"][:, 2], b["pts"][:, 0], "-", color="#1f4e79", lw=max(0.4, b["pts"][:, 3].mean() * 0.9), solid_capstyle="round")
ax[0].set_title(f"Left-lung vessel tree\n{len(left)} branches, line width = radius"); ax[0].set_aspect("equal")
# subtree: the generation-3 branch with the most descendants
cand = [i for i in gen if 20 <= len(sub(i)) <= 35]; top = max(cand, key=lambda i: byid[i]["pts"][:, 3].mean()); ids = sub(top); P = np.vstack([byid[i]["pts"] for i in ids])
cols = plt.get_cmap("tab20")
for k, i in enumerate(ids):
    p = byid[i]["pts"]; c = cols(k % 20); ax[1].plot(p[:, 2], p[:, 0], "-", color=c, lw=1.0)
    for q in p: ax[1].add_patch(Circle((q[2], q[0]), q[3], fill=False, ec=c, lw=0.6))
    ax[1].plot(p[:, 2], p[:, 0], ".", color=c, ms=3)
    if len(ids) <= 40: ax[1].annotate(f"{i}", (p[len(p) // 2, 2], p[len(p) // 2, 0]), fontsize=7)
pad = 8; ax[1].set_xlim(P[:, 2].min() - pad, P[:, 2].max() + pad); ax[1].set_ylim(P[:, 0].min() - pad, P[:, 0].max() + pad); ax[1].set_aspect("equal")
ax[1].set_title(f"Subtree of branch {top}: {len(ids)} branches\ndots = stored points, circles = their radii, numbers = branch ids")
# rib: tubes and spheres
nm = "rib_left_5"; br, sph, cur = [], [], None
for l in open(bone_f):
    if l.startswith("# "): cur = l[2:].strip()
    elif cur == nm and l.startswith("branch("): a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); br.append(np.array(a[2]))
    elif cur == nm and l.startswith("sphere("): sph.append(ast.literal_eval(l[7:l.rindex(")")]))
m = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/seg_copd/copd_{case:02d}_{phase}/{nm}.nii.gz")) > 0
zz, yy, xx = np.nonzero(m); ax[2].plot(xx * 1.5, zz * 2.0, "s", color="#dddddd", ms=2.5, mew=0)
for p in br:
    ax[2].plot(p[:, 2], p[:, 0], "-", color="#1f4e79", lw=1.2)
    for q in p: ax[2].add_patch(Circle((q[2], q[0]), q[3], fill=False, ec="#1f4e79", lw=0.6))
for s in sph: ax[2].add_patch(Circle((s[2], s[0]), s[3], fill=False, ec="#c0561f", lw=0.5))
ax[2].set_aspect("equal"); ax[2].set_title(f"{nm}\ngray = mask, blue = {len(br)} tube branches, orange = {len(sph)} spheres")
for a in ax: a.set_xlabel("x, mm"); a.set_ylabel("z, mm")
fig.tight_layout(); fig.savefig(out, dpi=85); print("wrote", out, "subtree", top, len(ids), "rib branches", len(br), "spheres", len(sph))
