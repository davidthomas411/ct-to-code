"""Reconstruction floor for the whole field of view: draw every program that exists, fill each class with a HU model, and score against the CT.

Usage: python scripts/full_recon.py CASE out_prefix        (phase: exp)
Programs used: body contour (bodymodel), ribs and vertebrae (skeleton program), other bones (bone program), vessel tree, lung density polynomial.
Classes with no program yet take their mask from TotalSegmentator (lung lobes, heart, organs, muscle, ...): these are listed in the ledger as "mask".
Scores are over the voxels of the CT body mask: R2 = 1 - SSE / SST and RMSE in HU. Variants add one piece at a time.
"""
import sys, os, ast, json, numpy as np, SimpleITK as sitk, scipy.ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from native import DIBH, LOBES
from bodymodel import body_mask, fit, render
from skeleton import raster_rib, raster_ellipsoids
from tree import raster
case, out = int(sys.argv[1]), sys.argv[2]; SP = np.array([2.0, 1.5, 1.5]); c = f"copd_{case:02d}_exp"; seg = f"{DIBH}/seg_copd/{c}"; R = "results"
ct = sitk.GetArrayFromImage(sitk.ReadImage(f"{DIBH}/data/copd_ds/{c}.nii.gz")).astype(np.float32); shape = ct.shape; body = body_mask(ct)
ld = lambda n: (sitk.GetArrayFromImage(sitk.ReadImage(f"{seg}/{n}.nii.gz")) > 0) if os.path.exists(f"{seg}/{n}.nii.gz") else np.zeros(shape, bool)
# --- programs
kn, M = fit(body, float(os.environ.get("KNOT_MM", 20.0)), int(os.environ.get("HARM", 10))); Bp = render(kn, M, shape); body_numbers = len(kn) * (3 + 2 * M)
if os.environ.get('TRUE_BODY'): Bp = body.copy()   # oracle: the CT body mask in place of the contour program, to separate contour error from the rest
rib = np.zeros(shape, bool); vert = np.zeros(shape, bool); sk_numbers = 0
for l in open(f"{R}/copd_{case:02d}_skeleton_exp.py"):
    if l.startswith("rib("):
        a = ast.literal_eval("(" + l[4:l.rindex(")")] + ")"); rib |= raster_rib(np.array(a[5]), shape, SP); sk_numbers += 6 * len(a[5]) + 6
    elif l.startswith("vertebra("):
        a = ast.literal_eval("(" + l[9:l.rindex(")")] + ")"); ell = [dict(center=np.array(e[:3]), axes=np.array(e[3:6]), R=np.array(e[6:15]).reshape(3, 3)) for e in a[3]]; vert |= raster_ellipsoids(ell, shape, SP); sk_numbers += 15 * len(ell)
other_bone = np.zeros(shape, bool); cur = None; br, sph = [], []; ob_numbers = 0
for l in open(f"{R}/copd_{case:02d}_exp_bone.py"):
    if l.startswith("# "): cur = l[2:].strip()
    elif cur and not cur.startswith(("rib_", "vertebrae_")):
        if l.startswith("branch("): a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); br.append(dict(parent=a[1], pts=np.array(a[2]))); ob_numbers += 4 * len(a[2])
        elif l.startswith("sphere("): sph.append(ast.literal_eval(l[7:l.rindex(")")])); ob_numbers += 4
other_bone = raster(br, sph, shape, SP)
tb = []; ves_numbers = 0
for l in open(f"{R}/copd_{case:02d}_exp_tree.py"):
    if l.startswith("branch("): a = ast.literal_eval("(" + l[7:l.rindex(")")] + ")"); tb.append(dict(parent=a[2], pts=np.array(a[3]))); ves_numbers += 4 * len(a[3])
ves = raster(tb, [], shape, SP)
# --- masks that still come from TotalSegmentator
lung = np.zeros(shape, bool)
for l in LOBES: lung |= ld(l)
SIDE = {}
if os.environ.get("LUNG_SH"):   # lung masks drawn from the spherical-harmonic lung surface programs instead of the TotalSegmentator lobes
    z = np.load(f"{R}/copd_{case:02d}_lungsurface_L12.npz"); SIDE = {"left": z["exp_lung_left"], "right": z["exp_lung_right"]}; lung = SIDE["left"] | SIDE["right"]
heart = ld("heart") | ld("aorta") | ld("superior_vena_cava") | ld("inferior_vena_cava") | ld("pulmonary_vein") | ld("trachea") | ld("esophagus")
if SIDE:   # the lung surface fills the mediastinal notch; heart, great vessels and airway take precedence where they overlap
    SIDE = {k_: v_ & ~heart for k_, v_ in SIDE.items()}; lung = SIDE['left'] | SIDE['right']
organs = np.zeros(shape, bool)
for n in ("liver", "spleen", "stomach", "kidney_left", "kidney_right", "pancreas", "colon", "small_bowel", "duodenum", "gallbladder", "adrenal_gland_left", "adrenal_gland_right"): organs |= ld(n)
muscle = np.zeros(shape, bool)
for f in os.listdir(seg):
    if f.startswith(("autochthon", "iliopsoas", "gluteus")): muscle |= ld(f[:-7])
bone_prog = rib | vert | other_bone
sse = lambda P: float(((ct[body] - P[body]) ** 2).sum()); sst = float(((ct[body] - ct[body].mean()) ** 2).sum()); rep = lambda P: dict(R2=round(1 - sse(P) / sst, 3), RMSE_HU=round(float(np.sqrt(((ct[body] - P[body]) ** 2).mean())), 1))
def paint(order):
    P = np.full(shape, -1000.0, np.float32); done = np.zeros(shape, bool)
    for m, val in order:
        m = m & ~done; P[m] = val(m) if callable(val) else val; done |= m
    return P
mean = lambda m: float(ct[m].mean()) if m.sum() else -1000.0
variants = []
soft = ct[Bp & ~lung & ~bone_prog].mean(); P0 = paint([(Bp, soft)]); variants.append(("body contour, one soft-tissue value", rep(P0)))
P1 = paint([(bone_prog, lambda m: mean(m)), (lung & Bp, lambda m: mean(m)), (Bp, lambda m: mean(m))]); variants.append(("+ bone programs, lung mask at one value", rep(P1)))
P2 = paint([(ves & lung, lambda m: mean(m)), (bone_prog, lambda m: mean(m)), (lung & Bp, lambda m: mean(m & ~ves)), (Bp, lambda m: mean(m))]); variants.append(("+ vessel tree program", rep(P2)))
# lung density polynomial per lung (degree 2 in z, y, x), parenchyma only
par = ndi.binary_erosion(lung, iterations=2) & (ct < -500) & ~ves; zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]; Z = np.stack([zz * 2.0, yy * 1.5, xx * 1.5], -1).astype(np.float32)
def design(p): z, y, x = (p[:, 0] - 150) / 150, (p[:, 1] - 160) / 160, (p[:, 2] - 160) / 160; return np.stack([np.ones_like(z), z, y, x, z * z, y * y, x * x, z * y, z * x, y * x], 1)
dens = np.full(shape, np.nan, np.float32); poly_numbers = 0
for side in ("left", "right"):
    sm = np.zeros(shape, bool)
    for l in LOBES:
        if l.endswith(side): sm |= ld(l)
    if SIDE: sm = SIDE[side].copy()
    fm = sm & par; coef = np.linalg.lstsq(design(Z[fm][::7]), ct[fm][::7], rcond=None)[0]; poly_numbers += len(coef); dens[sm] = design(Z[sm]) @ coef
lung_sd_const = float(ct[par].std()); lung_sd_poly = float(np.sqrt(np.nanmean((ct[par] - dens[par]) ** 2)))
P3 = paint([(ves & lung, lambda m: mean(m)), (bone_prog, lambda m: mean(m)), (lung & Bp, lambda m: 0), (Bp, lambda m: mean(m))]); P3[lung & Bp & ~ves & ~bone_prog] = dens[lung & Bp & ~ves & ~bone_prog]; P3 = np.nan_to_num(P3, nan=-800.0); variants.append(("+ lung density polynomial (2 x 10 numbers)", rep(P3)))
P4 = P3.copy()
for m in (muscle, organs, heart):
    mm = m & Bp & ~lung & ~bone_prog & ~ves; P4[mm] = mean(m & body)
variants.append(("+ heart, vessels, organs, muscle at one value per group (masks)", rep(P4)))
# ideal: every TotalSegmentator structure at its own mean (earlier result)
hu = json.load(open(f"{R}/copd_{case:02d}_exp_hu_classes.json")); variants.append(("reference: every TotalSegmentator structure at its own mean HU", dict(R2=hu["r2_per_structure_mean"], RMSE_HU=hu["rmse_per_structure_mean_HU"])))
np.savez_compressed(out + "_volume.npz", P=P4.astype(np.float16), body=Bp)
Bt = body; n = float(Bt.sum()); src = dict(program_body_contour_only=0)
cls = {"bone (programs)": bone_prog & Bt, "vessel tree (program)": ves & lung & Bt & ~bone_prog, "lung parenchyma (mask + density polynomial)": lung & Bt & ~ves & ~bone_prog, "heart, great vessels, airway (mask)": heart & Bt & ~lung & ~bone_prog,
       "abdominal organs (mask)": organs & Bt & ~bone_prog, "muscle (mask)": muscle & Bt & ~bone_prog}
used = np.zeros(shape, bool); ledger = {}
for k, m in cls.items(): m = m & ~used; ledger[k] = round(100 * float(m.sum()) / n, 1); used |= m
ledger["remaining soft tissue (one value)"] = round(100 * float((Bt & ~used).sum()) / n, 1)
res = dict(case=case, body_voxels=int(n), numbers=dict(body_contour=body_numbers, ribs_and_vertebrae=sk_numbers, other_bones=ob_numbers, vessel_tree=ves_numbers, lung_density_polynomial=poly_numbers),
           lung_parenchyma_SD_HU=dict(constant=round(lung_sd_const, 1), polynomial=round(lung_sd_poly, 1)), dice=dict(body_contour=round(float(2 * (Bp & body).sum() / (Bp.sum() + body.sum())), 4)), ledger_percent_of_body=ledger,
           variants=[dict(name=a, **b) for a, b in variants]); print(json.dumps(res, indent=1)); json.dump(res, open(out + ".json", "w"), indent=1)
