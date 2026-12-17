"""The translation tracker of scripts/tumor_track_4dlung.py run again from the cropped CTs (scripts/tumor_roi_4dlung.py), with the template size changed, to show how much the tracked range depends on the settings.

Usage: python -I scripts/tumor_track_variants_4dlung.py [workers] [VARIANTS] [KEYS]       VARIANTS: comma-separated subset of orig, tight, loose, ref0 (default orig,tight,loose); KEYS: optional comma-separated <patient number>_<last 8 characters of the study uid>
Writes results/tumor_track_variants_4dlung/<variant>/<patient dir>_<study8>.json in the layout of the first tracker's files; an existing file is kept.
orig   the settings of the first tracker (template = tumor bounding box + 12 mm in x and y and 15 mm in z; metric mask = tumor dilated by 4 mm). Run from the crops it must reproduce the first tracker's displacements: it checks that the crops hold what the tracker saw.
tight  template margin 6 mm in x and y and 7.5 mm in z, metric mask dilated by 2 mm
loose  template margin 24 mm in x and y and 30 mm in z, metric mask dilated by 8 mm
ref0   the settings of the first tracker with phase 0 percent as the reference phase (see the note: in sessions whose contours were copied from one phase, the contour is right on phase 0 only)
Everything else (reference phase, optimizer, 3 resolution levels, correlation metric, translation only) is as in the first tracker. Nothing was tuned: the two variants are the first tracker's margins halved and doubled.
"""
import sys, os, glob, json, time, numpy as np, SimpleITK as sitk
from scipy.ndimage import distance_transform_edt

ROI_DIR = "results/tumor_roi_4dlung"; OUT = "results/tumor_track_variants_4dlung"
VARIANTS = dict(orig=dict(margin_xy=12.0, margin_z=15.0, dil=4.0), tight=dict(margin_xy=6.0, margin_z=7.5, dil=2.0), loose=dict(margin_xy=24.0, margin_z=30.0, dil=8.0), ref0=dict(margin_xy=12.0, margin_z=15.0, dil=4.0, ref=0))


def image(z, p):
    im = sitk.GetImageFromArray(z[f"ct{p}"].astype(np.float32)); im.SetOrigin(tuple(float(v) for v in z[f"origin{p}"])); im.SetSpacing(tuple(float(v) for v in z[f"spacing{p}"])); im.SetDirection(tuple(float(v) for v in z[f"direction{p}"])); return im


def track(key_base, v):
    z = np.load(f"{ROI_DIR}/{key_base}.npz"); meta = json.load(open(f"{ROI_DIR}/{key_base}.json")); ph = meta["phases"]; ref = v.get("ref", meta["reference_phase"])
    img = image(z, ref); mask = z[f"mask{ref}"].astype(bool); sp = img.GetSpacing(); sz = img.GetSize(); idx = np.argwhere(mask); lo, hi = idx.min(0), idx.max(0)
    m_ = [int(np.ceil(v["margin_xy"] / sp[0])), int(np.ceil(v["margin_xy"] / sp[1])), int(np.ceil(v["margin_z"] / sp[2]))]
    x0, y0, z0 = int(max(lo[2] - m_[0], 0)), int(max(lo[1] - m_[1], 0)), int(max(lo[0] - m_[2], 0)); x1, y1, z1 = int(min(hi[2] + m_[0] + 1, sz[0])), int(min(hi[1] + m_[1] + 1, sz[1])), int(min(hi[0] + m_[2] + 1, sz[2]))
    tmpl = sitk.RegionOfInterest(img, [x1 - x0, y1 - y0, z1 - z0], [x0, y0, z0]); dist = distance_transform_edt(~mask[z0:z1, y0:y1, x0:x1], sampling=(sp[2], sp[1], sp[0])); mm = sitk.GetImageFromArray((dist <= v["dil"]).astype(np.uint8)); mm.CopyInformation(tmpl)
    out = dict(reference_phase=ref, roi_voxels=[x1 - x0, y1 - y0, z1 - z0], metric_mask_voxels=int((dist <= v["dil"]).sum()), settings=v, phases={}, method="translation tracker run from the crops (scripts/tumor_track_variants_4dlung.py)")
    for p in ph:
        if p == ref: out["phases"][p] = dict(displacement_mm=[0.0, 0.0, 0.0], correlation=None, stop=None); continue
        mov = image(z, p); R = sitk.ImageRegistrationMethod(); R.SetMetricAsCorrelation(); R.SetMetricFixedMask(mm); R.SetInterpolator(sitk.sitkLinear)
        R.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=0.01, numberOfIterations=120, relaxationFactor=0.5, gradientMagnitudeTolerance=1e-7); R.SetOptimizerScalesFromPhysicalShift()
        R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn(); R.SetInitialTransform(sitk.TranslationTransform(3), inPlace=False)
        tr = R.Execute(tmpl, mov); t = tr.GetParameters(); out["phases"][p] = dict(displacement_mm=[round(float(a), 3) for a in t], correlation=round(float(R.GetMetricValue()), 4), stop=R.GetOptimizerStopConditionDescription()[:60])
    D = np.array([out["phases"][p]["displacement_mm"] for p in ph]); out["range_xyz_mm"] = [round(float(a), 2) for a in np.ptp(D, axis=0)]; out["max_pair_distance_mm"] = round(float(max(np.linalg.norm(a - b) for a in D for b in D)), 2); out["error"] = None
    return out


def one(args):
    key_base, vn = args; f = f"{OUT}/{vn}/{key_base}.json"
    if os.path.exists(f): return key_base, vn, None, 0.0
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2); t0 = time.time()
    try: r = track(key_base, VARIANTS[vn])
    except Exception as e: r = dict(error=f"{type(e).__name__}: {e}")
    r["session_dir"] = key_base; json.dump(r, open(f, "w"), indent=1); return key_base, vn, r, time.time() - t0


if __name__ == "__main__":
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 1; vns = sys.argv[2].split(",") if len(sys.argv) > 2 else ["orig", "tight", "loose"]; only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None; bases = []
    for vn in vns: os.makedirs(f"{OUT}/{vn}", exist_ok=True)
    for f in sorted(glob.glob(f"{ROI_DIR}/*.json")):
        b = os.path.basename(f)[:-5]; k = b.split("_")[0] + "_" + b.split("_")[-1]
        if json.load(open(f)).get("error") is None and os.path.exists(f[:-5] + ".npz") and (only is None or k in only): bases.append(b)
    jobs = [(b, vn) for b in bases for vn in vns]; print(len(bases), "sessions,", len(jobs), "runs", flush=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(w) as ex:
        for b, vn, r, sec in ex.map(one, jobs):
            print(b, vn, "kept" if r is None else (r["error"] or f"range {r['range_xyz_mm']} maxpair {r['max_pair_distance_mm']}"), f"{sec:.0f}s", flush=True)
