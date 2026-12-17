"""Track the tumor of a TCIA 4D-Lung 4DCT session through the 10 phases from the images, independent of how the clinic's contours were carried from phase to phase.

Usage: python -I scripts/tumor_track_4dlung.py ROOT [workers] [OUT] [PATIENTS]       ROOT/<patient>_<id>/<study>/{CT_*,RTSTRUCT_*}
Writes OUT/<patient>_<last 8 characters of the study uid>.json (OUT defaults to results/tumor_track_4dlung); an existing file is kept. PATIENTS: optional comma-separated patient numbers.
Why: in many repeat sessions the tumor contour is the same on all 10 phases (centroid range 0.0 mm), so the clinic's contours say nothing about motion there (scripts/fourdlung.py readers; notes/repeat_4dlung.md).
Method (translation only): the reference phase is the one with the smallest total lung contour volume if lung contours exist, otherwise the phase named by REF (default 50 percent). The clinic's tumor mask on the reference phase,
dilated by 4 mm, is the metric mask; the template is the reference CT in the bounding box of the mask plus 12 mm in x and y and 15 mm in z. For every other phase, the translation of the template that maximizes the correlation
with that phase's CT inside the metric mask (SimpleITK, 3 resolution levels, regular step gradient descent) is the displacement of the tumor relative to the reference phase (mm, patient LPS: x to patient left, y posterior, z superior).
Output per phase: displacement, final correlation, optimizer stop condition; per session: peak-to-peak range per axis (the displacement includes 0 at the reference phase) and the largest distance between two phases.
Not a deformable registration: a tumor that changes shape or is attached to a structure that moves differently is followed by its high-contrast core, and the result is checked against the clinic's contours only where those move.
"""
import sys, os, re, glob, json, time, numpy as np, SimpleITK as sitk
from scipy.ndimage import distance_transform_edt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fourdlung as FL


def track_session(sdir, ref_phase=None, margin_xy=12.0, margin_z=15.0, dil_mm=4.0):
    sess = FL.load_session(sdir); ph = sorted(p for p in sess["phases"] if sess["phases"][p].get("_tumor_mask") is not None)
    if len(ph) != 10: return dict(error=f"tumor mask on {len(ph)} phases"), None
    vol = {}                                                  # total lung contour volume per phase, if the lungs are contoured on all phases
    for p in ph:
        r = sess["phases"][p]["rois"]; vol[p] = (r["RLung"]["volume_ml"] + r["LLung"]["volume_ml"]) if r.get("RLung") and r.get("LLung") else None
    ref = ref_phase if ref_phase is not None else (min(ph, key=lambda p: vol[p]) if all(v is not None for v in vol.values()) else 50)
    if ref not in ph: ref = ph[len(ph) // 2]
    mask, img = sess["phases"][ref]["_tumor_mask"]; sp = img.GetSpacing(); sz = img.GetSize(); idx = np.argwhere(mask)
    if len(idx) == 0: return dict(error="empty tumor mask on the reference phase"), None
    lo, hi = idx.min(0), idx.max(0); m_ = [int(np.ceil(margin_xy / sp[0])), int(np.ceil(margin_xy / sp[1])), int(np.ceil(margin_z / sp[2]))]
    x0, y0, z0 = int(max(lo[2] - m_[0], 0)), int(max(lo[1] - m_[1], 0)), int(max(lo[0] - m_[2], 0)); x1, y1, z1 = int(min(hi[2] + m_[0] + 1, sz[0])), int(min(hi[1] + m_[1] + 1, sz[1])), int(min(hi[0] + m_[2] + 1, sz[2]))
    tmpl = sitk.Cast(sitk.RegionOfInterest(img, [x1 - x0, y1 - y0, z1 - z0], [x0, y0, z0]), sitk.sitkFloat32)
    dist = distance_transform_edt(~mask[z0:z1, y0:y1, x0:x1], sampling=(sp[2], sp[1], sp[0])); mm = sitk.GetImageFromArray((dist <= dil_mm).astype(np.uint8)); mm.CopyInformation(tmpl)
    c_ref = np.array(FL.stats(mask, img)["centroid_xyz_mm"]); out = dict(reference_phase=ref, centroid_reference_mm=c_ref.tolist(), roi_voxels=[x1 - x0, y1 - y0, z1 - z0], metric_mask_voxels=int((dist <= dil_mm).sum()), phases={})
    for p in ph:
        if p == ref: out["phases"][p] = dict(displacement_mm=[0.0, 0.0, 0.0], correlation=None, stop=None); continue
        mov = sitk.Cast(sess["phases"][p]["_tumor_mask"][1], sitk.sitkFloat32); R = sitk.ImageRegistrationMethod(); R.SetMetricAsCorrelation(); R.SetMetricFixedMask(mm); R.SetInterpolator(sitk.sitkLinear)
        R.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=0.01, numberOfIterations=120, relaxationFactor=0.5, gradientMagnitudeTolerance=1e-7); R.SetOptimizerScalesFromPhysicalShift()
        R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn(); R.SetInitialTransform(sitk.TranslationTransform(3), inPlace=False)
        tr = R.Execute(tmpl, mov); t = tr.GetParameters(); out["phases"][p] = dict(displacement_mm=[round(float(v), 3) for v in t], correlation=round(float(R.GetMetricValue()), 4), stop=R.GetOptimizerStopConditionDescription()[:60])
    D = np.array([out["phases"][p]["displacement_mm"] for p in ph]); out["range_xyz_mm"] = [round(float(v), 2) for v in np.ptp(D, axis=0)]; out["max_pair_distance_mm"] = round(float(max(np.linalg.norm(a - b) for a in D for b in D)), 2)
    cl = {p: sess["phases"][p]["rois"].get("Tumor") for p in ph}; out["clinic_centroid_by_phase"] = {p: cl[p]["centroid_xyz_mm"] for p in ph if cl[p]}; out["error"] = None
    return out, sess


def one(args):
    sd, out_dir = args; sd = sd.replace("\\", "/"); pid, sid = sd.rstrip("/").split("/")[-2:]; f = f"{out_dir}/{pid}_{sid[-8:]}.json"
    if os.path.exists(f): return pid, sid, None, 0.0
    t0 = time.time()
    for attempt in range(12):                                   # a failed memory allocation (shared machine) is retried after a wait, not recorded as the result of the session
        try: r, _ = track_session(sd); break
        except (MemoryError, RuntimeError) as e:
            r = dict(error=f"{type(e).__name__}: {e}")
            if not isinstance(e, MemoryError) and "llocate" not in str(e): break
            time.sleep(20 * (attempt + 1))
        except Exception as e: r = dict(error=f"{type(e).__name__}: {e}"); break
    r["session_dir"] = sd; json.dump(r, open(f, "w"), indent=1); return pid, sid, r, time.time() - t0


if __name__ == "__main__":
    root = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 1; out_dir = sys.argv[3] if len(sys.argv) > 3 else "results/tumor_track_4dlung"; only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
    os.makedirs(out_dir, exist_ok=True); ses = [s for s in sorted(glob.glob(os.path.join(root, "*", "*"))) if os.path.isdir(s) and (only is None or os.path.basename(os.path.dirname(s)).split("_")[0] in only)]
    print(len(ses), "sessions", flush=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(w) as ex:
        for pid, sid, r, sec in ex.map(one, [(s, out_dir) for s in ses]):
            print(pid, sid[-8:], "kept" if r is None else (r["error"] or f"range {r['range_xyz_mm']} maxpair {r['max_pair_distance_mm']}"), f"{sec:.0f}s", flush=True)
