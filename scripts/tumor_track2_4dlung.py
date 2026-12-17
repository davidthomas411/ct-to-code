"""Second tracker for the tumor of a TCIA 4D-Lung session: deformable (B-spline) registration of the cropped CTs, a different method from scripts/tumor_track_4dlung.py (translation of a tumor template).

Usage: python -I scripts/tumor_track2_4dlung.py [workers] [CONFIG] [KEYS]       reads results/tumor_roi_4dlung/*.npz (scripts/tumor_roi_4dlung.py); KEYS: optional comma-separated <patient number>_<last 8 characters of the study uid>
CONFIG a (default): one control point cell per 30 mm, 30 percent of the voxels of the metric mask; writes results/tumor_track2_4dlung/<patient dir>_<study8>.json
CONFIG b: one cell per 45 mm, 50 percent of the voxels (a second setting of the same method, to show how much the result depends on the settings); writes results/tumor_track2b_4dlung/.
CONFIG a0: as a, with phase 0 percent as the reference phase; writes results/tumor_track2_ref0_4dlung/.
Same layout as the first tracker's files, so scripts/repeat_prediction_4dlung.py can read either; an existing file is kept.
Method: the reference phase is the one of the first tracker (smallest total lung contour volume if the lungs are contoured, otherwise 50 percent). CT values are clipped to -1000 to 200 HU (bone and calcification do not drive the metric); both images are resampled
to 2 mm isotropic voxels for the registration (the scans have 3 mm slices). Fixed image: the reference CT in the bounding box of the clinic's tumor mask on the reference phase plus 30 mm on every side. Metric mask: the tumor mask dilated by 15 mm
(the first tracker uses 4 mm). Moving image: the CT of another phase. Transform: cubic B-spline over the fixed image (the control mesh is the same at all levels: the multi-level mesh refinement of ITK does not work with the LBFGSB optimizer),
3 image resolution levels (shrink 4, 2, 1; smoothing 2, 1, 0 mm), correlation metric, regular sampling of the mask voxels, LBFGSB optimizer, initialized with the identity (no input from the first tracker).
Displacement of the tumor in a phase = mean over the voxels of the reference tumor mask (at most about 4000 of them) of (transformed point - point), mm, patient LPS.
Per phase also: correlation in the tumor mask dilated by 4 mm after registration, on the original grid (the quantity the first tracker reports, negative = good); the smallest Jacobian determinant of the transform inside the tumor mask and
in the metric mask (at or below 0 = folded transform); the standard deviation of the displacement over the tumor voxels (how much the tumor itself is deformed); the stop condition.
"""
import sys, os, glob, json, time, numpy as np, SimpleITK as sitk
from scipy.ndimage import distance_transform_edt

ROI_DIR = "results/tumor_roi_4dlung"; CLIP = (-1000.0, 200.0); MARGIN_MM = 30.0; DIL_MM = 15.0; DIL_QC_MM = 4.0; ISO_MM = 2.0
CONFIGS = dict(a=dict(mesh_mm=30.0, sampling=0.3, out="results/tumor_track2_4dlung"), b=dict(mesh_mm=45.0, sampling=0.5, out="results/tumor_track2b_4dlung"), a0=dict(mesh_mm=30.0, sampling=0.3, ref=0, out="results/tumor_track2_ref0_4dlung"))


def image(z, p):
    im = sitk.GetImageFromArray(np.clip(z[f"ct{p}"].astype(np.float32), *CLIP)); im.SetOrigin(tuple(float(v) for v in z[f"origin{p}"])); im.SetSpacing(tuple(float(v) for v in z[f"spacing{p}"])); im.SetDirection(tuple(float(v) for v in z[f"direction{p}"])); return im


def iso(im):
    """Resample to isotropic voxels of ISO_MM (linear), same origin; the 3 mm slices of the scans become 2 mm."""
    size = [int(round(n * sp / ISO_MM)) for n, sp in zip(im.GetSize(), im.GetSpacing())]
    return sitk.Resample(im, size, sitk.Transform(), sitk.sitkLinear, im.GetOrigin(), [ISO_MM] * 3, im.GetDirection(), -1000.0)


def track2(key_base, cfg):
    z = np.load(f"{ROI_DIR}/{key_base}.npz"); meta = json.load(open(f"{ROI_DIR}/{key_base}.json")); ph = meta["phases"]; ref = cfg.get("ref", meta["reference_phase"])
    F = image(z, ref); mask = z[f"mask{ref}"].astype(bool); sp = np.array(z[f"spacing{ref}"]); org = np.array(z[f"origin{ref}"]); idx = np.argwhere(mask); lo, hi = idx.min(0), idx.max(0)
    m_ = [int(np.ceil(MARGIN_MM / sp[0])), int(np.ceil(MARGIN_MM / sp[1])), int(np.ceil(MARGIN_MM / sp[2]))]; sz = F.GetSize()
    x0, y0, z0 = int(max(lo[2] - m_[0], 0)), int(max(lo[1] - m_[1], 0)), int(max(lo[0] - m_[2], 0)); x1, y1, z1 = int(min(hi[2] + m_[0] + 1, sz[0])), int(min(hi[1] + m_[1] + 1, sz[1])), int(min(hi[0] + m_[2] + 1, sz[2]))
    Fr0 = sitk.RegionOfInterest(F, [x1 - x0, y1 - y0, z1 - z0], [x0, y0, z0]); mroi = mask[z0:z1, y0:y1, x0:x1]; dist = distance_transform_edt(~mroi, sampling=(sp[2], sp[1], sp[0]))
    mm0 = sitk.GetImageFromArray((dist <= DIL_MM).astype(np.uint8)); mm0.CopyInformation(Fr0); Fr = iso(Fr0); mm = sitk.Resample(mm0, Fr, sitk.Transform(), sitk.sitkNearestNeighbor, 0); qc = (dist <= DIL_QC_MM); band = (dist <= DIL_MM)
    pts = idx[:: max(1, len(idx) // 4000)]; P = [tuple(float(v) for v in (org[0] + sp[0] * i[2], org[1] + sp[1] * i[1], org[2] + sp[2] * i[0])) for i in pts]        # voxels of the reference tumor mask, physical points
    ext = np.array(Fr0.GetSize()) * np.array(Fr0.GetSpacing()); mesh = [max(2, int(round(e / cfg["mesh_mm"]))) for e in ext]; cen = (idx.mean(0)[::-1] * sp + org)
    out = dict(reference_phase=ref, centroid_reference_mm=[round(float(v), 2) for v in cen], roi_voxels=list(Fr0.GetSize()), registration_voxels=list(Fr.GetSize()), metric_mask_voxels=int(band.sum()), initial_mesh=mesh, settings=cfg, phases={},
               method="B-spline deformable registration of the cropped CT (scripts/tumor_track2_4dlung.py)")
    for p in ph:
        if p == ref: out["phases"][p] = dict(displacement_mm=[0.0, 0.0, 0.0], correlation=None, stop=None); continue
        M0 = image(z, p); M = iso(M0); tx = sitk.BSplineTransformInitializer(Fr, mesh, order=3); R = sitk.ImageRegistrationMethod(); R.SetMetricAsCorrelation(); R.SetMetricFixedMask(mm); R.SetMetricSamplingStrategy(R.REGULAR)
        R.SetMetricSamplingPercentagePerLevel([cfg["sampling"]] * 3); R.SetInterpolator(sitk.sitkLinear); R.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-6, numberOfIterations=100, maximumNumberOfCorrections=5, maximumNumberOfFunctionEvaluations=1000, costFunctionConvergenceFactor=1e7)
        R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn(); R.SetInitialTransformAsBSpline(tx, inPlace=True)
        t0 = time.time(); R.Execute(Fr, M); secs = time.time() - t0
        D = np.array([np.array(tx.TransformPoint(q)) - np.array(q) for q in P]); d = D.mean(0)
        res = sitk.GetArrayFromImage(sitk.Resample(M0, Fr0, tx, sitk.sitkLinear, -1000.0)); fa = sitk.GetArrayFromImage(Fr0); corr = float(np.corrcoef(fa[qc], res[qc])[0, 1])
        disp = sitk.TransformToDisplacementField(tx, sitk.sitkVectorFloat64, Fr0.GetSize(), Fr0.GetOrigin(), Fr0.GetSpacing(), Fr0.GetDirection()); jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(disp))
        out["phases"][p] = dict(displacement_mm=[round(float(v), 3) for v in d], correlation=round(-corr, 4), stop=R.GetOptimizerStopConditionDescription()[:60], displacement_sd_over_tumor_mm=[round(float(v), 3) for v in D.std(0)],
                                jacobian_min_in_tumor=round(float(jac[mroi].min()), 3), jacobian_min_in_metric_mask=round(float(jac[band].min()), 3), seconds=round(secs, 1))
    A = np.array([out["phases"][p]["displacement_mm"] for p in ph]); out["range_xyz_mm"] = [round(float(v), 2) for v in np.ptp(A, axis=0)]; out["max_pair_distance_mm"] = round(float(max(np.linalg.norm(a - b) for a in A for b in A)), 2); out["error"] = None
    return out


def one(args):
    key_base, cfg_name = args; cfg = CONFIGS[cfg_name]; f = f"{cfg['out']}/{key_base}.json"
    if os.path.exists(f): return key_base, None, 0.0
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3); t0 = time.time()
    try: r = track2(key_base, cfg)
    except Exception as e: r = dict(error=f"{type(e).__name__}: {e}")
    r["session_dir"] = key_base; json.dump(r, open(f, "w"), indent=1); return key_base, r, time.time() - t0


if __name__ == "__main__":
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 1; cn = sys.argv[2] if len(sys.argv) > 2 else "a"; only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    os.makedirs(CONFIGS[cn]["out"], exist_ok=True); bases = []
    for f in sorted(glob.glob(f"{ROI_DIR}/*.json")):
        b = os.path.basename(f)[:-5]; k = b.split("_")[0] + "_" + b.split("_")[-1]
        if json.load(open(f)).get("error") is None and os.path.exists(f[:-5] + ".npz") and (only is None or k in only): bases.append(b)
    print(len(bases), "sessions, config", cn, flush=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(w) as ex:
        for b, r, sec in ex.map(one, [(b, cn) for b in bases]):
            print(b, "kept" if r is None else (r["error"] or f"range {r['range_xyz_mm']} maxpair {r['max_pair_distance_mm']}"), f"{sec:.0f}s", flush=True)
