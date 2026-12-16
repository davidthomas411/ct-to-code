"""Readers for TCIA 4D-Lung 4DCT sessions (downloaded with fourdlung_fetch.py): phase images, per-phase RTSTRUCT contours, and tumor motion.

Usage: python scripts/fourdlung.py SESSION_DIR [out.json]        SESSION_DIR holds CT_<series uid>/ and RTSTRUCT_<series uid>/ folders (one 4DCT session)
Each of the 10 phase series is read with SimpleITK (HU, physical LPS coordinates in mm; x to patient left, y posterior, z superior). Each RTSTRUCT is matched to its CT series through the referenced series UID;
a structure's contours (closed planar polygons, patient coordinates) are rasterized onto that series' grid slice by slice, even-odd rule, a contour belonging to the slice whose position is within half a slice thickness.
Per phase and structure: centroid (mm, patient coordinates) and volume (mL). Tumor motion: peak-to-peak range of the centroid over the 10 phases per axis (x LR, y AP, z SI) and the largest distance between any two phase centroids;
the union of the phase masks (ITV from the contours) is reported as a volume. Fiducial markers (MarkerA to D) and the lungs are reported the same way.
Phase = percent of the breathing cycle from the series description ('Gated, 40.0%A'); the ROI suffix (_c40) is checked against it.
"""
import sys, os, re, json, glob, numpy as np, SimpleITK as sitk, pydicom
from skimage.draw import polygon

STRUCTS = ["Tumor", "LN", "LN2", "MarkerA", "MarkerB", "MarkerC", "MarkerD", "RLung", "LLung"]


def read_series(d):
    rd = sitk.ImageSeriesReader(); ids = rd.GetGDCMSeriesIDs(d)
    if len(ids) != 1: raise ValueError(f"{d}: {len(ids)} series in one folder")
    rd.SetFileNames(rd.GetGDCMSeriesFileNames(d, ids[0])); rd.MetaDataDictionaryArrayUpdateOn(); rd.LoadPrivateTagsOn(); im = rd.Execute()
    desc = rd.GetMetaData(0, "0008|103e").strip() if rd.HasMetaDataKey(0, "0008|103e") else ""; uid = rd.GetMetaData(0, "0020|000e").strip()
    m = re.search(r"([0-9.]+)%", desc); return im, uid, desc, (float(m.group(1)) if m else None)


def rasterize(ds, roi_number, img):
    """Binary mask (z, y, x) of one ROI on the grid of `img`."""
    arr_shape = sitk.GetArrayViewFromImage(img).shape; mask = np.zeros(arr_shape, bool); thick = img.GetSpacing()[2]
    cs = [c for r in ds.ROIContourSequence if int(r.ReferencedROINumber) == roi_number for c in getattr(r, "ContourSequence", [])]
    for c in cs:
        P = np.array(c.ContourData, float).reshape(-1, 3)
        idx = np.array([img.TransformPhysicalPointToContinuousIndex(tuple(p)) for p in P]); k = int(round(idx[:, 2].mean()))
        if k < 0 or k >= arr_shape[0] or abs(idx[:, 2].mean() - k) * thick > 0.5 * thick + 1e-6: continue
        rr, cc = polygon(idx[:, 1], idx[:, 0], arr_shape[1:]); layer = np.zeros(arr_shape[1:], bool); layer[rr, cc] = True; mask[k] ^= layer      # even-odd: a nested contour is a hole
    return mask


def stats(mask, img):
    if not mask.any(): return None
    sp = img.GetSpacing(); idx = np.argwhere(mask); cen = [img.TransformContinuousIndexToPhysicalPoint((float(i[2]), float(i[1]), float(i[0]))) for i in [idx.mean(0)]][0]
    return dict(centroid_xyz_mm=[round(float(v), 2) for v in cen], volume_ml=round(float(mask.sum() * np.prod(sp) / 1000), 3), slices=int(mask.any((1, 2)).sum()))


def load_session(sdir):
    cts = {}
    for d in sorted(glob.glob(os.path.join(sdir, "CT_*"))):
        im, uid, desc, pct = read_series(d); cts[uid] = dict(img=im, desc=desc, phase=pct, dir=d)
    out = dict(phases={}, warnings=[])
    for d in sorted(glob.glob(os.path.join(sdir, "RTSTRUCT_*"))):
        f = glob.glob(os.path.join(d, "*.dcm"))[0]; ds = pydicom.dcmread(f); names = {int(r.ROINumber): r.ROIName for r in ds.StructureSetROISequence}
        ref = [s.SeriesInstanceUID for fr in ds.ReferencedFrameOfReferenceSequence for st in fr.RTReferencedStudySequence for s in st.RTReferencedSeriesSequence]
        ref = [u for u in ref if u in cts]
        if len(ref) != 1: out["warnings"].append(f"{os.path.basename(d)}: {len(ref)} matching CT series"); continue
        ct = cts[ref[0]]; sfx = {re.search(r"_c(\d+)$", n).group(1) for n in names.values() if re.search(r"_c(\d+)$", n)}
        if ct["phase"] is not None and sfx and {int(x) for x in sfx} != {int(round(ct["phase"]))}: out["warnings"].append(f"phase mismatch: series {ct['phase']} against ROI suffixes {sorted(sfx)}")
        rec = dict(series_description=ct["desc"], rois={})
        for num, n in names.items():
            base = re.sub(r"_c\d+$", "", n)
            if base in STRUCTS: rec["rois"][base] = stats(rasterize(ds, num, ct["img"]), ct["img"]); rec.setdefault("_masks", {})[base] = None
        rec.pop("_masks", None)
        if "Tumor" in names.values() or any(re.sub(r"_c\d+$", "", n) == "Tumor" for n in names.values()):
            num = [k for k, n in names.items() if re.sub(r"_c\d+$", "", n) == "Tumor"][0]; tm = rasterize(ds, num, ct["img"]); rec["_tumor_mask"] = (tm, ct["img"])
        out["phases"][int(round(ct["phase"]))] = rec
    return out


def summarize(sess):
    ph = sorted(sess["phases"]); res = dict(phases=ph, warnings=sess["warnings"])
    for name in STRUCTS:
        c = [(p, sess["phases"][p]["rois"].get(name)) for p in ph]; c = [(p, s) for p, s in c if s]
        if not c: continue
        X = np.array([s["centroid_xyz_mm"] for _, s in c]); v = [s["volume_ml"] for _, s in c]
        res[name] = dict(phases_present=len(c), range_xyz_mm=[round(float(x), 2) for x in np.ptp(X, axis=0)], max_pair_distance_mm=round(float(max(np.linalg.norm(a - b) for a in X for b in X)), 2), volume_ml_min=round(min(v), 2), volume_ml_max=round(max(v), 2),
                         centroid_by_phase={p: s["centroid_xyz_mm"] for p, s in c}, volume_by_phase={p: s["volume_ml"] for p, s in c})
    # ITV from the contours: union of the phase tumor masks on a common grid (the first phase's grid; others resampled by nearest neighbor)
    ref = None; union = None
    for p in ph:
        t = sess["phases"][p].get("_tumor_mask")
        if t is None: continue
        m, img = t; mi = sitk.GetImageFromArray(m.astype(np.uint8)); mi.CopyInformation(img)
        if ref is None: ref = mi; union = np.zeros(sitk.GetArrayViewFromImage(mi).shape, bool)
        union |= sitk.GetArrayFromImage(sitk.Resample(mi, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0
    if union is not None: res["ITV_from_contours_ml"] = round(float(union.sum() * np.prod(ref.GetSpacing()) / 1000), 2)
    return res


if __name__ == "__main__":
    s = load_session(sys.argv[1]); r = summarize(s); out = sys.argv[2] if len(sys.argv) > 2 else None
    print(json.dumps({k: (v if k in ("phases", "warnings", "ITV_from_contours_ml") else {kk: vv for kk, vv in v.items() if kk not in ("centroid_by_phase", "volume_by_phase")}) for k, v in r.items()}, indent=1))
    if out: json.dump(r, open(out, "w"), indent=1)
