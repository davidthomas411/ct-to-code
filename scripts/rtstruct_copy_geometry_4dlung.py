"""How alike are the tumor contours of the 10 phases in the sessions whose contours were copied (scripts/rtstruct_provenance_4dlung.py)?

Usage: python -I scripts/rtstruct_copy_geometry_4dlung.py ROOT [ROOT ...] -- KEY [KEY ...]       KEY = <patient number>_<last 8 characters of the study uid>; writes results/rtstruct_copy_geometry_4dlung.json
Each tumor contour is reduced to its slices (z in mm, sorted); per slice the polygon area (shoelace, mm2) and centroid (mm) are computed. For each phase against phase 0: the largest difference of the slice z positions, of the slice areas and of the slice centroids (mm),
with the number of slices of each, so that a contour that is the same polygon with its points listed in another order or starting at another vertex counts as the same.
"""
import sys, os, re, glob, json, numpy as np, pydicom
from concurrent.futures import ThreadPoolExecutor

a = sys.argv[1:]; i = a.index("--"); roots = a[:i]; keys = set(a[i + 1:])


def poly(c):
    P = np.array(c.ContourData, float).reshape(-1, 3); x, y = P[:, 0], P[:, 1]; x2, y2 = np.roll(x, -1), np.roll(y, -1); cr = x * y2 - x2 * y; A = cr.sum() / 2.0
    cx = ((x + x2) * cr).sum() / (6 * A) if A else x.mean(); cy = ((y + y2) * cr).sum() / (6 * A) if A else y.mean(); return round(float(P[:, 2].mean()), 3), abs(float(A)), (float(cx), float(cy))


def read(f):
    d = pydicom.dcmread(f); m = re.search(r"([0-9.]+)%", str(d.get("SeriesDescription", ""))); names = {int(r.ROINumber): str(r.ROIName) for r in d.StructureSetROISequence}
    for rc in d.ROIContourSequence:
        if names.get(int(rc.ReferencedROINumber), "").startswith("Tumor"): return int(float(m.group(1))), sorted(poly(c) for c in rc.ContourSequence)


out = {}
for root in roots:
    for sd in sorted(glob.glob(os.path.join(root, "*", "*"))):
        k = f"{os.path.basename(os.path.dirname(sd)).split('_')[0]}_{os.path.basename(sd)[-8:]}"
        if k not in keys: continue
        with ThreadPoolExecutor(8) as ex: rows = dict(x for x in ex.map(read, sorted(glob.glob(os.path.join(sd, "RTSTRUCT_*", "*.dcm")))) if x)
        base = rows[0]; res = {}
        for ph, sl in sorted(rows.items()):
            if ph == 0: continue
            if len(sl) != len(base): res[ph] = dict(slices=len(sl), slices_phase0=len(base), same_slices=False); continue
            res[ph] = dict(slices=len(sl), same_slices=True, max_dz_mm=round(max(abs(a[0] - b[0]) for a, b in zip(sl, base)), 3), max_area_diff_mm2=round(max(abs(a[1] - b[1]) for a, b in zip(sl, base)), 3), max_area_diff_percent=round(max(100 * abs(a[1] - b[1]) / max(b[1], 1e-9) for a, b in zip(sl, base)), 3),
                           max_centroid_diff_mm=round(max(float(np.hypot(a[2][0] - b[2][0], a[2][1] - b[2][1])) for a, b in zip(sl, base)), 3))
        out[k] = res; w = [r for r in res.values() if r.get("same_slices")]
        print(k, "phases against phase 0: same slice count", len(w), "of", len(res), "| max over phases: dz", max((r["max_dz_mm"] for r in w), default=None), "mm, area", max((r["max_area_diff_mm2"] for r in w), default=None), "mm2 (", max((r["max_area_diff_percent"] for r in w), default=None), "%), centroid", max((r["max_centroid_diff_mm"] for r in w), default=None), "mm", flush=True)
os.makedirs("results", exist_ok=True); json.dump(out, open("results/rtstruct_copy_geometry_4dlung.json", "w"), indent=1)
