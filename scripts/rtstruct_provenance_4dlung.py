"""What the RTSTRUCT files of the TCIA 4D-Lung 4DCT sessions say about how the tumor contours of the 10 phases were made.

Usage: python -I scripts/rtstruct_provenance_4dlung.py ROOT [ROOT ...]        ROOT/<patient>_<id>/<study>/RTSTRUCT_*/*.dcm        writes results/rtstruct_provenance_4dlung.json
Per session (the 10 RTSTRUCT files, one per phase; the phase is taken from the series description 'Gated, 40.0%A'): the structures present in each file (names without the phase suffix), the tumor contour per phase as a hash of its contour
data (patient coordinates as stored), the number of contour slices and points, whether the tumor contour data are identical on all phases (the hash is the same), how many distinct tumor contours there are among the 10 phases, the structure set
and instance creation dates and times (how many distinct times among the 10 files), the generation algorithm and the manufacturer and software fields. Header fields and contour coordinates only; the images are not read.
"""
import sys, os, re, glob, json, hashlib, pydicom, numpy as np
from concurrent.futures import ThreadPoolExecutor


def read_one(f):
    d = pydicom.dcmread(f); desc = str(d.get("SeriesDescription", "")); m = re.search(r"([0-9.]+)%", desc); names = {int(r.ROINumber): str(r.ROIName) for r in d.StructureSetROISequence}; algo = sorted({str(r.get("ROIGenerationAlgorithm", "")) for r in d.StructureSetROISequence})
    per = {}; pts = None
    for rc in d.ROIContourSequence:
        n = names.get(int(rc.ReferencedROINumber), "?"); base = re.sub(r"_c\d+$", "", n); cs = list(getattr(rc, "ContourSequence", [])); h = hashlib.md5(); npts = 0
        for c in cs: h.update(",".join(str(v) for v in c.ContourData).encode()); npts += int(c.NumberOfContourPoints)
        zs = sorted({round(float(c.ContourData[2]), 3) for c in cs}); per[base] = dict(slices=len(cs), points=npts, md5=h.hexdigest(), z_first=zs[0] if zs else None, z_last=zs[-1] if zs else None)
        if base == "Tumor" and cs: pts = (np.concatenate([np.array(c.ContourData, float).reshape(-1, 3) for c in cs]), [int(c.NumberOfContourPoints) for c in cs])
    return dict(phase=(float(m.group(1)) if m else None), series_description=desc, structures=per, algorithm=algo, manufacturer=str(d.get("Manufacturer", "")), model=str(d.get("ManufacturerModelName", "")), software=[str(v) for v in d.get("SoftwareVersions", [])] if d.get("SoftwareVersions") else [],
                tumor_points=pts, structure_set_date=str(d.get("StructureSetDate", "")), structure_set_time=str(d.get("StructureSetTime", "")), instance_creation_date=str(d.get("InstanceCreationDate", "")), instance_creation_time=str(d.get("InstanceCreationTime", "")), file=f)


if __name__ == "__main__":
    roots = sys.argv[1:]; sess = []
    for root in roots:
        for sd in sorted(glob.glob(os.path.join(root, "*", "*"))):
            if os.path.isdir(sd): sess.append((root, sd))
    files = [(sd, f) for _, sd in sess for f in sorted(glob.glob(os.path.join(sd, "RTSTRUCT_*", "*.dcm")))]; print(len(sess), "sessions", len(files), "files", flush=True)
    with ThreadPoolExecutor(8) as ex: rd = list(ex.map(lambda x: read_one(x[1]), files))
    by = {}
    for (sd, f), r in zip(files, rd): by.setdefault(sd, []).append(r)
    out = {}
    for root, sd in sess:
        R = sorted(by.get(sd, []), key=lambda r: (-1 if r["phase"] is None else r["phase"])); pid_dir = os.path.basename(os.path.dirname(sd)); study = os.path.basename(sd); key = f"{pid_dir.split('_')[0]}_{study[-8:]}"
        tum = [r["structures"].get("Tumor") for r in R]; tm = [t for t in tum if t]; names = sorted({n for r in R for n in r["structures"]})
        T0 = next((r["tumor_points"] for r in R if r["tumor_points"] is not None), None); geo = []
        for r in R:                                                  # each phase's tumor contour against the first phase that has one: the same slices and points (a copy, possibly moved) or not
            tp = r["tumor_points"]
            if tp is None or T0 is None: geo.append(None); continue
            if tp[1] != T0[1]: geo.append(dict(same_structure=False)); continue
            dlt = tp[0] - T0[0]; sh = dlt.mean(0); geo.append(dict(same_structure=True, max_abs_difference_mm=round(float(np.abs(dlt).max()), 3), mean_shift_xyz_mm=[round(float(v), 3) for v in sh], max_abs_residual_after_shift_mm=round(float(np.abs(dlt - sh).max()), 3)))
        out[key] = dict(role=os.path.basename(root), tumor_contour_against_first_phase=geo, files=len(R), phases=[r["phase"] for r in R], structures_present_in_any_file=names, structures_in_all_files=sorted(set.intersection(*[set(r["structures"]) for r in R])) if R else [],
                        tumor_phases_with_contour=len(tm), tumor_contour_identical_on_all_phases=(len(tm) == len(R) and len({t["md5"] for t in tm}) == 1) if tm else None, tumor_distinct_contours=len({t["md5"] for t in tm}),
                        tumor_slices_by_phase=[t["slices"] if t else None for t in tum], tumor_points_by_phase=[t["points"] if t else None for t in tum], distinct_instance_creation_times=len({(r["instance_creation_date"], r["instance_creation_time"]) for r in R}),
                        distinct_structure_set_times=len({(r["structure_set_date"], r["structure_set_time"]) for r in R}), instance_creation=sorted({r["instance_creation_date"] + " " + r["instance_creation_time"] for r in R})[:3], algorithm=sorted({a for r in R for a in r["algorithm"]}),
                        manufacturer=sorted({r["manufacturer"] + " " + r["model"] + " " + "/".join(r["software"]) for r in R}))
    os.makedirs("results", exist_ok=True); json.dump(out, open("results/rtstruct_provenance_4dlung.json", "w"), indent=1); print("wrote results/rtstruct_provenance_4dlung.json", len(out), "sessions")
