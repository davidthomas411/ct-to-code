"""Manifest for batch_phantom.py from the 4D-Lung baseline sessions: one series per session, the phase closest to end-exhale (50 percent).

Usage: python scripts/fourdlung_manifest.py BASELINE_DIR out.csv [PHASE]
"""
import sys, os, re, csv, glob, pydicom
root, out = sys.argv[1], sys.argv[2]; want = float(sys.argv[3]) if len(sys.argv) > 3 else 50.0; rows = []
for pdir in sorted(glob.glob(os.path.join(root, "*"))):
    best = None
    for sd in glob.glob(os.path.join(pdir, "*", "CT_*")):
        f = sorted(glob.glob(os.path.join(sd, "*.dcm")))
        if not f: continue
        d = str(pydicom.dcmread(f[0], stop_before_pixels=True).get("SeriesDescription", "")); m = re.search(r"([0-9.]+)%", d)
        if m and (best is None or abs(float(m.group(1)) - want) < abs(best[0] - want)): best = (float(m.group(1)), sd, d)
    if best: rows.append(dict(id=os.path.basename(pdir).split("_")[0], ct=best[1], seg="", phase=best[0], desc=best[2]))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["id", "ct", "seg", "phase", "desc"]); w.writeheader(); w.writerows(rows)
print(len(rows), "scans;", sorted({r["phase"] for r in rows}))
