"""The same per-phase skin and volume measurements as skin_volume_extract.py, for the TCIA 4D-Lung baseline sessions (20 patients x 10 phases).

Usage: python scripts/skin_volume_extract_4dlung.py BASELINE_DIR [workers]      writes results/skin_volume_4dlung/feat_<patient>_<k>.npz; an existing file is kept
The 4D-Lung scans cover the body from the neck to well below the diaphragm (about 430 mm), so the abdominal wall is inside the scan, which the DIR-Lab 4DCT scans do not allow.
k = phase percent / 10 (0 to 9) from the series description ('Gated, 40.0%A'); the reference phase of the analysis is the phase of smallest lung volume, not an assumed 50 percent.
Arrays are put in the DIR-Lab convention: (z, y, x), slice 0 superior (the DICOM array is flipped in z), row 0 anterior, higher x = patient left (checked from the direction cosines).
"""
import sys, os, re, glob, time, numpy as np, SimpleITK as sitk
sys.path.insert(0, os.path.dirname(__file__))
import dirlab4d_native as D
from skin_volume_extract import crossing, base_from_runs
import fourdlung as FL

OUT = "results/skin_volume_4dlung"


def series_list(pdir):
    """(phase percent, series folder, description) of each CT series of a session, from the header of one file per series (no pixel data read)."""
    import pydicom
    out = []
    for sd in glob.glob(os.path.join(pdir, "*", "CT_*")):
        f = sorted(glob.glob(os.path.join(sd, "*.dcm")))
        if not f: continue
        desc = str(pydicom.dcmread(f[0], stop_before_pixels=True).get("SeriesDescription", "")); m = re.search(r"([0-9.]+)%", desc)
        if m: out.append((float(m.group(1)), sd, desc))
    return sorted(out)


def to_dirlab(im):
    im = sitk.DICOMOrient(im, "LPS"); a = sitk.GetArrayFromImage(im).astype(np.float32); sp = np.array(im.GetSpacing()[::-1], float)     # (dz, dy, dx)
    d = np.array(im.GetDirection()).reshape(3, 3); assert np.allclose(d, np.eye(3), atol=1e-3), d
    return np.clip(a[::-1], -1024.0, 3000.0), sp                                                                                         # slice 0 superior


def job(args):
    pid, k, sd = args; f = f"{OUT}/feat_{pid}_{k}.npz"
    if os.path.exists(f): return pid, k, 0.0
    t0 = time.time(); im, uid, desc, pct = FL.read_series(sd); ct, sp = to_dirlab(im); b, L, R = D.segment_body_and_lungs(ct, sp); lung = L | R; vox = float(np.prod(sp)) / 1e3
    ha = crossing(ct, b, True) * sp[1]; hp = crossing(ct, b, False) * sp[1]
    zb, run_len = base_from_runs(lung, sp[0])
    zz = np.nonzero(lung.any((1, 2)))[0]; cen = np.argwhere(lung).mean(0) * sp; bx = np.nonzero(b.any((0, 1)))[0]
    np.savez_compressed(f, hy_ant=ha.astype(np.float32), hy_post=hp.astype(np.float32), zb=zb, run_len=run_len, sp=sp, vol_lung_L=float(L.sum() * vox), vol_lung_R=float(R.sum() * vox), vol_body=float(b.sum() * vox),
                        lung_centroid=cen, lung_z=np.array([zz.min() * sp[0], zz.max() * sp[0]]), shape=np.array(ct.shape), body_x=np.array([bx.min() * sp[2], bx.max() * sp[2]]), phase_percent=pct, desc=desc)
    return pid, k, time.time() - t0


if __name__ == "__main__":
    root = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 2; os.makedirs(OUT, exist_ok=True); jobs = []
    for pdir in sorted(glob.glob(os.path.join(root, "*"))):
        pid = os.path.basename(pdir).split("_")[0]; S = series_list(pdir); ks = [int(round(s[0] / 10.0)) for s in S]
        if len(S) != 10 or sorted(ks) != list(range(10)): print("skip", pid, "series", len(S), ks, flush=True); continue
        jobs += [(pid, k, s[1]) for k, s in zip(ks, S)]
    print(len(jobs), "phase scans", flush=True); from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(w) as ex:
        for pid, k, dt in ex.map(job, jobs):
            n += 1; print(f"patient {pid} phase {k} {dt:.0f} s ({n}/{len(jobs)}, {time.time() - t0:.0f} s)", flush=True)
