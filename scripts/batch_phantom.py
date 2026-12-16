#!/usr/bin/env python
"""Batch runner: many chest CT scans -> one fixed-length program description each (the blocks of program_features.py). Resumable; leave it running.

Steps
  1. python scripts/batch_phantom.py --discover ROOT --manifest scans.csv     list scans under ROOT (NIfTI files, DICOM series folders, or the TotalSegmentator dataset layout)
  2. python scripts/batch_phantom.py --manifest scans.csv --out runs/a --workers 6 [--limit 100 --shuffle 1]
  3. python scripts/batch_phantom.py --out runs/a --summary                     counts, failure reasons, timings -> runs/a/summary.csv

Manifest columns: id, ct, seg. `ct` is a NIfTI file or a DICOM series folder. `seg` (optional) is a folder of TotalSegmentator masks (one nii.gz per structure) on the same grid as `ct`; when it is empty
TotalSegmentator is run on the GPU (command in $TOTALSEGMENTATOR, default `TotalSegmentator`).

Per scan (all under OUT/scans/<id>/): read and orient the CT (HU, slice 0 inferior, origin 0), write the native CT and the 1.5 x 1.5 x 2 mm working grid, get the masks, then run the stages of the single-scan
pipeline in a private folder laid out like dibh-itv: vessel filter, vessel tree, skeleton program (ribs, vertebrae), other bones, HU classes; then the fixed-length features -> features.npz.
status.json records state (done, failed, excluded), the stage that failed and why, seconds per stage, scan geometry, and the fraction of missing numbers. The CT, masks and filter cache are deleted after
the features are written unless --keep-work is given. Rerunning skips scans that are done; --retry-failed repeats failed ones. Nothing here uses DIR-Lab data.
"""
import argparse, csv, glob, gzip, json, logging, multiprocessing as mp, os, random, shutil, subprocess, sys, time, traceback
import numpy as np
import SimpleITK as sitk
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__)); CASE = 99          # stages need an integer case number; each scan has its own private root, so a constant is fine
WORK_SP = (1.5, 1.5, 2.0)                                              # sitk order (x, y, z), mm
NEED_LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
log = logging.getLogger("batch")


# ------------------------------------------------------------------ discovery and manifest
def discover(root):
    rows = []
    for d, dirs, files in os.walk(root):
        dirs.sort(); low = [f.lower() for f in files]
        if os.path.basename(d) in ("segmentations", "seg", "labels"): dirs[:] = []; continue
        if "ct.nii.gz" in low:                                                         # TotalSegmentator dataset: sNNNN/ct.nii.gz + sNNNN/segmentations/
            sg = os.path.join(d, "segmentations"); rows.append(dict(id=os.path.basename(d), ct=os.path.join(d, "ct.nii.gz"), seg=sg if os.path.isdir(sg) else "")); dirs[:] = []; continue
        if sum(f.endswith(".dcm") for f in low) >= 40:
            rows.append(dict(id=os.path.relpath(d, root).replace(os.sep, "_"), ct=d, seg="")); continue
        for f in files:
            if f.lower().endswith((".nii.gz", ".nii")) and not any(k in f.lower() for k in ("seg", "mask", "label")):
                rows.append(dict(id=f.split(".")[0], ct=os.path.join(d, f), seg=""))
    return rows


def write_manifest(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "ct", "seg"]); w.writeheader(); [w.writerow(r) for r in rows]


def read_manifest(path):
    rows = list(csv.DictReader(open(path))); seen = set()
    for r in rows:
        r["seg"] = r.get("seg") or ""
        if r["id"] in seen: raise SystemExit(f"duplicate id {r['id']} in {path}")
        seen.add(r["id"])
    return rows


# ------------------------------------------------------------------ image preparation
def read_ct(path):
    if os.path.isdir(path):
        rd = sitk.ImageSeriesReader(); ids = rd.GetGDCMSeriesIDs(path); best = max(ids, key=lambda i: len(rd.GetGDCMSeriesFileNames(path, i))); rd.SetFileNames(rd.GetGDCMSeriesFileNames(path, best)); im = rd.Execute()
    else: im = sitk.ReadImage(path)
    if im.GetDimension() == 4: raise ValueError("4D image")
    return im


def canon(im):
    """LPS axes (x to patient left, y to posterior, z to superior: slice 0 inferior), origin 0, identity direction."""
    im = sitk.DICOMOrient(im, "LPS"); im.SetOrigin((0.0, 0.0, 0.0)); im.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1)); return im


def prep(row, root, max_slice):
    im = canon(read_ct(row["ct"])); sp = im.GetSpacing(); a = sitk.GetArrayViewFromImage(im); geo = dict(shape_zyx=list(a.shape), spacing_xyz=[round(s, 3) for s in sp], extent_z_mm=round(a.shape[0] * sp[2], 1))
    if sp[2] > max_slice: raise ValueError(f"slice spacing {sp[2]:.2f} mm above {max_slice} mm")
    if geo["extent_z_mm"] < 200: raise ValueError(f"z extent {geo['extent_z_mm']} mm is too short for a chest")
    sub = a[::4, ::4, ::4]; air = float((sub < -500).mean())
    if air < 0.05 or float(sub.min()) > -500: raise ValueError(f"values do not look like HU (fraction below -500: {air:.3f}, min {float(sub.min()):.0f})")
    im = sitk.Cast(sitk.Clamp(im, sitk.sitkFloat32, -1024, 3000), sitk.sitkInt16); os.makedirs(f"{root}/data/native", exist_ok=True); os.makedirs(f"{root}/data/copd_ds", exist_ok=True)
    sitk.WriteImage(im, f"{root}/data/native/copd{CASE}_exp.nii.gz")
    sm = sitk.SmoothingRecursiveGaussian(sitk.Cast(im, sitk.sitkFloat32), [0.4 * w if w > s else 1e-3 for w, s in zip(WORK_SP, sp)])      # blur only the axes that are coarsened
    size = [int(np.ceil(n * s / w)) for n, s, w in zip(im.GetSize(), sp, WORK_SP)]
    wk = sitk.Resample(sm, size, sitk.Transform(), sitk.sitkLinear, (0, 0, 0), WORK_SP, (1, 0, 0, 0, 1, 0, 0, 0, 1), -1024.0, sitk.sitkFloat32)
    sitk.WriteImage(wk, f"{root}/data/copd_ds/copd_{CASE}_exp.nii.gz"); geo["working_shape_zyx"] = list(sitk.GetArrayViewFromImage(wk).shape); return wk, geo


def import_masks(seg_in, seg_out, wk):
    os.makedirs(seg_out, exist_ok=True); n = 0
    for f in sorted(os.listdir(seg_in)):
        if not f.endswith(".nii.gz"): continue
        m = canon(sitk.ReadImage(os.path.join(seg_in, f))); m = sitk.Resample(sitk.Cast(m, sitk.sitkUInt8), wk, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        if sitk.GetArrayViewFromImage(m).any(): sitk.WriteImage(m, os.path.join(seg_out, f)); n += 1
    return n


# ------------------------------------------------------------------ stages
def run(cmd, env, logf, timeout):
    t = time.time()
    with open(logf, "a") as lf:
        lf.write(f"\n$ {' '.join(cmd)}\n"); lf.flush(); p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
    return p.returncode, time.time() - t


def tail(path, n=3):
    try: return " | ".join(open(path, errors="replace").read().strip().splitlines()[-n:])[-400:]
    except OSError: return ""


def process(row, a, gpu_sem):
    sid = row["id"]; d = os.path.join(a.out, "scans", sid); st_path = os.path.join(d, "status.json"); os.makedirs(d, exist_ok=True)
    if os.path.exists(st_path):
        old = json.load(open(st_path))
        if old.get("state") in ("done", "excluded") or (old.get("state") == "failed" and not a.retry_failed): return old
    root = os.path.join(d, "work"); R = os.path.join(d, "R"); seg = f"{root}/seg_copd/copd_{CASE}_exp"; os.makedirs(R, exist_ok=True); lg = os.path.join(d, "log.txt")
    st = dict(id=sid, ct=row["ct"], state="running", stage="prep", seconds={}, started=time.strftime("%Y-%m-%d %H:%M:%S")); t_all = time.time()
    def save():
        with open(st_path + ".tmp", "w") as f: json.dump(st, f, indent=1)
        os.replace(st_path + ".tmp", st_path)
    save()
    env = dict(os.environ, DIBH_DIR=root, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads), WORKERS=str(a.bone_workers), PYTHONUNBUFFERED="1", EXP_ONLY="1")
    py = sys.executable; S = lambda n: os.path.join(HERE, n)
    stages = [("vessel_filter", [py, S("vesselness.py"), str(CASE), "exp", f"{R}/copd_{CASE}_exp_vessel.npz", str(a.vox)], f"{R}/copd_{CASE}_exp_vessel.npz"),
              ("vessel_tree", [py, S("native_tree.py"), f"{R}/copd_{CASE}_exp_vessel.npz", f"{R}/copd_{CASE}_exp_tree"], f"{R}/copd_{CASE}_exp_tree.py"),
              ("skeleton", [py, S("skeleton_program.py"), str(CASE), f"{R}/copd_{CASE}_skeleton"], f"{R}/copd_{CASE}_skeleton_exp.py"),
              ("bones", [py, S("bone_program.py"), str(CASE), "exp", f"{R}/copd_{CASE}_exp_bone"], f"{R}/copd_{CASE}_exp_bone.py"),
              ("hu_classes", [py, S("hu_classes.py"), str(CASE), "exp", f"{R}/copd_{CASE}_exp_hu_classes.json"], f"{R}/copd_{CASE}_exp_hu_classes.json")]
    try:
        try:
            if not os.path.exists(f"{root}/data/copd_ds/copd_{CASE}_exp.nii.gz") or not os.path.exists(f"{root}/data/native/copd{CASE}_exp.nii.gz"):
                t = time.time(); wk, st["geometry"] = prep(row, root, a.max_slice); st["seconds"]["prep"] = round(time.time() - t, 1)
            else: wk = sitk.ReadImage(f"{root}/data/copd_ds/copd_{CASE}_exp.nii.gz")
        except ValueError as e:                                   # a scan that does not meet the input rules; other errors are failures
            st.update(state="excluded", reason=f"{type(e).__name__}: {e}"); save(); return st
        st["stage"] = "masks"; save()
        if not os.path.isdir(seg) or len(glob.glob(f"{seg}/lung_*_lobe_*.nii.gz")) < 5:
            t = time.time(); shutil.rmtree(seg, ignore_errors=True)
            if row["seg"]:
                n = import_masks(row["seg"], seg, wk); st["masks"] = f"imported {n}"
            else:
                with gpu_sem:
                    rc, _ = run([a.totalsegmentator, "-i", f"{root}/data/copd_ds/copd_{CASE}_exp.nii.gz", "-o", seg] + a.ts_args.split(), env, lg, a.timeout)
                if rc: raise RuntimeError("TotalSegmentator failed: " + tail(lg))
                st["masks"] = "TotalSegmentator"
            st["seconds"]["masks"] = round(time.time() - t, 1)
        miss = [l for l in NEED_LOBES if not os.path.exists(f"{seg}/{l}.nii.gz")]
        if miss: st.update(state="excluded", reason="lung lobes not found: " + ", ".join(miss)); save(); return st
        for name, cmd, outf in stages:
            st["stage"] = name; save()
            ok = f"{R}/.{name}.ok"
            if os.path.exists(ok) and os.path.exists(outf): continue
            rc, sec = run(cmd, env, lg, a.timeout); st["seconds"][name] = round(sec, 1)
            if rc or not os.path.exists(outf): raise RuntimeError(f"stage {name} failed (exit {rc}): " + tail(lg))
            open(ok, "w").close()
        st["stage"] = "features"; save(); t = time.time(); os.environ["DIBH_DIR"] = root
        sys.path.insert(0, HERE); import program_features as PF
        F = PF.features(CASE, R, root); blocks = list(F)
        np.savez_compressed(os.path.join(d, "features.npz"), **F); st["seconds"]["features"] = round(time.time() - t, 1)
        st["missing_fraction"] = {b: round(float(np.isnan(F[b]).mean()), 3) for b in blocks}; st["numbers"] = int(sum(len(F[b]) for b in blocks))
        for fn in ("skeleton_exp.json", "exp_bone.json", "exp_tree.json"):
            p = f"{R}/copd_{CASE}_" + fn
            if os.path.exists(p):
                j = json.load(open(p)); st["qc_" + fn.split(".")[0]] = j.get("total") or {k: j[k] for k in ("left", "right") if k in j}
        st.update(state="done", stage="finished")
    except Exception as e:
        st.update(state="failed", reason=f"{type(e).__name__}: {e}"[:600])
        with open(lg, "a") as lf: lf.write(traceback.format_exc())
    finally:
        st["seconds"]["total"] = round(time.time() - t_all, 1); save()
        if st["state"] == "done" and not a.keep_work: shutil.rmtree(root, ignore_errors=True)
        if st["state"] != "running":
            for p in glob.glob(f"{R}/*"):
                if p.endswith(".npz") and not a.keep_work: os.remove(p)
                elif p.endswith(".py") and os.path.getsize(p) > 200000:
                    with open(p, "rb") as fi, gzip.open(p + ".gz", "wb") as fo: shutil.copyfileobj(fi, fo)
                    os.remove(p)
    return st


_SEM = None
def _init(sem):
    global _SEM; _SEM = sem
def _job(row, a): return process(row, a, _SEM)


# ------------------------------------------------------------------ summary
def summary(out):
    S = [json.load(open(p)) for p in sorted(glob.glob(f"{out}/scans/*/status.json"))]; cnt = {}
    for s in S: cnt[s["state"]] = cnt.get(s["state"], 0) + 1
    print("scans", len(S), cnt); why = {}
    for s in S:
        if s["state"] in ("failed", "excluded"):
            k = (s["state"], s.get("stage", "") if s["state"] == "failed" else "", (s.get("reason", "")[:70]).split(":")[0] if s["state"] == "excluded" else s.get("reason", "")[:60])
            why[k] = why.get(k, 0) + 1
    for k, v in sorted(why.items(), key=lambda kv: -kv[1]): print(f"  {v:5d}  {k}")
    ok = [s for s in S if s["state"] == "done"]
    if ok:
        tt = [s["seconds"]["total"] for s in ok]; print(f"done: median {np.median(tt):.0f} s per scan, mean {np.mean(tt):.0f} s (wall time of the scan alone, includes waiting for the GPU)")
        for k in ("vessel_filter", "vessel_tree", "skeleton", "bones", "hu_classes", "masks", "features"):
            v = [s["seconds"][k] for s in ok if k in s["seconds"]]
            if v: print(f"  {k:14s} median {np.median(v):6.1f} s")
        for b in ("ribs", "vert", "bones", "skin", "lungs", "vessels", "mat"):
            v = [s["missing_fraction"][b] for s in ok]; print(f"  missing {b:7s} mean {np.mean(v):.3f}  scans with any missing {sum(x > 0 for x in v)}")
    with open(f"{out}/summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "state", "stage", "reason", "total_s", "spacing_xyz", "extent_z_mm"] + [f"missing_{b}" for b in ("ribs", "vert", "bones", "skin", "lungs", "vessels", "mat")])
        for s in S:
            g = s.get("geometry", {}); mf = s.get("missing_fraction", {})
            w.writerow([s["id"], s["state"], s.get("stage", ""), s.get("reason", ""), s["seconds"].get("total", ""), g.get("spacing_xyz", ""), g.get("extent_z_mm", "")] + [mf.get(b, "") for b in ("ribs", "vert", "bones", "skin", "lungs", "vessels", "mat")])
    print("wrote", f"{out}/summary.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--discover", help="folder to scan for CTs; writes --manifest and exits"); ap.add_argument("--manifest"); ap.add_argument("--out", default="runs/batch")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4)); ap.add_argument("--threads", type=int, default=2, help="BLAS/OpenMP threads per scan")
    ap.add_argument("--bone-workers", type=int, default=2, dest="bone_workers"); ap.add_argument("--gpu-jobs", type=int, default=1, dest="gpu_jobs", help="TotalSegmentator runs at once")
    ap.add_argument("--totalsegmentator", default=os.environ.get("TOTALSEGMENTATOR", "TotalSegmentator")); ap.add_argument("--ts-args", default="", dest="ts_args", help="extra TotalSegmentator arguments")
    ap.add_argument("--limit", type=int); ap.add_argument("--shuffle", type=int, help="shuffle the manifest with this seed before --limit"); ap.add_argument("--ids", help="text file, one id per line")
    ap.add_argument("--max-slice", type=float, default=3.0, dest="max_slice", help="exclude scans with slice spacing above this, mm"); ap.add_argument("--vox", type=float, default=0.625, help="vessel filter voxel, mm")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per stage"); ap.add_argument("--retry-failed", action="store_true", dest="retry_failed"); ap.add_argument("--keep-work", action="store_true", dest="keep_work")
    ap.add_argument("--summary", action="store_true"); a = ap.parse_args()
    if a.discover:
        rows = discover(a.discover); write_manifest(rows, a.manifest or "scans.csv"); print(len(rows), "scans ->", a.manifest or "scans.csv"); return
    os.makedirs(a.out, exist_ok=True)
    if a.summary: return summary(a.out)
    if not a.manifest: ap.error("--manifest is required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(a.out, "runner.log"))])
    rows = read_manifest(a.manifest)
    if a.ids: keep = set(open(a.ids).read().split()); rows = [r for r in rows if r["id"] in keep]
    if a.shuffle is not None: random.Random(a.shuffle).shuffle(rows)
    if a.limit: rows = rows[:a.limit]
    # preflight
    for m in ("scipy", "skimage", "SimpleITK"): __import__(m)
    if any(not r["seg"] for r in rows):
        if not shutil.which(a.totalsegmentator): raise SystemExit(f"{a.totalsegmentator} not found; install TotalSegmentator or supply masks in the manifest")
        try: log.info("GPU: %s", subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip() or "none found")
        except OSError: log.info("nvidia-smi not found")
    log.info("disk free in %s: %.0f GB; %d scans, %d workers x %d threads, %d GPU job(s)", a.out, shutil.disk_usage(a.out).free / 1e9, len(rows), a.workers, a.threads, a.gpu_jobs)
    sem = mp.get_context("spawn").BoundedSemaphore(a.gpu_jobs); t0 = time.time(); n = 0; cnt = {}
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(sem,)) as ex:
        futs = {ex.submit(_job, r, a): r["id"] for r in rows}
        for f in as_completed(futs):
            n += 1
            try: s = f.result(); k = s["state"]; msg = s.get("reason", "")
            except Exception as e: k = "crashed"; msg = repr(e)
            cnt[k] = cnt.get(k, 0) + 1; el = time.time() - t0
            log.info("[%d/%d] %s %s %s | %s | elapsed %.1f h, remaining about %.1f h", n, len(rows), futs[f], k, msg[:150], cnt, el / 3600, el / n * (len(rows) - n) / 3600)
    summary(a.out)


if __name__ == "__main__":
    main()
