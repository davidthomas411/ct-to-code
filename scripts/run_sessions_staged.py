"""Run the per-session 4D-Lung jobs on sessions that sit on a slow disk, through a small staging area on a fast disk: copy a batch of sessions (about 0.6 GB each), run the jobs on the copy, delete the copy, continue.

Usage: python -I scripts/run_sessions_staged.py SRC_ROOT STAGE_ROOT [workers] [sessions_per_batch] [tasks] [min_free_GB] [first]
SRC_ROOT/<patient>_<id>/<study>/{CT_*,RTSTRUCT_*} (several roots may be given, separated by commas). STAGE_ROOT must be a short path (full file paths must stay below 260 characters), for example C:/ct4d_stage.
first: comma-separated patient numbers whose sessions are processed before all others.
tasks: comma-separated subset of features, reader, tracker, roi (default features,reader):
  roi       tumor_roi_4dlung.one -> results/tumor_roi_4dlung/<patient dir>_<study8>.npz and .json (crop of the 10 phase CTs around the tumor, for checks of the tracker)
  features  skin_volume_extract_4dlung_sessions.job, 10 phase scans per session -> results/skin_volume_4dlung_repeat/feat_<patient>_<study8>_<k>.npz
  reader    fourdlung_batch.one -> results/fourdlung/<patient dir>_<study8>.json (tumor and lung contours)
  tracker   tumor_track_4dlung.one -> results/tumor_track_4dlung/<patient dir>_<study8>.json (tumor tracked in the images)
A session is processed only for the tasks whose output is missing (a reader json that holds an error is deleted and made again). Sessions without ten CT series labeled 0 to 90 percent are skipped.
Order: sessions whose contours were not read yet, then sessions whose contours move (centroid range of at least 0.1 mm), then the others. The staged copy of a batch is deleted when its jobs have finished;
copying waits while the free space of the stage disk is below min_free_GB (default 25). The copy of the next batch runs while the current batch is processed.
"""
import sys, os, glob, json, time, shutil, subprocess, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skin_volume_extract_4dlung_sessions as FE
import fourdlung_batch as RB
import tumor_track_4dlung as TT
import tumor_roi_4dlung as TR
from concurrent.futures import ProcessPoolExecutor, as_completed

FEAT = "results/skin_volume_4dlung_repeat"; TRACK = "results/tumor_track_4dlung"; ROI = "results/tumor_roi_4dlung"


def plan(src_root, tasks, first=()):
    rows = []
    for sdir in sorted(g for root in src_root.split(",") for g in glob.glob(os.path.join(root, "*", "*"))):        # SRC_ROOT may be several roots separated by commas
        if not os.path.isdir(sdir): continue
        pid_dir = os.path.basename(os.path.dirname(sdir)); study = os.path.basename(sdir); pid = pid_dir.split("_")[0]; sid = f"{pid}_{study[-8:]}"; need = []; prio = 2
        if "features" in tasks and not all(os.path.exists(f"{FEAT}/feat_{sid}_{k}.npz") for k in range(10)): need.append("features")
        rj = f"results/fourdlung/{pid_dir}_{study[-8:]}.json"; r = None
        if os.path.exists(rj):
            try: r = json.load(open(rj))
            except Exception: r = dict(error="unreadable")
            if r.get("error") is not None and "reader" in tasks: os.remove(rj); r = None
        if r is None and "reader" in tasks: need.append("reader")
        if "tracker" in tasks and not os.path.exists(f"{TRACK}/{pid_dir}_{study[-8:]}.json"): need.append("tracker")
        if "roi" in tasks and not os.path.exists(f"{ROI}/{pid_dir}_{study[-8:]}.json"): need.append("roi")
        prio = 0 if r is None else (1 if (r.get("Tumor") and max(r["Tumor"]["range_xyz_mm"]) >= 0.1) else 2)
        if pid in first: prio = -1                                  # the patients named in `first` go before everything else
        if not need: continue
        if r is not None and len(r.get("phases", [])) == 0: print(f"not processed {sid}: its contour file lists no labeled phases (no phase percent in the series descriptions)", flush=True); continue      # patient 103, sessions 1 and 3
        rows.append(dict(pid_dir=pid_dir, study=study, src=sdir, sid=sid, need=need, prio=prio))
    return sorted(rows, key=lambda r: (r["prio"], r["src"]))


def copy_batch(batch, stage_root, min_free, log):
    for r in batch:
        while shutil.disk_usage(stage_root).free / 1e9 < min_free: log(f"waiting: free space on the stage disk below {min_free} GB"); time.sleep(60)
        dst = os.path.join(stage_root, r["pid_dir"], r["study"]); os.makedirs(dst, exist_ok=True)
        rc = subprocess.call(["robocopy", r["src"], dst, "/E", "/MT:8", "/R:1", "/W:1", "/NFL", "/NDL", "/NP", "/NJH", "/NJS"], stdout=subprocess.DEVNULL)
        r["copy_ok"] = rc < 8                                    # robocopy codes 0 to 7 mean that no file failed
        if not r["copy_ok"]: log(f"copy problem {r['sid']}: robocopy code {rc}")


def memory_gb():
    """(available physical memory, remaining commit) in GB, Windows."""
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS(); m.dwLength = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ullAvailPhys / 1e9, m.ullAvailPageFile / 1e9


def wait_for_memory(log, need_phys=4.0, need_commit=6.0):
    """The machine is shared: start a batch only when at least need_phys GB of physical memory and need_commit GB of commit are free."""
    t = 0
    while True:
        p, c = memory_gb()
        if p >= need_phys and c >= need_commit: return
        if t % 5 == 0: log(f"waiting for memory: physical {p:.1f} GB free, commit {c:.1f} GB free (need {need_phys} and {need_commit})")
        t += 1; time.sleep(60)


def run_batch(batch, stage_root, workers, log):
    wait_for_memory(log); futs = {}
    with ProcessPoolExecutor(workers) as ex:
        for r in batch:
            if not r.get("copy_ok"): continue
            sd = os.path.join(stage_root, r["pid_dir"], r["study"]).replace("\\", "/")
            if "features" in r["need"]:
                S_ = FE.session_series(sd); ks = [int(round(s[0] / 10.0)) for s in S_]
                if len(S_) != 10 or sorted(ks) != list(range(10)): log(f"skip features {r['sid']}: series {len(S_)} {ks}")
                else:
                    for k, s in zip(ks, S_): futs[ex.submit(FE.job, (r["sid"], k, s[1], FEAT))] = (r["sid"], "features")
            if "reader" in r["need"]: futs[ex.submit(RB.one, sd)] = (r["sid"], "reader")
            if "tracker" in r["need"]: futs[ex.submit(TT.one, (sd, TRACK))] = (r["sid"], "tracker")
            if "roi" in r["need"]: futs[ex.submit(TR.one, (sd, ROI))] = (r["sid"], "roi")
        for f in as_completed(futs):
            try: f.result()
            except Exception as e: log(f"FAILED {futs[f]}: {type(e).__name__}: {str(e)[:150]}")


if __name__ == "__main__":
    src, stage = sys.argv[1], sys.argv[2]; workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2; bn = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    tasks = (sys.argv[5] if len(sys.argv) > 5 else "features,reader").split(","); min_free = float(sys.argv[6]) if len(sys.argv) > 6 else 25.0; first = set(sys.argv[7].split(",")) if len(sys.argv) > 7 else set()
    os.makedirs(stage, exist_ok=True); os.makedirs(FEAT, exist_ok=True); os.makedirs("results/fourdlung", exist_ok=True)
    if "tracker" in tasks: os.makedirs(TRACK, exist_ok=True)
    if "roi" in tasks: os.makedirs(ROI, exist_ok=True)
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)
    rows = plan(src, tasks, first)
    batches = [rows[i:i + bn] for i in range(0, len(rows), bn)]
    log(f"{len(rows)} sessions in {len(batches)} batches of {bn} sessions (about 0.6 GB each); tasks {tasks}; priorities {[sum(r['prio'] == p for r in rows) for p in (-1, 0, 1, 2)]} (named first, unread, moving, copy)")
    if not batches: sys.exit(0)
    copy_batch(batches[0], stage, min_free, log)
    for i, b in enumerate(batches):
        nxt = None
        if i + 1 < len(batches): nxt = threading.Thread(target=copy_batch, args=(batches[i + 1], stage, min_free, log)); nxt.start()
        log(f"batch {i + 1}/{len(batches)}: {[r['sid'] for r in b]}"); run_batch(b, stage, workers, log)
        for r in b:
            d = os.path.join(stage, r["pid_dir"], r["study"]); shutil.rmtree(d, ignore_errors=True)
        for p in glob.glob(os.path.join(stage, "*")):
            if os.path.isdir(p) and not os.listdir(p): os.rmdir(p)
        log(f"batch {i + 1} done; stage free {shutil.disk_usage(stage).free / 1e9:.1f} GB")
        if nxt: nxt.join()
    log("all batches done")
