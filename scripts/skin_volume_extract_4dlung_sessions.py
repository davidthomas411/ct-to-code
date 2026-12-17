"""Per-phase skin and volume measurements for every TCIA 4D-Lung 4DCT session in a folder (the repeat sessions): the same measurements as skin_volume_extract_4dlung.py, one file per session and phase.

Usage: python scripts/skin_volume_extract_4dlung_sessions.py ROOT [workers] [OUT] [PATIENTS|all] [SESSION_LIST.txt]
ROOT/<patient>_<id>/<study uid>/CT_<series uid>/*.dcm (layout of fourdlung_fetch.py). Writes OUT/feat_<patient>_<last 8 characters of the study uid>_<k>.npz, k = phase percent / 10 (OUT defaults to
results/skin_volume_4dlung_repeat); an existing file is kept. PATIENTS is an optional comma-separated list of patient numbers (for a check on a few sessions).
The measurements are made by the functions skin_volume_extract_4dlung.py uses, with the same steps, so a session of the baseline folder gives the same file as before (checked in the note).
A session without ten CT series of phases 0 to 90 percent is skipped and listed.
"""
import sys, os, re, glob, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skin_volume_extract_4dlung as S


def session_series(sdir):
    """(phase percent, series folder, description) of each CT series of one session, from the header of one file per series (no pixel data read)."""
    import pydicom
    out = []
    for sd in glob.glob(os.path.join(sdir, "CT_*")):
        f = sorted(glob.glob(os.path.join(sd, "*.dcm")))
        if not f: continue
        desc = str(pydicom.dcmread(f[0], stop_before_pixels=True).get("SeriesDescription", "")); m = re.search(r"([0-9.]+)%", desc)
        if m: out.append((float(m.group(1)), sd, desc))
    return sorted(out)


def job(args):
    """One phase scan. A failed memory allocation (the machine is shared and its commit limit can be reached) is retried after a wait, up to 12 times; any other error is raised."""
    sid, k, sd, out = args; f = f"{out}/feat_{sid}_{k}.npz"
    if os.path.exists(f): return sid, k, 0.0
    t0 = time.time()
    for attempt in range(12):
        try:
            im, uid, desc, pct = S.FL.read_series(sd); ct, sp = S.to_dirlab(im); b, L, R = S.D.segment_body_and_lungs(ct, sp); lung = L | R; vox = float(np.prod(sp)) / 1e3
            ha = S.crossing(ct, b, True) * sp[1]; hp = S.crossing(ct, b, False) * sp[1]
            zb, run_len = S.base_from_runs(lung, sp[0])
            zz = np.nonzero(lung.any((1, 2)))[0]; cen = np.argwhere(lung).mean(0) * sp; bx = np.nonzero(b.any((0, 1)))[0]
            np.savez_compressed(f + ".part.npz", hy_ant=ha.astype(np.float32), hy_post=hp.astype(np.float32), zb=zb, run_len=run_len, sp=sp, vol_lung_L=float(L.sum() * vox), vol_lung_R=float(R.sum() * vox), vol_body=float(b.sum() * vox),
                                lung_centroid=cen, lung_z=np.array([zz.min() * sp[0], zz.max() * sp[0]]), shape=np.array(ct.shape), body_x=np.array([bx.min() * sp[2], bx.max() * sp[2]]), phase_percent=pct, desc=desc)
            os.replace(f + ".part.npz", f); return sid, k, time.time() - t0
        except (MemoryError, RuntimeError) as e:
            if not isinstance(e, MemoryError) and "llocate" not in str(e): raise
            time.sleep(20 * (attempt + 1))
    raise MemoryError(f"{sid} phase {k}: memory allocation failed 12 times")


if __name__ == "__main__":
    root = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 4; out = sys.argv[3] if len(sys.argv) > 3 else "results/skin_volume_4dlung_repeat"; only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] != "all" else None
    order = [l.strip() for l in open(sys.argv[5]) if l.strip()] if len(sys.argv) > 5 else None       # optional text file of session ids (<patient>_<last 8 characters of the study uid>), processed in that order
    os.makedirs(out, exist_ok=True); jobs = []; seen = set(); found = {}
    for sdir in sorted(glob.glob(os.path.join(root, "*", "*"))):
        if not os.path.isdir(sdir): continue
        pid = os.path.basename(os.path.dirname(sdir)).split("_")[0]; study = os.path.basename(sdir)
        if only is not None and pid not in only: continue
        sid = f"{pid}_{study[-8:]}"
        if sid in seen: raise SystemExit(f"session id {sid} is not unique")
        seen.add(sid); found[sid] = sdir
    for sid in (order if order is not None else sorted(found, key=lambda s: found[s])):
        if sid not in found: print("not found", sid, flush=True); continue
        S_ = session_series(found[sid]); ks = [int(round(s[0] / 10.0)) for s in S_]
        if len(S_) != 10 or sorted(ks) != list(range(10)): print("skip", sid, "series", len(S_), ks, flush=True); continue
        jobs += [(sid, k, s[1], out) for k, s in zip(ks, S_)]
    print(len(jobs), "phase scans in", len(jobs) // 10, "sessions", flush=True); from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(w) as ex:
        for sid, k, dt in ex.map(job, jobs):
            n += 1; print(f"session {sid} phase {k} {dt:.0f} s ({n}/{len(jobs)}, {time.time() - t0:.0f} s)", flush=True)
