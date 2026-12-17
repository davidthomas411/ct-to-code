"""Run the 4D-Lung readers on every downloaded session and write results/fourdlung/<patient>_<study>.json plus results/fourdlung_summary.json.
Usage: python scripts/fourdlung_batch.py DATA_DIR [workers] [SUMMARY.json]        DATA_DIR/<patient>/<study>/{CT_*,RTSTRUCT_*}
SUMMARY.json defaults to results/fourdlung_summary.json (the baseline sessions); give another name for another folder, so that the baseline summary is not overwritten (e.g. results/fourdlung_repeat_summary.json)."""
import sys, os, glob, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from concurrent.futures import ProcessPoolExecutor
import fourdlung as F


def one(sd):
    pid, sid = sd.rstrip("/\\").split(os.sep)[-2:] if os.sep in sd.rstrip("/\\") else sd.rstrip("/").split("/")[-2:]; out = f"results/fourdlung/{pid}_{sid[-8:]}.json"
    if os.path.exists(out): return pid, sid, json.load(open(out)), 0.0
    t0 = time.time()
    for attempt in range(12):                                   # a failed memory allocation (shared machine) is retried after a wait, not recorded as the result of the session
        try: r = F.summarize(F.load_session(sd)); r["session_dir"] = sd; r["error"] = None; break
        except (MemoryError, RuntimeError) as e:
            if not isinstance(e, MemoryError) and "llocate" not in str(e): r = dict(error=f"{type(e).__name__}: {e}", session_dir=sd); break
            r = dict(error=f"{type(e).__name__}: {e}", session_dir=sd); time.sleep(20 * (attempt + 1))
        except Exception as e: r = dict(error=f"{type(e).__name__}: {e}", session_dir=sd); break
    os.makedirs("results/fourdlung", exist_ok=True); json.dump(r, open(out, "w"), indent=1); return pid, sid, r, time.time() - t0


if __name__ == "__main__":
    root = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 4; ses = sorted(d for d in glob.glob(os.path.join(root, "*", "*")) if os.path.isdir(d))
    with ProcessPoolExecutor(w) as ex:
        res = list(ex.map(one, [s.replace("\\", "/") for s in ses]))
    rows = []
    for pid, sid, r, sec in res:
        if r.get("error"): rows.append(dict(patient=pid, study=sid[-8:], error=r["error"])); print(pid, "ERROR", r["error"]); continue
        T = r.get("Tumor"); M = [r[k] for k in ("MarkerA", "MarkerB", "MarkerC", "MarkerD") if k in r]
        rows.append(dict(patient=pid, study=sid[-8:], phases=len(r["phases"]), warnings=r["warnings"], tumor_phases=T["phases_present"] if T else 0, tumor_range_xyz=T["range_xyz_mm"] if T else None, tumor_max_pair_mm=T["max_pair_distance_mm"] if T else None,
                         tumor_vol_ml=[T["volume_ml_min"], T["volume_ml_max"]] if T else None, markers_si_range=[m["range_xyz_mm"][2] for m in M], itv_ml=r.get("ITV_from_contours_ml"), lung_vol_swing_ml=(lambda a, b: round(max(a[k] + b[k] for k in a) - min(a[k] + b[k] for k in a), 0))(r["RLung"]["volume_by_phase"], r["LLung"]["volume_by_phase"]) if "RLung" in r and "LLung" in r and r["RLung"]["phases_present"] == 10 and r["LLung"]["phases_present"] == 10 else None))
        print(pid, rows[-1]["tumor_range_xyz"], "markers SI", rows[-1]["markers_si_range"], "warn", len(r["warnings"]), f"{sec:.0f}s", flush=True)
    json.dump(rows, open(sys.argv[3] if len(sys.argv) > 3 else "results/fourdlung_summary.json", "w"), indent=1)
