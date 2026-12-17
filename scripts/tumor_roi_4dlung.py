"""Keep a crop of the 10 phase CTs around the tumor of a TCIA 4D-Lung session, so that checks of the tumor tracker can be run without reading the DICOM files from the slow disk again.

Usage: python -I scripts/tumor_roi_4dlung.py ROOT [workers] [OUT] [PATIENTS]       ROOT/<patient>_<id>/<study>/{CT_*,RTSTRUCT_*}
Writes OUT/<patient dir>_<last 8 characters of the study uid>.npz and .json (OUT defaults to results/tumor_roi_4dlung); an existing file is kept. PATIENTS: optional comma-separated patient numbers.
Content (same reference phase rule as scripts/tumor_track_4dlung.py: smallest total lung contour volume if the lungs are contoured on all phases, otherwise 50 percent):
  ct<P>      int16 HU, (z, y, x), the crop of the CT of phase P percent; the crop is the bounding box of the clinic's tumor mask on the reference phase plus MARGIN_XY mm in x and y and MARGIN_Z mm in z, in the physical coordinates of the reference series
  mask<P>    uint8, the clinic's tumor mask of phase P on the same crop (the contour of that phase, which in a session whose contours were copied is the same contour on every phase)
  origin<P>, spacing<P>, direction<P>   geometry of the crop of phase P (LPS, mm)
The json holds the reference phase, the crop box, the series descriptions, the clinic's tumor centroids and volumes per phase, and the reader warnings.
Only the tumor crop is kept; nothing here is a copy of the whole CT.
"""
import sys, os, glob, json, time, numpy as np, SimpleITK as sitk
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fourdlung as FL

MARGIN_XY = 60.0; MARGIN_Z = 60.0


def reference_phase(sess, ph):
    vol = {}
    for p in ph:
        r = sess["phases"][p]["rois"]; vol[p] = (r["RLung"]["volume_ml"] + r["LLung"]["volume_ml"]) if r.get("RLung") and r.get("LLung") else None
    ref = min(ph, key=lambda p: vol[p]) if all(v is not None for v in vol.values()) else 50
    return (ref if ref in ph else ph[len(ph) // 2]), vol


def crop_session(sdir):
    sess = FL.load_session(sdir); ph = sorted(p for p in sess["phases"] if sess["phases"][p].get("_tumor_mask") is not None)
    if len(ph) != 10: return dict(error=f"tumor mask on {len(ph)} phases"), None
    ref, vol = reference_phase(sess, ph); mask, img = sess["phases"][ref]["_tumor_mask"]; sp = img.GetSpacing(); sz = img.GetSize(); idx = np.argwhere(mask)
    if len(idx) == 0: return dict(error="empty tumor mask on the reference phase"), None
    lo, hi = idx.min(0), idx.max(0); m_ = [int(np.ceil(MARGIN_XY / sp[0])), int(np.ceil(MARGIN_XY / sp[1])), int(np.ceil(MARGIN_Z / sp[2]))]
    x0, y0, z0 = int(max(lo[2] - m_[0], 0)), int(max(lo[1] - m_[1], 0)), int(max(lo[0] - m_[2], 0)); x1, y1, z1 = int(min(hi[2] + m_[0] + 1, sz[0])), int(min(hi[1] + m_[1] + 1, sz[1])), int(min(hi[0] + m_[2] + 1, sz[2]))
    c0 = img.TransformIndexToPhysicalPoint((x0, y0, z0)); c1 = img.TransformIndexToPhysicalPoint((x1 - 1, y1 - 1, z1 - 1)); out = dict(reference_phase=ref, phases=ph, margin_xy_mm=MARGIN_XY, margin_z_mm=MARGIN_Z, ref_box_index_x0y0z0x1y1z1=[x0, y0, z0, x1, y1, z1], ref_box_corner_mm=[list(c0), list(c1)],
                                         tumor_bbox_index_ref_zyx=[lo.tolist(), hi.tolist()], series_description={p: sess["phases"][p]["series_description"] for p in ph}, lung_volume_ml_by_phase={p: vol[p] for p in ph}, warnings=sess["warnings"], grid_differs_between_phases=False, error=None)
    arr = {}; out["clinic_tumor_centroid_by_phase"] = {}; out["clinic_tumor_volume_by_phase"] = {}
    for p in ph:
        m_p, im_p = sess["phases"][p]["_tumor_mask"]
        if (im_p.GetSize() != img.GetSize()) or (np.abs(np.array(im_p.GetOrigin()) - np.array(img.GetOrigin())) > 1e-3).any() or (np.abs(np.array(im_p.GetSpacing()) - np.array(sp)) > 1e-4).any(): out["grid_differs_between_phases"] = True
        if out["grid_differs_between_phases"]:                       # not met so far; handled by cropping the same physical box on the grid of the phase
            a = np.round(im_p.TransformPhysicalPointToContinuousIndex(c0)).astype(int); b = np.round(im_p.TransformPhysicalPointToContinuousIndex(c1)).astype(int) + 1; X0, Y0, Z0 = [int(max(v, 0)) for v in a]; X1, Y1, Z1 = [int(min(v, s)) for v, s in zip(b, im_p.GetSize())]
        else: X0, Y0, Z0, X1, Y1, Z1 = x0, y0, z0, x1, y1, z1
        crop = sitk.RegionOfInterest(im_p, [X1 - X0, Y1 - Y0, Z1 - Z0], [X0, Y0, Z0]); arr[f"ct{p}"] = np.clip(sitk.GetArrayFromImage(crop), -1024, 3071).astype(np.int16); arr[f"mask{p}"] = m_p[Z0:Z1, Y0:Y1, X0:X1].astype(np.uint8)
        arr[f"origin{p}"] = np.array(crop.GetOrigin()); arr[f"spacing{p}"] = np.array(crop.GetSpacing()); arr[f"direction{p}"] = np.array(crop.GetDirection())
        t = sess["phases"][p]["rois"].get("Tumor"); out["clinic_tumor_centroid_by_phase"][p] = t["centroid_xyz_mm"] if t else None; out["clinic_tumor_volume_by_phase"][p] = t["volume_ml"] if t else None
    return out, arr


def one(args):
    sd, out_dir = args; sd = sd.replace("\\", "/"); pid, sid = sd.rstrip("/").split("/")[-2:]; f = f"{out_dir}/{pid}_{sid[-8:]}"
    if os.path.exists(f + ".json"): return pid, sid, None, 0.0
    t0 = time.time(); arr = None
    for attempt in range(12):                                       # a failed memory allocation (shared machine) is retried after a wait, not recorded as the result of the session
        try: r, arr = crop_session(sd); break
        except (MemoryError, RuntimeError) as e:
            r = dict(error=f"{type(e).__name__}: {e}")
            if not isinstance(e, MemoryError) and "llocate" not in str(e): break
            time.sleep(20 * (attempt + 1))
        except Exception as e: r = dict(error=f"{type(e).__name__}: {e}"); break
    r["session_dir"] = sd
    if arr is not None:
        np.savez_compressed(f + ".part.npz", **arr); os.replace(f + ".part.npz", f + ".npz")
    json.dump(r, open(f + ".json", "w"), indent=1); return pid, sid, r, time.time() - t0


if __name__ == "__main__":
    root = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 1; out_dir = sys.argv[3] if len(sys.argv) > 3 else "results/tumor_roi_4dlung"; only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
    os.makedirs(out_dir, exist_ok=True); ses = [s for s in sorted(glob.glob(os.path.join(root, "*", "*"))) if os.path.isdir(s) and (only is None or os.path.basename(os.path.dirname(s)).split("_")[0] in only)]
    print(len(ses), "sessions", flush=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(w) as ex:
        for pid, sid, r, sec in ex.map(one, [(s, out_dir) for s in ses]):
            print(pid, sid[-8:], "kept" if r is None else (r["error"] or f"reference {r['reference_phase']} box {r['ref_box_index_x0y0z0x1y1z1']}"), f"{sec:.0f}s", flush=True)
