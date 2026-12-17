"""List and fetch TCIA 4D-Lung (IDC copy, CC BY 3.0) 4DCT sessions and their RTSTRUCT series.

Usage:
  python scripts/fourdlung_fetch.py --list                         one line per 4DCT session (patient, date, size)
  python scripts/fourdlung_fetch.py --plan baseline                what would be downloaded (first 4DCT session with RTSTRUCT per patient), sizes only
  python scripts/fourdlung_fetch.py --get baseline --dest DIR      download (needs permission from the data owner's terms: CC BY 3.0, cite Hugo et al. 2017, doi:10.7937/K9/TCIA.2016.ELN8YGLE)
  python scripts/fourdlung_fetch.py --plan repeats                 every 4DCT session that is not the baseline session above (the 62 repeat sessions), sizes only
  python scripts/fourdlung_fetch.py --get repeats --dest DIR       download them (a new, empty DIR, not the baseline folder)
  python scripts/fourdlung_fetch.py --get PATIENT_ID[:N] --dest DIR   the first N sessions (default 1) of one patient
Selection is made on the IDC index (idc-index package); fan-beam 4DCT series have manufacturer ADAC, the 4D cone-beam series are not selected.
"""
import argparse, os, sys
from idc_index import IDCClient


def sessions(c):
    d = c.index[c.index.collection_id == "4d_lung"]; ct = d[(d.Modality == "CT") & (d.Manufacturer == "ADAC")]; rt = d[d.Modality == "RTSTRUCT"]
    st = ct.groupby(["PatientID", "StudyInstanceUID", "StudyDate"]).agg(n=("SeriesInstanceUID", "count"), mb=("series_size_MB", "sum")).reset_index().sort_values(["PatientID", "StudyDate"])
    rmb = rt.groupby("StudyInstanceUID").series_size_MB.sum(); st["rt_mb"] = st.StudyInstanceUID.map(rmb).fillna(0.0); st["has_rtstruct"] = st.StudyInstanceUID.isin(set(rt.StudyInstanceUID)); st["session"] = st.groupby("PatientID").cumcount() + 1
    return d, st


def select(st, what):
    if what == "baseline": r = st[st.has_rtstruct]; return r.groupby("PatientID").head(1)      # first session that has tumor contours (RTSTRUCT)
    if what == "repeats": b = select(st, "baseline"); return st[~st.StudyInstanceUID.isin(set(b.StudyInstanceUID))]      # every other 4DCT session
    pid, _, n = what.partition(":"); return st[(st.PatientID == pid) & (st.session <= int(n or 1))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--list", action="store_true"); ap.add_argument("--plan"); ap.add_argument("--get"); ap.add_argument("--dest"); a = ap.parse_args()
    c = IDCClient(); d, st = sessions(c)
    if a.list: print(st[["PatientID", "session", "StudyDate", "n", "mb", "rt_mb", "has_rtstruct"]].to_string(index=False))
    if a.plan:
        s = select(st, a.plan); print(f"{len(s)} sessions, {s.PatientID.nunique()} patients; images {s.mb.sum() / 1024:.2f} GB, RTSTRUCT {s.rt_mb.sum():.0f} MB; with RTSTRUCT: {int(s.has_rtstruct.sum())}")
    if a.get:
        if not a.dest: sys.exit("--dest is required")
        s = select(st, a.get); uids = d[d.StudyInstanceUID.isin(set(s.StudyInstanceUID)) & (((d.Modality == "CT") & (d.Manufacturer == "ADAC")) | (d.Modality == "RTSTRUCT"))].SeriesInstanceUID.tolist()
        print(f"downloading {len(uids)} series ({s.mb.sum() / 1024:.2f} GB images + {s.rt_mb.sum():.0f} MB RTSTRUCT) to {a.dest}", flush=True); os.makedirs(a.dest, exist_ok=True)
        c.download_from_selection(seriesInstanceUID=uids, downloadDir=a.dest, dirTemplate="%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID"); print("done")
