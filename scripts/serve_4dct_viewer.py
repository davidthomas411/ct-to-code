"""Lightweight local HTTP server for the interactive 3D/4D DIR-Lab 4DCT viewer.

Serves scripts/viewer_4dct/index.html and streams local case bundles from results/viewer_4dct/
(strictly localhost, gitignored data). Zero external dependencies beyond numpy + stdlib.

Usage: python scripts/serve_4dct_viewer.py [port]   (default: 8765)
"""
import sys, os, json, re
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import numpy as np
import scipy.ndimage as ndi
import SimpleITK as sitk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from dirlab4d_native import load_phase, segment_body_and_lungs

VIEWER_HTML = os.path.join(ROOT, "scripts", "viewer_4dct", "index.html")
DATA_DIR = os.path.join(ROOT, "results", "viewer_4dct")
try:
    from local_config import TS4D as _TS4D
    TS4D_SEG = os.environ.get("TS4D_SEG", _TS4D + "/seg")
except ImportError:
    TS4D_SEG = os.environ.get("TS4D_SEG", "../ts4d/seg")
LOBES_5 = [
    "lung_upper_lobe_left",
    "lung_lower_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_right",
]

# In-memory cache keyed by (case, mtime) so rebuilt bundles reload automatically
_NPZ_CACHE = {}


def get_vol_bytes(case, key):
    path = os.path.join(DATA_DIR, f"case_{case:02d}_vols.npz")
    if not os.path.exists(path):
        return None
    mt = os.path.getmtime(path)
    ck = (case, mt)
    if ck not in _NPZ_CACHE:
        # Evict older mtime entries for this case
        for old_k in [k for k in _NPZ_CACHE if k[0] == case]:
            del _NPZ_CACHE[old_k]
        z = np.load(path)
        _NPZ_CACHE[ck] = {k: np.ascontiguousarray(z[k], dtype=np.uint8).tobytes() for k in ("real", "code", "lung", "bone", "skin")}
    return _NPZ_CACHE[ck].get(key)


_SEG_CACHE = {}


def get_real_seg(case):
    """Build or load 10-phase real lung/lobe label volume (10, nz, ny_v, nx_v) uint8:
       labels 1..5 = TotalSegmentator 5 lobes (where ts4d/seg/caseNN_Tpp exists, e.g. T00..T50)
       labels 6, 7 = CT-native real left/right lung segmentation (where TS was not run, e.g. T60..T90).
    """
    meta_p = os.path.join(DATA_DIR, f"case_{case:02d}_meta.json")
    if not os.path.exists(meta_p):
        return None, None
    meta = json.load(open(meta_p))
    nz, ny_v, nx_v = meta["shape_view"]
    cache_key = (case, nz, ny_v, nx_v)
    if cache_key in _SEG_CACHE:
        return _SEG_CACHE[cache_key]
    cache_npz = os.path.join(DATA_DIR, f"case_{case:02d}_realseg.npz")

    # Check if disk cache exists, matches shape_view, and reflects current TS4D phase folders
    ts_count = sum(os.path.exists(os.path.join(TS4D_SEG, f"case{case:02d}_T{p:02d}", f"{LOBES_5[0]}.nii.gz")) for p in range(0, 100, 10))
    if os.path.exists(cache_npz):
        z = np.load(cache_npz)
        srcs = json.loads(str(z["sources"]))
        if z["seg"].shape == (10, nz, ny_v, nx_v) and sum(s == "ts_lobes" for s in srcs) == ts_count:
            raw_b = np.ascontiguousarray(z["seg"], dtype=np.uint8).tobytes()
            _SEG_CACHE[cache_key] = (raw_b, srcs)
            return _SEG_CACHE[cache_key]

    seg_4d = np.zeros((10, nz, ny_v, nx_v), dtype=np.uint8)
    sources = []
    for idx_p, p in enumerate(range(0, 100, 10)):
        ph = f"T{p:02d}"
        ts_dir = os.path.join(TS4D_SEG, f"case{case:02d}_{ph}")
        if os.path.exists(os.path.join(ts_dir, f"{LOBES_5[0]}.nii.gz")):
            lbl = None
            for lid, lname in enumerate(LOBES_5, start=1):
                fp = os.path.join(ts_dir, f"{lname}.nii.gz")
                if not os.path.exists(fp):
                    continue
                arr = sitk.GetArrayFromImage(sitk.ReadImage(fp))[::-1] > 0  # undo prep_4dct z-flip
                if lbl is None:
                    lbl = np.zeros(arr.shape, dtype=np.uint8)
                lbl[arr] = lid
            f = np.array([nz, ny_v, nx_v], dtype=float) / np.array(lbl.shape, dtype=float)
            seg_4d[idx_p] = ndi.zoom(lbl, f, order=0).astype(np.uint8)
            sources.append("ts_lobes")
        else:
            ct, sp = load_phase(case, ph)
            if ct.shape[1] > 300:
                sp_sub = np.array([sp[0], sp[1] * 2.0, sp[2] * 2.0])
                _, L_s, R_s = segment_body_and_lungs(ct[:, ::2, ::2], sp_sub)
            else:
                _, L_s, R_s = segment_body_and_lungs(ct, sp)
            lbl = np.zeros(L_s.shape, dtype=np.uint8)
            lbl[L_s] = 6
            lbl[R_s] = 7
            f = np.array([nz, ny_v, nx_v], dtype=float) / np.array(lbl.shape, dtype=float)
            seg_4d[idx_p] = ndi.zoom(lbl, f, order=0).astype(np.uint8)
            sources.append("ct_native")

    np.savez_compressed(cache_npz, seg=seg_4d, sources=json.dumps(sources))
    raw_b = np.ascontiguousarray(seg_4d, dtype=np.uint8).tobytes()
    for old_k in [k for k in _SEG_CACHE if k[0] == case]:
        del _SEG_CACHE[old_k]
    _SEG_CACHE[cache_key] = (raw_b, sources)
    return _SEG_CACHE[cache_key]


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep terminal clean

    def _send(self, status, body, ctype):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            if not os.path.exists(VIEWER_HTML):
                return self._send(404, b"index.html not found", "text/plain")
            return self._send(200, open(VIEWER_HTML, "rb").read(), "text/html; charset=utf-8")

        if path == "/api/cases":
            cases = []
            for c in range(1, 11):
                mp = os.path.join(DATA_DIR, f"case_{c:02d}_meta.json")
                vp = os.path.join(DATA_DIR, f"case_{c:02d}_vols.npz")
                if os.path.exists(mp) and os.path.exists(vp):
                    m = json.load(open(mp))
                    cases.append(dict(
                        case=c, ready=True, mtime=round(os.path.getmtime(vp), 1),
                        tre_none=m["scores"]["tre_300_none"]["mean"],
                        tre_ves=m["scores"]["tre_300_vessel_em_fem"]["mean"],
                        tre_ves_med=m["scores"]["tre_300_vessel_em_fem"]["median"],
                        r2=m["scores"]["recon_R2_T00"],
                        swing_mL=m["volume_swing_mL"],
                        compression_x=m["program_size"]["compression_x"],
                    ))
                else:
                    cases.append(dict(case=c, ready=False))
            return self._send(200, json.dumps(dict(cases=cases)).encode(), "application/json")

        m_meta = re.match(r"^/api/case/(\d+)/meta$", path)
        if m_meta:
            c = int(m_meta.group(1))
            mp = os.path.join(DATA_DIR, f"case_{c:02d}_meta.json")
            if not os.path.exists(mp):
                return self._send(404, b"not ready", "text/plain")
            return self._send(200, open(mp, "rb").read(), "application/json")

        m_vol = re.match(r"^/api/case/(\d+)/vol/(real|code|lung|bone|skin)$", path)
        if m_vol:
            c, key = int(m_vol.group(1)), m_vol.group(2)
            raw = get_vol_bytes(c, key)
            if raw is None:
                return self._send(404, b"not ready", "text/plain")
            return self._send(200, raw, "application/octet-stream")

        m_seg = re.match(r"^/api/case/(\d+)/realseg$", path)
        if m_seg:
            c = int(m_seg.group(1))
            raw, srcs = get_real_seg(c)
            if raw is None:
                return self._send(404, b"not ready", "text/plain")
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Seg-Sources", json.dumps(srcs))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return

        return self._send(404, b"Not found", "text/plain")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    os.makedirs(DATA_DIR, exist_ok=True)
    srv = ThreadedHTTPServer(("127.0.0.1", port), Handler)
    print(f"4DCT Interactive Viewer running at http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()
