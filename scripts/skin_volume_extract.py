"""Per-phase skin and volume measurements from the DIR-Lab 4DCT (10 cases x 10 phases), CT-native segmentation of dirlab4d_native.py (no TotalSegmentator).

Usage: python scripts/skin_volume_extract.py [workers]       writes results/skin_volume/feat_<case>_<k>.npz (phase T<k>0); an existing file is kept, delete it to recompute
Axes of the arrays: (z, y, x), slice 0 superior, row 0 anterior (patient supine), higher x = patient left (dirlab4d_native.py). Positions in mm from the first voxel.
Per phase:
  hy_ant[z, x]   anterior skin surface: y (mm) where the CT along +y, starting at the front of the image, first crosses -500 HU from below (half way between air and soft tissue; linear interpolation), NaN if the body touches the image edge
  hy_post[z, x]  posterior surface: y (mm) of the last crossing back to air (the couch is not in the body mask if this is the back; checked in the analysis)
  zb[y, x]       lung base: z (mm) of the end of the longest vertical run of lung voxels in the column (not the lowest lung voxel: bowel gas and slivers below the diaphragm are shorter runs), run_len[y, x] its length (mm); NaN where the column has no lung
  vol_lung_L, vol_lung_R, vol_body (mL, body mask inside the field of view), lung centroid and z extent
Nothing from the DIR-Lab images is written except these derived numbers; results/ is not under version control.
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import dirlab4d_native as D

OUT = "results/skin_volume"; THR = -500.0


def crossing(ct, b, front=True):
    """Sub-voxel position (mm) of the -500 HU crossing of the outer body surface along y, per (z, x). front: first body voxel from y = 0; else last body voxel."""
    nz, ny, nx = ct.shape; has = b.any(1)
    i0 = b.argmax(1) if front else (ny - 1 - b[:, ::-1].argmax(1))
    off = np.arange(-4, 4); idx = np.clip(i0[:, None, :] + off[None, :, None], 0, ny - 1); prof = np.take_along_axis(ct, idx, 1)      # (z, 8, x) HU around the surface voxel
    below = prof < THR; hit = np.zeros((nz, nx), bool); pos = np.full((nz, nx), np.nan)
    for j in range(7):
        a, c = prof[:, j], prof[:, j + 1]
        ok = (~hit) & ((a < THR) & (c >= THR) if front else (a >= THR) & (c < THR)) & has
        if ok.any():
            t = (THR - a[ok]) / (c[ok] - a[ok]); pos[ok] = idx[:, j, :][ok] + t; hit |= ok
    edge = (i0 <= 4) if front else (i0 >= ny - 5); pos[edge | ~has] = np.nan
    return pos


def base_from_runs(lung, dz):
    """Per (y, x) column: end (mm) and length (mm) of the longest vertical run of lung voxels. Air pockets below the diaphragm (bowel gas) and single-slice slivers form shorter runs than the lung and are not taken as the lung base."""
    nz, ny, nx = lung.shape; cur = np.zeros((ny, nx), np.int32); best = np.zeros((ny, nx), np.int32); end = np.full((ny, nx), -1, np.int32)
    for z in range(nz):
        m = lung[z]; cur = np.where(m, cur + 1, 0); upd = m & (cur > best); best[upd] = cur[upd]; end[upd] = z
    return np.where(best >= 1, end * dz, np.nan).astype(np.float32), (best * dz).astype(np.float32)


def job(args):
    c, k = args; f = f"{OUT}/feat_{c}_{k}.npz"
    if os.path.exists(f): return c, k, 0.0
    t0 = time.time(); ct, sp = D.load_phase(c, f"T{k * 10:02d}"); b, L, R = D.segment_body_and_lungs(ct, sp); lung = L | R; vox = float(np.prod(sp)) / 1e3          # mL per voxel
    ha = crossing(ct, b, True) * sp[1]; hp = crossing(ct, b, False) * sp[1]
    zb, run_len = base_from_runs(lung, sp[0])
    zz = np.nonzero(lung.any((1, 2)))[0]; cen = (np.argwhere(lung).mean(0) * sp)
    np.savez_compressed(f, hy_ant=ha.astype(np.float32), hy_post=hp.astype(np.float32), zb=zb, run_len=run_len, sp=sp, vol_lung_L=float(L.sum() * vox), vol_lung_R=float(R.sum() * vox), vol_body=float(b.sum() * vox),
                        lung_centroid=cen, lung_z=np.array([zz.min() * sp[0], zz.max() * sp[0]]), shape=np.array(ct.shape), body_x=np.array([np.nonzero(b.any((0, 1)))[0].min() * sp[2], np.nonzero(b.any((0, 1)))[0].max() * sp[2]]))
    return c, k, time.time() - t0


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); w = int(sys.argv[1]) if len(sys.argv) > 1 else 4; jobs = [(c, k) for c in range(1, 11) for k in range(10)]
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); done = 0
    with ProcessPoolExecutor(w) as ex:
        for c, k, dt in ex.map(job, jobs):
            done += 1; print(f"case {c} T{k * 10:02d} {dt:.0f} s  ({done}/{len(jobs)}, {time.time() - t0:.0f} s elapsed)", flush=True)
