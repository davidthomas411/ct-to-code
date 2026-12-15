"""DIR-Lab 4DCT loader (data/dirlab_4dct, downloaded by the user from the DIR-Lab site; not redistributed).

Images: raw int16 little-endian, x fastest, 256 x 256 x nz (cases 1 to 5) or 512 x 512 x nz (cases 6 to 10), phases T00 to T90.
Landmarks: 1-based voxel indices (x, y, z): 300 at T00 and T50, 75 per phase for T00 to T50.
In-plane spacing per case is checked in check(): the mean T00 to T50 landmark displacement is compared with the values listed by DIR-Lab for the 300 landmarks.
"""
import os, glob, numpy as np
ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "dirlab_4dct")
SPACING = {1: 0.97, 2: 1.16, 3: 1.15, 4: 1.13, 5: 1.10, 6: 0.97, 7: 0.97, 8: 0.97, 9: 0.97, 10: 0.97}     # in-plane mm; slice 2.5 mm (to be verified by check())
PUBLISHED_MEAN_DISPLACEMENT = {1: 3.89, 2: 4.34, 3: 6.94, 4: 9.83, 5: 7.48, 6: 10.89, 7: 11.03, 8: 14.99, 9: 7.92, 10: 7.30}   # recalled from the DIR-Lab page; not verified against a source


def case_dir(c):
    for d in glob.glob(f"{ROOT}/Case{c}Pack/*"):
        if os.path.isdir(os.path.join(d, "Images")): return d
    raise FileNotFoundError(c)


def image_path(c, phase):
    f = sorted(glob.glob(f"{case_dir(c)}/Images/case{c}_T{phase:02d}*.img")); assert f, (c, phase); return f[0]


def load(c, phase):
    """HU volume (z, y, x), float32; raw values are HU as stored by DIR-Lab (int16)."""
    n = os.path.getsize(image_path(c, phase)) // 2; nx = 256 if c <= 5 else 512; nz = n // (nx * nx)
    return np.fromfile(image_path(c, phase), dtype="<i2").reshape(nz, nx, nx).astype(np.float32)


def landmarks(c, phase=None, sampled=False):
    """(x, y, z) 1-based indices as floats. phase 0 or 50: the 300 landmarks (sampled=True: the 75 landmarks of Sampled4D, available for T00 to T50); otherwise the 75 sampled landmarks."""
    d = case_dir(c); ext = glob.glob(f"{d}/[Ee]xtreme*")[0]
    if phase in (0, 50) and not sampled:
        f = [p for p in glob.glob(f"{ext}/*T{phase:02d}_xyz.txt")][0]
    else: f = glob.glob(f"{d}/Sampled4D/case{c}_4D-75_T{phase:02d}.txt")[0]
    return np.loadtxt(f)[:, :3]


def to_mm(c, p):
    s = SPACING[c]; return np.stack([(p[:, 0] - 1) * s, (p[:, 1] - 1) * s, (p[:, 2] - 1) * 2.5], 1)


def check():
    for c in range(1, 11):
        a, b = landmarks(c, 0), landmarks(c, 50); d = np.linalg.norm(to_mm(c, a) - to_mm(c, b), axis=1); v = load(c, 0)
        def contrast(flip):
            z = (v.shape[0] - a[:, 2]) if flip else (a[:, 2] - 1); idx = np.stack([z, a[:, 1] - 1, a[:, 0] - 1], 1).astype(int); loc = []
            for (zz, yy, xx) in idx:
                blk = v[max(zz - 3, 0):zz + 4, max(yy - 4, 0):yy + 5, max(xx - 4, 0):xx + 5]; loc.append(v[zz, yy, xx] - np.median(blk))
            return float(np.mean(loc))
        print(f"case {c}: volume {v.shape}, mean displacement {d.mean():.2f} mm (listed {PUBLISHED_MEAN_DISPLACEMENT[c]}), contrast at landmarks: no z flip {contrast(False):.0f} HU, z flipped {contrast(True):.0f} HU", flush=True)


if __name__ == "__main__": check()
