"""Real spherical harmonics on directions (z, y, x) with polar axis z and azimuth atan2(y, x); shared by lungsurface.py and motion_model.py."""
import ast, numpy as np
from scipy import special


def fib(n):
    i = np.arange(n) + 0.5; cz = 1 - 2 * i / n; ph = np.pi * (1 + 5 ** 0.5) * i; s = np.sqrt(1 - cz ** 2); return np.stack([cz, s * np.sin(ph), s * np.cos(ph)], 1)


def basis(n, L):
    pol = np.arccos(np.clip(n[:, 0], -1, 1)); az = np.arctan2(n[:, 1], n[:, 2]); cols = []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            Y = special.sph_harm_y(l, abs(m), pol, az) if hasattr(special, "sph_harm_y") else special.sph_harm(abs(m), l, az, pol)
            cols.append(np.sqrt(2) * (Y.real if m >= 0 else Y.imag) if m != 0 else Y.real)
    return np.stack(cols, 1)


def read_surfaces(path):
    """Parse surface(name, degree, center_mm, mode, coefficients) lines -> {name: dict(L, c, coef)}."""
    out = {}
    for l in open(path):
        if l.startswith("surface("):
            a = ast.literal_eval("(" + l[8:l.rindex(")")] + ")"); out[a[0]] = dict(L=a[1], c=np.array(a[2]), coef=np.array(a[4]))
    return out
