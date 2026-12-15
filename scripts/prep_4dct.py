"""Convert DIR-Lab 4DCT phases to NIfTI on the 1.5 x 1.5 x 2 mm working grid used for COPDgene (HU, slice 0 inferior, patient left at +x, anterior at small y, origin 0).

Usage: python scripts/prep_4dct.py OUT_DIR [phases]      e.g. python scripts/prep_4dct.py C:/Users/david/Documents/Thomas-lab/ts4d/ct 0 50
Raw values are HU + 1000 (clipped at 0). The raw z index 0 is the superior end (trachea visible in the first slices), so z is flipped.
Landmark conversion to the same millimeter frame: x = (x_idx - 1) s, y = (y_idx - 1) s, z = (nz - z_idx) 2.5, as for COPDgene.
"""
import sys, os, numpy as np, SimpleITK as sitk
sys.path.insert(0, os.path.dirname(__file__)); import dirlab4d as D
out = sys.argv[1]; phases = [int(a) for a in sys.argv[2:]] or [0, 50]; os.makedirs(out, exist_ok=True)
for c in range(1, 11):
    s = D.SPACING[c]
    for ph in phases:
        f = f"{out}/case{c:02d}_T{ph:02d}.nii.gz"
        if os.path.exists(f): continue
        a = np.clip(D.load(c, ph) - 1000.0, -1024, 3000)[::-1].copy(); im = sitk.GetImageFromArray(a); im.SetSpacing((s, s, 2.5)); t = (1.5, 1.5, 2.0)
        size = [int(round(n * q / r)) for n, q, r in zip(im.GetSize(), (s, s, 2.5), t)]
        sitk.WriteImage(sitk.Resample(im, size, sitk.Transform(), sitk.sitkLinear, im.GetOrigin(), t, im.GetDirection(), -1024, sitk.sitkInt16), f); print("wrote", f, size, flush=True)
