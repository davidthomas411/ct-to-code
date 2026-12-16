"""Shared loaders for the original DIR-Lab COPDgene CT (native in-plane resolution).

Geometry follows dibh-itv/data/copd_prep.py: int16 little-endian, shape (N, 512, 512), HU = value - 1000, z flipped so slice 0 is inferior,
spacing (sz=2.5, s, s) mm with s in IN_PLANE below, origin 0. The working grid (1.5 x 1.5 x 2 mm, origin 0) shares that physical space,
so a working-grid mask is resampled onto the native grid with the identity transform.
"""
import numpy as np, SimpleITK as sitk

import os
if os.environ.get("DIBH_DIR"):
    DIBH = os.environ["DIBH_DIR"]            # set by batch_phantom.py: a per-scan folder with the dibh-itv layout
else:
    try:
        from local_config import DIBH        # untracked file with the local path of the dibh-itv data folder
    except ImportError:
        DIBH = "../dibh-itv"
IN_PLANE = [0.625, 0.645, 0.652, 0.590, 0.647, 0.633, 0.625, 0.586, 0.664, 0.742]
LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]


def load_native(case, phase):
    """Return a SimpleITK float image in HU on the native grid, (z, y, x) as an array, spacing (s, s, 2.5) in sitk order."""
    g = f"{DIBH}/data/native/copd{case}_{phase}.nii.gz"        # generic scan written by batch_phantom.py (HU, z up, origin 0)
    if os.path.exists(g): return sitk.Cast(sitk.ReadImage(g), sitk.sitkFloat32)
    tag = "eBHCT" if phase == "exp" else "iBHCT"
    a = np.fromfile(f"{DIBH}/data/dirlab_copd/copd{case}/copd{case}/copd{case}_{tag}.img", dtype="<i2").reshape(-1, 512, 512)
    a = np.clip(a.astype(np.float32) - 1000.0, -1024, 3000)[::-1].copy()
    im = sitk.GetImageFromArray(a); s = IN_PLANE[case - 1]; im.SetSpacing((s, s, 2.5)); return im


def to_native(mask_path, ref, nearest=True):
    """Resample a working-grid mask (nii.gz) onto the native image `ref`."""
    m = sitk.ReadImage(mask_path)
    return sitk.Resample(m, ref, sitk.Transform(), sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear, 0)


def lung_sides_native(case, phase, ref):
    """Return (left, right) boolean arrays (z, y, x) on the native grid from the TotalSegmentator lobes."""
    seg = f"{DIBH}/seg_copd/copd_{case:02d}_{phase}"
    L = np.zeros(sitk.GetArrayViewFromImage(ref).shape, bool); R = L.copy()
    for l in LOBES:
        a = sitk.GetArrayFromImage(to_native(f"{seg}/{l}.nii.gz", ref)) > 0
        if l.endswith("left"): L |= a
        else: R |= a
    return L, R
