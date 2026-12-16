"""Time the CT-native stages (agy's segmentation, vessel extraction and closed contour) on one COPDgene scan.
Usage: python scripts/time_native.py CASE PHASE"""
import sys, os, time, numpy as np, SimpleITK as sitk
sys.path.insert(0, os.path.dirname(__file__))
case, phase = int(sys.argv[1]), sys.argv[2]
from native import load_native
from dirlab4d_native import segment_body_and_lungs
from run_4dct_case import extract_vessels_ct
from bodymodel_closed import fit_closed, render_closed, dice
T = {}; t = time.time()
def lap(k):
    global t; T[k] = round(time.time() - t, 1); t = time.time(); print(f"{k:34s}{T[k]:7.1f} s", flush=True)
im = load_native(case, phase); ct = sitk.GetArrayFromImage(im); s = im.GetSpacing(); sp = np.array([s[2], s[1], s[0]]); lap("load original CT (0.6 mm, 512^2)")
body, L, R = segment_body_and_lungs(ct, sp); lap("segment body and lungs")
tree = extract_vessels_ct(ct, L, R, sp, target_vox=1.0); nb = len(tree["left"]) + len(tree["right"]); lap(f"vessel trees ({nb} branches)")
kn, M = fit_closed(body, sp, knot_mm=10.0, M=12); R_ = render_closed(kn, M, body.shape, sp); lap("closed body contour fit and render")
print("body Dice", round(dice(R_, body), 4), "| contour numbers", len(kn) * (2 + 4 * M), "| lung volume L", round(float((L | R).sum() * np.prod(sp) / 1e6), 3))
print("total", round(sum(T.values()), 1), "s")
