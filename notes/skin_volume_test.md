# Skin shape against lung volume and breathing type (December 16, 2026)

Question: after Tsoli, Mahmood and Black (2014, ACM Trans. Graph. 33(4), article 52), is the change of the body surface during breathing a function of lung volume and of a breathing type, and can the same two numbers drive the inside of the body? Their model was learned from 3D surface scans of 58 standing people (2,807 scans); the body mesh volume was the proxy for lung volume, and the type was the share of the volume change in the upper half of the torso. They modeled the surface only. They report that, for a given type, shape varies linearly with volume, and that body shape is only weakly related to the breathing deformation (correlations below 0.5).

What was run: DIR-Lab 4DCT, 10 cases x 10 phases, CT-native body and lung segmentation (`scripts/dirlab4d_native.py`), reference phase T50. Code: `scripts/skin_volume_extract.py` (per-phase measurements), `scripts/skin_volume_test.py` (tests T1 to T3), `scripts/skin_volume_internal.py` (T4). Results: `results/skin_volume.json`, `results/skin_volume_internal.json` (not under version control). Numbers below are medians over the 10 cases unless stated.

## What the scans allow

- The scans start at the lung apex (the lung touches the first slice in every case) and end 0 to 32 mm below the lowest lung point. The abdominal wall is therefore almost entirely outside the scan.
- Cases 1 to 5 (256 x 256 voxels, 248 to 297 mm field of view) are cut at the sides, so only the front skin is used: the anterior surface seen from the front, inside a band of +-80 mm around the lung centroid, as a camera would see it. Sub-voxel position from the -500 HU crossing.
- Lung volume is the CT-native lung segmentation. The range over the cycle was 203 to 1,071 mL (median 422 mL).
- The diaphragm measure (volume swept by the lung base between T50 and a phase, columns within 100 mm of the lowest point) is invalid when the lung base reaches the end of the scan. That holds for cases 9 and 10 (0 mm margin) and 8 (2.5 mm), so it is reported for 7 cases.

## T1. Is the skin volume change a proxy for lung volume change?

- Within a patient it is nearly proportional: the volume swept by the front skin against lung volume change has R2 0.977 (through the origin, 9 phases).
- The constant differs between patients: slope 0.014 to 0.237 (median 0.134, coefficient of variation 0.53). Skin in the band therefore carries a median 13% of the lung volume change, not all of it.
- The whole body mask inside the scan carries more but still little: slope 0.14 to 0.38 in the three cases whose field of view contains the whole body width (cases 8 to 10), and 0.03 to 0.28 in the others.
- Predicting lung volume change from front-skin volume with one slope for all patients (leave one case out): error 103 mL, 32% of the phase-to-phase range. With the patient's own slope (leave one phase out): 45 mL, 11% of the range (16 to 204 mL; the two worst cases, 4 and 5, barely moved their front skin: 1.7 and 15 mL swept at T00).
- Reading: the diaphragm moves the lung base by 60 to 90% of the volume change (diaphragm fraction 0.61 to 0.91 in the 7 valid cases), and that volume leaves the scanned range as abdominal wall motion. The assumption of the paper, that body volume change equals lung volume change, cannot be checked on thoracic scans: in no case does the body envelope inside the scan change by more than 38% of the lung volume change, so at least 62% is not visible there. The diaphragm fraction suggests it is abdominal wall motion below the scan; that was not measured.

## T2. Does skin shape follow lung volume linearly?

- Per pixel, skin motion = a(z, x) x lung volume change, a fitted on 8 phases and used on the 9th: R2 0.882 (0.31 to 0.97). A uniform shift per phase (fitted in sample) gives 0.45. The lowest cases are those with almost no front-skin motion (case 4: mean 0.04 mm at T00).
- Mean front-skin motion at T00 was 0.04 to 4.2 mm (median 1.5 mm).
- Difference between the exhaling and inhaling branch after the volume model: median 0.10 mm (largest 0.59 mm), comparable to the skin motion itself in cases 4 and 5 (0.27 and 0.51 mm against 0.04 and 0.36 mm) and a third of it in case 10, so hysteresis of the skin was not resolved.
- The spatial pattern is patient specific. The mean pattern of the other nine patients, scaled by the patient's own lung volume change, gives R2 0.37 on 10 mm bins; the patient's own pattern gives 0.93.

## T3. Breathing type

- Lower fraction of the front-skin volume change (below 50 mm above the lowest lung point, that is the lower thorax, not the abdomen): 0.13 to 0.81. Against the diaphragm fraction from the CT (7 cases): Pearson 0.20, Spearman 0.43, permutation p 0.66.
- Height of the skin volume change above the lung base against the diaphragm fraction: Pearson -0.69, Spearman -0.71, p 0.08 (95% bootstrap interval -0.98 to 0.14). Front-skin slope against the diaphragm fraction: -0.60 (p 0.15). The direction agrees with physics (patients who breathe more with the diaphragm move the chest skin less per mL), the sample is too small to call it.
- First principal component of the 10 patient maps holds 72% of their variance; it correlates +0.68 with the front-skin slope (p 0.035) and -0.45 with the diaphragm fraction (p 0.31, 7 cases).
- Correction made during the test: in an earlier version of the analysis, with cases 9 and 10 included, the same component correlated -0.94 with the diaphragm fraction (p 0.003). Those two cases have the lung base cut by the end of the scan, so their diaphragm fraction (0.17 and -0.10) is wrong. That result was removed.
- Skin volume change below the lowest lung point is 2% (median) of the diaphragm volume (7 cases), because that region is mostly outside the scan.

## T4. Do the skin numbers predict the inside better than the mean field?

DIR-Lab 4DCT, T50 to T00, atlas of the lung displacement field in canonical lung coordinates, ridge regression on the numbers below, leave one case out, 300 landmarks (median error mm, median over cases; the training fields are the per-lobe elastic fields, as in `lung_predict.py`):

| Regressors | Error (mm) | Cases lower than the mean field |
|---|---|---|
| No motion | 6.77 | |
| Mean field of the other cases | 3.45 | |
| Lung volume ratio (as before) | 3.24 | 6 |
| Front-skin volume change only | 3.75 | 4 |
| Skin volume and lower fraction (type) | 4.05 | 3 |
| Lung volume and lower fraction | 3.79 | 6 |
| Lung volume and diaphragm fraction (from the CT) | 4.04 | 6 |

The skin volume and the type do not improve the internal field over the mean field, with 9 training cases per fold.

## What this supports and what it does not

Supported: within a patient, the front skin moves in proportion to lung volume (R2 0.88 for the full pattern, 0.98 for its volume). A patient-specific calibration from one 4DCT turns surface volume into lung volume with about 11% of range error in this set.
Not supported: a single surface-to-volume constant for all patients (32% of range error); a skin-derived breathing type that tracks the diaphragm fraction (7 cases, no significant correlation); skin numbers that predict the internal field better than the mean field.
Not testable here: the abdominal wall, which is where most of the volume change appears. The scans end within 32 mm of the lung base.
Not checked: whether the front band misses a relevant lateral contribution in cases 1 to 7 (only cases 8 to 10 show the whole body width); the effect of the 80 mm band width; the skin at the sides and the back.

## 4D-Lung (20 patients, abdomen included)

The 4D-Lung scans extend 420 to 450 mm in z (neck to below the diaphragm), so the abdominal wall is inside the scan. The same extraction (`scripts/skin_volume_extract_4dlung.py`) and test (`SV_DIR=results/skin_volume_4dlung SV_IDS=... SV_REF=argmin SV_OUT=results/skin_volume_4dlung python scripts/skin_volume_test.py`) were started; results are in the next section when finished.
