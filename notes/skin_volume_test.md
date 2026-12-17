# Skin shape against lung volume and breathing type (December 16, 2026)

Question: after Tsoli, Mahmood and Black (2014, ACM Trans. Graph. 33(4), article 52), is the change of the body surface during breathing a function of lung volume and of a breathing type, and can the same two numbers drive the inside of the body? Their model was learned from 3D surface scans of 58 standing people (2,807 scans); the body mesh volume was the proxy for lung volume, and the type was the share of the volume change in the upper half of the torso. They modeled the surface only. They report that, for a given type, shape varies linearly with volume, and that body shape is only weakly related to the breathing deformation (correlations below 0.5).

What was run: DIR-Lab 4DCT, 10 cases x 10 phases, CT-native body and lung segmentation (`scripts/dirlab4d_native.py`), reference phase T50. Code: `scripts/skin_volume_extract.py` (per-phase measurements), `scripts/skin_volume_test.py` (tests T1 to T3), `scripts/skin_volume_internal.py` (T4). Results: `results/skin_volume.json`, `results/skin_volume_internal.json` (not under version control). Numbers below are medians over the 10 cases unless stated. The same tests on TCIA 4D-Lung (20 patients) are in the last section.

## What the scans allow

- The scans start at the lung apex (the lung touches the first slice in every case) and end 0 to 32 mm below the lowest lung point. The abdominal wall is therefore almost entirely outside the scan.
- Cases 1 to 5 (256 x 256 voxels, 248 to 297 mm field of view) are cut at the sides, so only the front skin is used: the anterior surface seen from the front, inside a band of +-80 mm around the lung centroid, as a camera would see it. Sub-voxel position from the -500 HU crossing.
- Lung volume is the CT-native lung segmentation. The range over the cycle was 203 to 1,071 mL (median 422 mL).
- The lung base margin to the end of the scan (robust base, 99th percentile of the base height over lung columns) was 0 to 47.5 mm over phases (case 10: 0 mm, so its segmentation-based diaphragm measure is excluded).

## T1. Is the skin volume change a proxy for lung volume change?

- Within a patient it is nearly proportional: the volume swept by the front skin against lung volume change has R2 0.977 (through the origin, 9 phases).
- The constant differs between patients: slope 0.014 to 0.237 (median 0.134, coefficient of variation 0.53). Skin in the band therefore carries a median 13% of the lung volume change, not all of it.
- The whole body mask inside the scan carries more but still little: slope 0.14 to 0.38 in the three cases whose field of view contains the whole body width (cases 8 to 10), and 0.03 to 0.28 in the others.
- Predicting lung volume change from front-skin volume with one slope for all patients (leave one case out): error 103 mL, 32% of the phase-to-phase range. With the patient's own slope (leave one phase out): 45 mL, 11% of the range (16 to 204 mL; the two worst cases, 4 and 5, barely moved their front skin: 1.7 and 15 mL swept at T00).
- Reading: the body envelope inside the scan changes by at most 38% of the lung volume change in any case, so at least 62% of the volume change is not visible as skin motion there. The inferior motion of the lower lung (21 to 40 mm per litre of lung volume change by tracked landmarks, T3) suggests that much of it is diaphragm descent pushing the abdominal wall outward below the scanned range; that was not measured. The assumption of the paper, that body volume change equals lung volume change, cannot be checked on thoracic scans.

## T2. Does skin shape follow lung volume linearly?

- Per pixel, skin motion = a(z, x) x lung volume change, a fitted on 8 phases and used on the 9th: R2 0.882 (0.31 to 0.97). A uniform shift per phase (fitted in sample) gives 0.45. The lowest cases are those with almost no front-skin motion (case 4: mean 0.04 mm at T00).
- Mean front-skin motion at T00 was 0.04 to 4.2 mm (median 1.5 mm).
- Difference between the exhaling and inhaling branch after the volume model: median 0.10 mm (largest 0.59 mm), comparable to the skin motion itself in cases 4 and 5 (0.27 and 0.51 mm against 0.04 and 0.36 mm) and a third of it in case 10, so hysteresis of the skin was not resolved.
- The spatial pattern is patient specific. The mean pattern of the other nine patients, scaled by the patient's own lung volume change, gives R2 0.38 on 10 mm bins; the patient's own pattern gives 0.94.

## T3. Breathing type

Two internal measures of how much of the lung volume change comes from the diaphragm were tried, and they do not agree with each other (Pearson 0.00, 9 cases):
- From the lung segmentation: volume swept by the lung base between T50 and a phase (longest vertical run of lung voxels per column, columns near the diaphragm, shifts above 30 mm discarded). It is not robust. Taking the lowest lung voxel instead gave 0.61 to 0.91 in cases 1 to 7; the final version gives 0.33 to 0.67 in cases 1 to 8 and 0.03 and 0.10 in cases 9 and 10, whose lung masks include air below the diaphragm or have broken runs. Case 10 is excluded (lung base at the end of the scan). I do not use this number as a measurement.
- From the tracked landmarks (300 per case, T00 and T50, 10 cases): inferior motion of the quarter of landmarks that lie lowest at T50, per litre of lung volume change: 21 to 40 mm per litre (median 30). This does not depend on the segmentation.

Skin measures: lower fraction of the front-skin volume change (below 50 mm above the lowest lung point; this is the lower thorax, not the abdomen): 0.21 to 0.81. Height of the skin volume change above the lung base: 16 to 127 mm. Front-skin slope as in T1.

Correlations over cases (Pearson, permutation p, 95% bootstrap interval; none corrected for the number of comparisons made):

| Skin measure | Landmark diaphragm motion per litre (n = 10) | Segmentation diaphragm fraction (n = 9) |
|---|---|---|
| Lower fraction | +0.29 (p 0.41) | -0.53 (p 0.14) |
| Height of skin volume change | -0.61 (p 0.058; -0.92 to -0.01) | +0.24 (p 0.55) |
| Front-skin slope | -0.37 (p 0.29) | -0.70 (p 0.03; -0.97 to -0.17) |

The sign of the lower-fraction correlation changed between versions of the segmentation measure (+0.20 with 7 cases, -0.53 with 9), so none of these are established. The one pattern that appears in the landmark measure (n = 10) and in both versions of the segmentation measure is that patients with more diaphragm motion per litre have less front-skin motion per millilitre of lung volume (slope -0.37 landmark; -0.60 and -0.70 segmentation), which is the direction physics expects.

First principal component of the 10 patient maps (70% of their variance): +0.59 with the front-skin slope (p 0.07), -0.84 with the segmentation diaphragm fraction (p 0.03, 9 cases; -0.45 in the earlier version with 7 cases). An earlier version of the analysis that took cases 9 and 10 at face value gave -0.94 (p 0.003); that came from their wrong diaphragm fractions and was removed.

Skin volume change in the lower region against the volume swept by the diaphragm, and in the upper region against the rest of the lung volume change (rib cage): 0.12 and 0.13 mL per mL (medians), because the abdominal wall is outside the scan.

## T4. Do the skin numbers predict the inside better than the mean field?

DIR-Lab 4DCT, T50 to T00, atlas of the lung displacement field in canonical lung coordinates (the per-lobe elastic field of each case is the training field, as in `lung_predict.py`), ridge regression on the numbers below, leave one case out, 300 landmarks (median error mm, median over cases):

| Regressors | Error (mm) | Cases lower than the mean field |
|---|---|---|
| No motion | 6.77 | |
| Mean field of the other cases | 3.45 | |
| Lung volume ratio (as before) | 3.24 | 6 |
| Front-skin volume change only | 3.75 | 4 |
| Skin volume and lower fraction (type from the skin) | 3.90 | 3 |
| Lung volume and lower fraction | 3.54 | 7 |
| Lung volume and landmark diaphragm motion per litre (type from the inside) | 3.42 | 7 |
| Skin volume and landmark diaphragm motion per litre | 3.99 | 3 |

With 9 training cases per fold, neither the skin volume nor the type improves on the mean field (3.45 mm) or on the lung volume ratio (3.24 mm).

## What this supports and what it does not

Supported: within a patient, the front skin moves in proportion to lung volume (R2 0.88 for the full pattern, 0.98 for its volume). A calibration of the individual patient from one 4DCT turns surface volume into lung volume with about 11% of range error in this set.
Not supported: one surface-to-volume constant for all patients (32% of range error); a skin-derived breathing type that tracks diaphragm versus chest breathing (no correlation is stable across the two measures of the diaphragm); skin numbers that predict the internal field better than the mean field.
Not testable here: the abdominal wall, where most of the volume change must appear. The scans end within 32 mm of the lung base.
Not checked: whether the front band misses a relevant lateral contribution in cases 1 to 7 (only cases 8 to 10 show the whole body width); the effect of the 80 mm band width; the skin at the sides and the back; whether CT-native lung masks are accurate in cases 9 and 10.

## 4D-Lung (20 patients)

What was run: the 20 baseline sessions of TCIA 4D-Lung (patients 100 to 119, one 4DCT each, 10 phase series per patient, 200 scans). Extraction: `scripts/skin_volume_extract_4dlung.py` (each series is reoriented to z, y, x with slice 0 superior; the phase index is the phase percent divided by 10). Test: `SV_DIR=results/skin_volume_4dlung SV_IDS=100,101,...,119 SV_REF=argmin SV_OUT=results/skin_volume_4dlung python scripts/skin_volume_test.py`. The reference phase is the phase of lowest lung volume. Results: `results/skin_volume_4dlung.json` and `.png` (not under version control; the figure marks patients whose diaphragm measure is not valid with open circles). Numbers are medians over the 20 patients unless stated. The DIR-Lab scans end at the lung base; this set was added because some of its scans extend below it.

What the scans allow:
- 0.98 to 1.16 mm in plane, 3 mm slices, z extent 231 to 447 mm. Lung volume range over the cycle 193 to 863 mL (median 548 mL).
- The full body width is inside the field of view in two patients (105 and 113). The front skin is used for all patients, as for DIR-Lab cases 1 to 7.
- The lung base lies 0 to 126 mm above the end of the scan (median 21 mm). Four patients (100, 109, 113, 114) have at least 60 mm below the lung base, so the upper abdominal wall is in the scan for those four only. Three patients (106, 117, 118) have less than 5 mm; their diaphragm measure is not valid and they are left out of the diaphragm correlations (17 patients remain).
- The reference phase was the 50% phase in 10 patients, the 60% phase in 7, and the 30%, 70% and 80% phase in patients 107, 109 and 108.

T1, skin volume against lung volume:
- Within a patient the relation is close to proportional in most patients: R2 median 0.95 (through the origin). R2 is below 0.6 in six patients (104, 105, 106, 107, 108, 118). Five of them have a slope below 0.03 or negative (104: 0.02; 106: -0.08; 107: -0.005; 108: -0.006; 118: 0.019), that is, the front skin does not move measurably with lung volume. Patients 107 and 108 also have small lung volume ranges (193 and 280 mL; the median is 548 mL).
- Slope over all 20 patients: median 0.152, range -0.082 to 0.345, coefficient of variation 0.80. Over the 14 patients with R2 of 0.6 or more: median 0.215, range 0.076 to 0.345, coefficient of variation about 0.4 (computed from the per-patient values).
- One slope for all patients (leave one patient out): error 189 mL, 47% of the phase-to-phase range. The patient's own slope (leave one phase out): 67 mL, 15% of the range; 8% in the 13 patients with R2 of 0.9 or more. The seven patients with own-slope error above 30% of the range are 103 to 108 and 118.
- Whole body mask, patients with the full width in the field of view: slope 0.14 (105) and 0.37 (113); DIR-Lab cases 8 to 10 gave 0.14 to 0.38.

T2, skin shape:
- Per pixel, leave one phase out: R2 0.829 (0.11 to 0.94); a uniform shift per phase gives 0.476. The three lowest patients (104, 107, 108: 0.29, 0.49, 0.11) are the ones with almost no front-skin motion (mean 0.7, -0.1 and 0.02 mm at the 0% phase).
- Mean front-skin motion at the 0% phase: median 1.22 mm (-0.53 to 3.69 mm).
- Difference between the exhaling and inhaling branch after the volume model: median 0.18 mm in absolute value, largest 0.99 mm. In the six patients whose mean skin motion is 2 mm or more (100, 109, 112, 114, 116, 119) it is 0.03 to 0.41 mm, that is 1% to 11% of the skin motion.
- Mean pattern of the other 19 patients, scaled by the patient's own lung volume change: R2 0.52 on 10 mm bins (DIR-Lab 0.38); the patient's own pattern gives 0.915 (in sample).

T3, breathing type (diaphragm fraction from the lung segmentation only; there are no tracked landmarks in this set, so the landmark measure could not be repeated, and in DIR-Lab the two measures did not agree). Pearson, permutation p, 95% bootstrap interval, 17 patients, none corrected for the number of comparisons (10 correlations in this analysis):

| Skin measure against diaphragm fraction | DIR-Lab (n = 9) | 4D-Lung (n = 17) |
|---|---|---|
| Lower fraction of front-skin volume change | -0.53 (p 0.14) | -0.25 (p 0.34; -0.71 to 0.54) |
| Height of skin volume change | +0.24 (p 0.55) | -0.64 (p 0.006; -0.90 to -0.05) |
| Front-skin slope | -0.70 (p 0.03; -0.97 to -0.17) | -0.52 (p 0.034; -0.83 to -0.05) |

- The front-skin slope falls as the diaphragm fraction rises in both sets. The height of the skin volume change has opposite signs in the two sets. The lower fraction is negative in both and not significant in either.
- First principal component of the patient maps (65% of the variance in 4D-Lung): -0.91 with the front-skin slope, +0.63 with the diaphragm fraction (p 0.006), -0.10 with the lower fraction. The sign of a principal component is arbitrary; in DIR-Lab the two correlations were +0.59 and -0.84, so in both sets the slope and the diaphragm fraction relate to this component with opposite signs. The component is built from the same maps as the slope, so its correlation with the slope is not independent evidence.
- Lower front-skin volume change per mL of diaphragm volume change: median 0.127 (DIR-Lab 0.119), interquartile range 0.065 to 0.242; not a tight constant.

Abdominal wall (new in this set):
- In the four patients whose scan includes the upper abdomen (100, 109, 113, 114), the part of the front-skin volume change that lies below the lowest lung point is 0.42, 0.25, 0.40 and 0.38 of the total (98, 44, 24 and 59 mL at the 0% phase). Their front-skin slopes are 0.27, 0.30, 0.24 and 0.23, and their whole body slopes (cut at the sides in all but 113) are 0.58, 0.51, 0.37 and 0.49.
- Across all 20 patients the front-skin slope rises with the distance from the lung base to the end of the scan: Pearson 0.47 (permutation p 0.033), Spearman 0.43 (p 0.06); Spearman 0.44 (p 0.11) in the 14 patients with R2 of 0.6 or more. This is an association in 20 patients. Patient size, scan protocol and lung volume were not controlled.

Same tests on both sets (medians):

| | DIR-Lab 4DCT (10 patients) | 4D-Lung (20 patients) |
|---|---|---|
| Front-skin slope | 0.134 (0.014 to 0.237) | 0.152 (-0.082 to 0.345) |
| Within-patient R2 of skin volume against lung volume | 0.977 | 0.95 |
| Error with one slope for all patients, share of range | 32% | 47% |
| Error with the patient's own slope, share of range | 11% | 15% |
| Skin shape per pixel, leave one phase out, R2 | 0.882 | 0.829 |
| Same with a uniform shift per phase | 0.45 | 0.476 |
| Other patients' mean map, R2 on 10 mm bins | 0.38 | 0.52 |
| Own map, R2 on 10 mm bins | 0.94 | 0.915 |

What this adds:
Supported in a second set: within a patient, the front skin follows lung volume linearly where it moves at all; the constant differs between patients and a patient's own 4DCT gives it with 11% to 15% of range error (8% where the signal is clear); one constant for all patients gives 32% to 47%. Where the scan includes the upper abdomen (four patients), 25% to 42% of the front-skin volume change is below the lowest lung point.
Not supported: a universal constant. The front skin did not track lung volume in five of 20 patients, so a surface-driven model needs a check per patient of whether the surface signal exists.
Not tested: whether skin numbers predict the interior (no landmarks in this set; on DIR-Lab they did not beat the mean field, T4). Not checked: lateral and back skin; the 80 mm band width; accuracy of the lung masks in patients 106, 117 and 118 whose lungs reach the scan end; whether the reconstruction of phase-sorted 4DCT distorts the skin surface; whether the phase labels of patients 107 and 108 (reference phase at 30% and 80%) match their breathing traces (not available here).
