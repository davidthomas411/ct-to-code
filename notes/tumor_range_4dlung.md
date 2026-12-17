# Tumor range against skin and lung-volume measures, TCIA 4D-Lung baseline sessions (December 16, 2026)

Scripts: `scripts/tumor_range_vs_skin_lung.py` (this test), `scripts/skin_volume_test.py` (per-phase measures; fields were added, no earlier number changed), `scripts/fourdlung_batch.py` (tumor contours). Output: `results/tumor_range_4dlung.json`, `results/tumor_range_4dlung.png`, `results/tumor_range_4dlung_log.txt` (all in the gitignored `results/` folder). Every number below was printed by these runs.

## Update of December 17, 2026

The outcome of this note, the centroid range of the clinic's tumor contours, is a weak measure of tumor motion in these data; read the results below with that in mind. The repeat sessions show that the contours of many sessions are the same on every phase, and against implanted gold markers (7 baseline patients) the contour range is off by 1.32 mm on average while a tumor tracker working on the images is off by 0.67 mm. The tracker gives 11.5 mm for the baseline of patient 109, where the contour range is 0.19 mm, and 12.7 mm for patient 111 (contour 4.6 mm). Repeating the between-patient comparisons of this note on the 20 baseline sessions with the tracked range: lung volume range +0.22, front skin swept volume -0.12, mean skin motion -0.08 (Spearman; no relation, as here); tumor-side lung base shift +0.58 (p 0.016); tumor height above the lowest lung point -0.87 (17 patients, p 0.0001; here -0.34), with a leave-one-patient-out error of 1.72 mm against 3.29 mm for the mean of the others. The statement of this note that skin and lung-volume amplitude carry no information on the tumor range between patients stands for both outcomes. The statement about the tumor height does not. Details, the repeat sessions and the checks are in `notes/repeat_4dlung.md`.

## Question

Does a breathing amplitude measured from the skin surface, or from the lung volume, on the same 4DCT track how far the tumor moves? A skin-driven phantom and a pre-4DCT triage tool would have to rely on a signal of this kind. Measuring it on the 4DCT itself gives the best case for it, because a surface camera or a free-breathing CT would measure it with more error.

## Data and definitions

- Patients: the 20 TCIA 4D-Lung baseline 4DCT sessions (10 phases each), without patient 112, whose tumor contours are copies of each other (range 0.0). The remaining 19 are called S19. S16 is S19 without 106, 117 and 118, whose lung base lies within 5 mm of the scan end, so the lung-base measures and the lowest lung point are not valid for them.
- Outcome y: the peak-to-peak range of the tumor centroid along z (SI) over the 10 phases, from the clinic's per-phase tumor contours. These contours were drawn on one phase and copied to the others by rigid registration, then edited by hand (`notes/physical_parameters.md` section 4); against gold markers in 7 patients the contour range differs by 1.3 mm on average. In S19 the median is 4.5 mm (interquartile range 2.3 to 5.8, range 0.19 to 11.27); 6 patients are at 5 mm or more and 1 at 10 mm or more.
- Predictors, each the peak-to-peak (maximum minus minimum) over the 10 phases of a per-phase series measured on the phase images by this repository's segmentation, relative to the phase of smallest lung volume. No tumor information enters them.
  - A: lung volume (mL).
  - B: volume swept by the front skin (mL), in a band of 80 mm each side of the lung centroid, the whole front surface down to the scan end. B2 is the same above the lowest lung point only.
  - E: mean outward motion of the front skin (mm), mean over the valid pixels.
  - C: mean shift of the lung base over the columns near the diaphragm (mm; the columns that `skin_volume_test.py` uses for its diaphragm measure).
  - D (location): height of the mean tumor centroid above the lowest lung point of the reference phase (mm). It needs the patient z of the top slice, read from the DICOM headers.
- `skin_volume_test.py` now also writes the per-phase series (lung volume, front skin volume, front skin below the lowest lung point, mean front skin motion, diaphragm swept volume and mean base shift, lowest lung point). Every earlier field of `results/skin_volume.json` (DIR-Lab) and `results/skin_volume_4dlung.json` was compared before and after: 0 differences.

## Plan, written in the script before its first run

- Three primary comparisons: Spearman correlation of y with A (S19), B (S19) and C (S16). Everything else is exploratory. No correction for multiplicity. Permutation p from 10,000 permutations; bootstrap 95% interval from 2,000 resamples of patients; seed 0.
- Prediction, leave one patient out: the mean of the other patients (M0, the baseline), the median of the others, and straight-line fits on D, A, B, C, E and on each of A, B, C, E together with D. Predictions are floored at 0. Score: mean absolute error (mm) and the paired difference of absolute errors against M0 with a bootstrap interval over patients. Models with C or D use S16; A, B, E and M0 are scored on S19 and on S16.
- Secondary outcome: the largest distance between two phase centroids (3D).

## Checks of the inputs (not tests)

- Patient z and x of the images against the clinic's contours: in the 5 patients whose lung contours exist on all 10 phases (100, 101, 102, 103, 107), the lung centroid of this repository's segmentation, mapped to patient coordinates, differs from the contour lung centroid by −3.0 to +4.3 mm in z and −0.8 to +3.4 mm in x.
- Lung volume range, this repository against the clinic's lung contours, same 5 patients: 819 against 832 mL, 562 against 559, 321 against 435, 863 against 701, 193 against 264. Two agree within 2%; three differ by 71 to 162 mL (23% to 27% of the contour value). Which is closer to the true value was not checked.
- The by-side recomputation of C (used in the exploratory part) reproduces the stored C to within 0.007 mm.

## Results of the planned analyses

| Comparison | n | Spearman (95% bootstrap interval) | Permutation p | Pearson |
|---|---|---|---|---|
| A lung volume range, primary | 19 | +0.14 (−0.34 to +0.54) | 0.58 | +0.16 |
| B front skin swept volume, primary | 19 | −0.14 (−0.60 to +0.41) | 0.56 | −0.19 |
| C lung base shift, primary | 16 | +0.51 (+0.05 to +0.79) | 0.045 | +0.38 (p 0.16) |
| E front skin motion (mm) | 19 | −0.22 (−0.69 to +0.30) | 0.38 | −0.23 |
| B2 front skin above the lowest lung point | 19 | −0.15 (−0.62 to +0.40) | 0.52 | −0.23 |
| A as percent of the reference volume | 19 | +0.09 (−0.48 to +0.61) | 0.71 | +0.06 |
| D tumor height above the lowest lung point | 16 | −0.34 (−0.79 to +0.23) | 0.20 | −0.30 |
| Tumor volume (mL) | 19 | −0.15 (−0.62 to +0.42) | 0.54 | −0.20 |

- Skin and lung volume do not track the tumor SI range: Spearman +0.14 for lung volume, −0.14 for the skin swept volume. On the 16 patients of S16 the values are +0.22 and −0.07.
- The lung base shift has Spearman +0.51, p 0.045. That is below 0.05 but not below 0.017, the threshold for three comparisons, and the Pearson correlation is +0.38 (p 0.16). With one patient left out the Spearman value stays between +0.44 and +0.63.
- With 19 patients, a true correlation of 0.5 would give p below 0.05 in about 59 of 100 repeated studies (51 of 100 with 16; normal approximation, in the output file). A result that is not significant does not exclude a moderate correlation: the interval of A reaches +0.54 and that of B reaches +0.41.
- The 3D range gives the same picture: A +0.09, B −0.20 (n 19), C +0.44 (n 16, p 0.094, interval 0.00 to +0.73).
- The predictors track each other across patients: B with A +0.84 (n 19), C with A +0.79 (n 16). The skin and the lung base follow lung volume; lung volume does not follow the tumor range. D and C: −0.12.
- Leave one patient out, mean absolute error of the tumor SI range (mm); difference to M0 negative means better than M0:

| Model | S19 error | S19 difference to M0 | S16 error | S16 difference to M0 (95% interval) | Patients better than M0 (S16) |
|---|---|---|---|---|---|
| M0, mean of the others | 2.18 | | 2.39 | | |
| Median of the others | 2.17 | −0.00 | 2.49 | +0.10 (−0.04 to +0.25) | 8 of 16 |
| A | 2.29 | +0.12 | 2.39 | −0.00 (−0.40 to +0.40) | 8 of 16 |
| B | 2.13 | −0.05 | 2.47 | +0.08 (−0.11 to +0.29) | 10 of 16 |
| E | 2.07 | −0.10 | 2.41 | +0.03 (−0.22 to +0.29) | 11 of 16 |
| C | | | 2.37 | −0.02 (−0.49 to +0.49) | 10 of 16 |
| D | | | 2.32 | −0.07 (−0.48 to +0.44) | 11 of 16 |
| A + D | | | 2.30 | −0.09 (−0.67 to +0.58) | 10 of 16 |
| B + D | | | 2.49 | +0.11 (−0.36 to +0.62) | 9 of 16 |
| E + D | | | 2.55 | +0.16 (−0.30 to +0.71) | 9 of 16 |
| C + D | | | 2.25 | −0.14 (−0.70 to +0.47) | 11 of 16 |

  No model predicts better than the mean of the other patients by more than the sampling noise; the largest gain is 0.14 mm of 2.39 mm. The S19 differences for A, B and E have intervals −0.10 to +0.34, −0.26 to +0.17 and −0.37 to +0.19.
- Large lung volume and skin amplitude with almost no tumor motion: patient 109 (A 577 mL, B 183 mL, tumor 309 mL, range 0.19 mm) and patient 119 (A 563 mL, B 168 mL, range 0.69 mm). Of the five patients with the largest B (100, 116, 109, 119, 114), four have a tumor range of 2.8 mm or less and the fifth (114) has the largest range of the set, 11.27 mm. Three of these five scans (100, 109, 114) reach 60 mm or more below the lung base, which raises B; B2 gives the same result (−0.15).
- The tumor range is a median 0.30 times the lung base shift C (interquartile range 0.23 to 0.55, range 0.02 to 1.06, S16).

## Exploratory, added after the planned results were seen

The tumor moves with the diaphragm on its own side more than with the average of both sides, so the lung base shift was recomputed by side. The tumor side is the side of the lung midline (centroid of the lung mask) on which the tumor centroid lies; 15 of the 16 tumors are more than 30 mm from the midline, patient 100 is 21 mm to the right of it. This is one split chosen after the planned results; the p values are not corrected, and two correlations were added to the 18 planned.

- Tumor-side base shift against the tumor SI range (S16): Spearman +0.62 (bootstrap interval +0.14 to +0.87, permutation p 0.012), Pearson +0.55 (p 0.031). With one patient left out the Spearman value is between +0.55 and +0.71.
- Opposite-side base shift: Spearman +0.15 (p 0.58).
- Leave one patient out, tumor-side shift alone: error 1.96 mm against 2.39 mm for M0 (difference −0.43 mm, interval −1.11 to +0.21; lower error in 10 of 16 patients); with D added, 2.07 mm.
- The tumor range is a median 0.39 times the tumor-side base shift.
- The two patients with the smallest tumor-side shift are 119 (tumor on the right; right base shift 1.6 mm, left 15.9 mm; tumor range 0.69 mm) and 102 (tumor on the left; left base shift 2.8 mm, right 7.9 mm; tumor range 1.49 mm). Why the base shift is small on those sides was not examined; the images were not looked at.

## Reading

- On these 19 patients, neither the lung volume range nor the skin amplitude carries information about how far the tumor moves in SI. A phantom driven only by the skin or by the total lung volume would therefore not reproduce the tumor range by itself; the information is local (which diaphragm moves and where the tumor sits), and the elastic model has to supply it.
- The lung base shift is the only measure with a positive association, moderate for both sides together and larger for the tumor's own side (exploratory). The earlier idea of reading the diaphragm amplitude from blur would have to deliver it by side.
- For the planned prediction levels of `notes/physical_parameters.md` section 5, the numbers to beat in S16 are 2.39 mm (population mean), 2.25 mm (both-side base shift with D) and, exploratory, 1.96 mm (tumor-side base shift).

## Not supported, not checked

- Not supported: that skin or lung-volume amplitude predicts the tumor range, or that any measure here predicts whether the range reaches 10 mm (1 patient of 19 does).
- Not checked: tumor lobe and attachment (not in the tables read); whether the contours of 109 and 119 are right (not viewed); the lung masks in 106, 117, 118; sorting artifacts in the phase images; the definition of the lung midline for the tumor side; how far the scan reaches into the abdomen for B (B2 is a partial control); side-specific skin motion; the same test on another cohort or on the 62 repeat sessions (not downloaded); the 5 patients with lung contours are too few to say which lung volume range is closer to the truth.
- The 19 patients were also used to pick which exploratory split to report, so the tumor-side result needs new patients or the repeat sessions before it is more than a lead.
