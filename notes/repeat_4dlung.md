# Repeat 4DCT sessions of TCIA 4D-Lung: does an earlier session predict a later one? (December 17, 2026)

## Summary

- Yes, for the tumor range. An earlier 4DCT of the same patient predicts the superior-inferior (SI) range of the tumor in a later session better than the mean of the other patients does. With the clinic's tumor contours (the planned analysis; 11 patients, 43 later sessions): mean absolute error 1.50 mm from the patient's first session against 2.44 mm from the other patients (difference -0.94 mm, 95% interval -1.78 to -0.15). With the tumor tracked in the images (added later, 13 patients, 59 later sessions): 1.85 mm against 3.41 mm (difference -1.56 mm, interval -2.91 to -0.14).
- The clinic's contours are a weak measure of tumor motion in these data. In 16 of the 60 repeat sessions the contour is the same on all 10 phases. Against implanted gold markers (7 baseline patients) the contour range is off by 1.32 mm on average, an image-based tracker by 0.67 mm. The tracker finds 11.5 mm for the baseline of patient 109, whose contour range is 0.19 mm. Conclusions that rest on the contour range have to be read with that in mind, including those of `notes/tumor_range_4dlung.md`.
- What carries the prediction depends on the measure. With the contour range, the breathing amplitude of a session does not explain the session-to-session changes of the tumor range (pooled within-patient r -0.06 for the tumor-side lung base shift, +0.08 for lung volume). With the tracked range it does (r +0.34 for lung volume range, +0.41 for front skin swept volume, +0.45 for mean skin motion; +0.18 and +0.20 for the lung base shift, not significant), and using the initial session's response with the later session's lung volume range gives 1.60 mm, better than the initial range alone (1.85 mm).
- Between patients, the tracked range is carried by the static height of the tumor above the lowest lung point (Spearman -0.87, 17 baseline patients; leave-one-patient-out error 1.72 mm against 3.29 mm), not by lung volume or skin amplitude (+0.22, -0.12, -0.08). With the contour range the height gave -0.34.
- The breathing curve of a session (lung volume change, lung base shift) has a shape shared by the patients. The mean curve of the other patients removes most of the error of a flat prediction (lung base: 6.6 to 2.6 mm), an earlier session of the same patient adds a little (2.2 mm), and the amplitude of the session is what remains (1.7 mm if it were known). The amplitudes are not stable between sessions (ICC 0.48 to 0.66).
- These are 13 patients, the patients of the baseline analysis, so none of this replicates a between-patient result. The tracked-range results were added after the planned results were seen; 100 comparisons and 33 correlations were computed in all, without correction.
- Update after the tracker check (`notes/tracker_check_4dlung.md`): a deformable tracker, three template sizes and a reference phase of 0 percent give the same tracked SI range as the first tracker to a median of 0.1 to 0.3 mm (79 sessions); the one failed registration (patient 118, 20001204) comes from the first tracker's reference phase and is gone with phase 0 as reference; every variant is within 0.51 to 0.54 mm (RMS, SI position by phase) of the gold markers against 1.12 mm for the contours. The 17 sessions with unmoving contours are the phase-0 contour attached unchanged to the other phases, and the tracker finds 4 to 14 mm in 11 of them. With five tracker variants, the results on tumor height, on the initial response times the later lung volume range, and on the within-patient correlation with lung volume and skin amplitude hold; the interval of the initial session against the other patients' mean includes zero with three of the five, and the skin-based response model and the line on tumor height do not hold in most variants.

## Question

For a patient who has more than one 4DCT session, how much of a later session's breathing motion is predicted by an earlier session of the same patient, compared with what the other patients predict? The motion quantities are the tumor range and trajectory, the lung volume change, the lung base (diaphragm) shift and the front skin motion. If an earlier 4DCT of the same patient does not predict a later one, a single CT cannot be expected to. If it does, the next question is which part carries the prediction: the breathing amplitude of the session (the driver) or the response of the tumor to that amplitude.

## Data

- Source: the IDC copy of TCIA 4D-Lung (20 patients, 82 4DCT sessions; CC BY 3.0, Hugo et al. 2017). The 20 baseline sessions were downloaded earlier (the first session with tumor contours of each patient: session 1 for all patients except 103, whose baseline is session 2). The other 62 sessions belong to 14 patients (103 and 107 to 119). Patients 100, 101, 102, 104, 105 and 106 have one session only.
- Download of the 62 sessions on December 17, 2026: 620 CT series (10 phases each) and 600 structure-set series, 70,880 files, 34.5 GiB on disk (the IDC index lists 36.1 GB for the images; the units differ). The number of files of every series equals the instance count of the IDC index. Files are in `D:\Thomas-lab\data\4dlung\repeat` and are not tracked.
- Not processed: sessions 1 and 3 of patient 103. Their series descriptions have no phase percent (for example `P4^P103^S302^I00009`), so the phases cannot be ordered, and they have no tumor contours. 80 sessions were processed (20 baseline, 60 repeat); 13 patients have more than one.
- Tumor contours: every processable repeat session has per-phase structure sets (`Tumor_c00` to `Tumor_c90`). The contours of one structure were drawn on one phase and carried to the others by the data providers (rigid registration with manual edits, from the dataset description). In the 17 sessions with unmoving contours the phase 0 contour was attached unchanged to the other nine phases (`notes/tracker_check_4dlung.md`).
- Contours that do not move: in 16 of the 60 repeat sessions the tumor centroid range is below 0.1 mm on all three axes (exactly 0.0 in 14 of them), which means the same contour on every phase. They are patient 109 (4 of 4 repeat sessions), 112 (5 of 5, and its baseline), 110 (3 of 4), 114 (2 of 4), 108 (1 of 4) and 111 (1 of 3). One more session (115, 20000511) has contours on 9 phases only. In the other 43 repeat sessions and 19 of the 20 baseline sessions the contours move.

## Definitions and plan

The plan was written in the header of `scripts/repeat_prediction_4dlung.py` before any repeat-session tumor or skin result was read. Quantities per session are peak-to-peak values over the 10 phases, as in `notes/tumor_range_4dlung.md`: y tumor SI range from the contours; A lung volume range; B front skin swept volume; E mean front skin motion; C lung base shift of both lungs; Ci the same on the tumor's side; D tumor height above the lowest lung point; tumor volume. The reference phase is the phase of smallest lung volume of each session.

- Models for a later session of a patient: M0 mean over the other patients of each patient's mean; M1 the value in the patient's initial (first valid) session; M2 the mean over all earlier sessions; M3(g) the initial session's ratio of tumor range to a driver g times the driver measured in the later session; M4(g) the other patients' median ratio times that driver; M5(g) a line fitted on the other patients' sessions. Score: patient-level mean absolute error, mean over patients, paired difference to M0 with a bootstrap interval over patients (2,000 resamples).
- Planned comparisons, 3: P1 M1 against M0 for y; P2 M3 with the tumor-side lung base shift against M0; P3 the centered 3D tumor trajectory of the initial session against the prediction "no motion". Everything else is exploratory and not corrected for multiplicity.
- One amendment, made after the repeat contours were read and before any prediction was computed: a session whose three centroid ranges are all below 0.1 mm is a copy and not valid for tumor motion (the plan said "non-zero"). Static tumor quantities (side, height, volume) use the contour position in such sessions.
- Added after the planned results were seen (exploratory): regression of y on the static quantities of the later session; the tumor motion tracked in the images and every analysis done with it. The tracker (`scripts/tumor_track_4dlung.py`) registers the tumor region of the reference phase (the contour mask dilated by 4 mm, in a box with a margin of 12 mm in x and y and 15 mm in z) to the CT of each other phase by translation only (SimpleITK, three resolution levels, correlation metric) and reads the displacement of the centroid. The reference phase is the phase of smallest total lung contour volume if the lungs are contoured, otherwise the 50 percent phase. A session is used when the mean absolute final correlation over its 9 registrations is at least 0.4 (a value chosen after two test sessions, 110 and 114 of the baseline, had been seen; all 79 sessions pass, median 0.90, lowest 0.62). The method and its settings were fixed before it was run on any session other than those two.

## Input checks

- The session table built here reproduces the table of the baseline analysis for the 20 baseline sessions: largest absolute difference 0.0 for y, y3, A, B, B2, E, C, Ci, D and tumor volume (16 to 20 sessions each).
- The per-session extraction (`scripts/skin_volume_extract_4dlung_sessions.py`) gives the same arrays as the earlier extraction for all 10 phase scans of the baseline session of patient 107 (140 arrays, 0 differences). Other sessions were not compared.
- The extraction and the contour reader failed twice on memory allocation while other programs used the machine; they were rerun and resumed (a finished file is kept; later runs retry a failed allocation). The features of all 60 sessions exist for all 10 phases. The planned results were identical in the first and the final run of the analysis script (the later runs only added exploratory blocks).
- Sessions with a lung base within 5 mm of the scan end have no valid lung base quantities: 11 of 60 repeat and 3 of 20 baseline sessions.
- The tracker against gold markers (7 baseline patients, 100 to 106; marker SI range averaged over the markers of a patient): mean absolute difference 0.67 mm for the tracker and 1.32 mm for the clinic contours. Per patient (markers, contours, tracker, mm): 100 2.32, 2.37, 2.69; 101 5.16, 6.85, 5.44; 102 2.31, 1.49, 1.70; 103 7.92, 5.82, 6.79; 104 6.46, 4.09, 5.91; 105 8.67, 7.91, 7.24; 106 3.45, 4.89, 3.72. There are no markers in the repeat sessions, so the tracker is checked there only against the contours that move: 62 sessions with both, Spearman 0.79, Pearson 0.73, the tracker larger by 1.05 mm on average, mean absolute difference 1.54 mm.

## Results

### Reproducibility between sessions

| Quantity | Patients | Sessions | ICC (95% interval) | Within-patient SD | Mean |
|---|---|---|---|---|---|
| Tumor SI range, contours (mm) | 11 | 54 | 0.79 (0.48 to 0.91) | 1.28 | 3.82 |
| Tumor SI range, tracked (mm) | 13 | 72 | 0.71 (0.47 to 0.89) | 2.30 | 4.95 |
| Tumor SI range, tracked, without one session (mm) | 13 | 71 | 0.82 (0.64 to 0.91) | 1.62 | 4.72 |
| Tumor 3D range, contours (mm) | 11 | 54 | 0.73 (0.45 to 0.84) | 1.34 | 4.45 |
| Lung volume range (mL) | 13 | 73 | 0.57 (0.22 to 0.80) | 121 | 482 |
| Front skin swept volume (mL) | 13 | 73 | 0.48 (0.20 to 0.65) | 35.5 | 83.1 |
| Front skin swept volume above the lowest lung point (mL) | 13 | 73 | 0.61 (0.32 to 0.75) | 26.7 | 59.8 |
| Mean front skin motion (mm) | 13 | 73 | 0.48 (0.17 to 0.69) | 0.60 | 1.53 |
| Lung base shift, both lungs (mm) | 13 | 60 | 0.66 (0.33 to 0.82) | 2.32 | 10.4 |
| Lung base shift, tumor side (mm) | 13 | 59 | 0.63 (0.09 to 0.83) | 2.71 | 9.46 |
| Lung base shift, other side (mm) | 13 | 59 | 0.64 (0.27 to 0.79) | 2.54 | 11.5 |
| Tumor height above the lowest lung point (mm) | 13 | 59 | 0.96 (0.92 to 0.97) | 9.25 | 134.7 |
| Tumor volume (mL) | 13 | 72 | 0.96 (0.74 to 0.97) | 19.6 | 59.8 |

ICC(1,1), one-way random effects over all valid sessions of the patients with at least two; interval by resampling patients. "Without one session" leaves out session 20001204 of patient 118, in which one of the 9 registrations ended at a correlation of 0.12 (tracked range 21.5 mm against 7.6 mm from the contour); this exclusion was decided after seeing that session. The sessions are about one week apart over 28 to 65 days; tumor volume falls in several patients over that time.

### Prediction of later sessions with the contour range (planned comparisons)

| Comparison | Patients | Later sessions | Error of the model (mm) | Error of the other-patient mean (mm) | Difference (95% interval) | Patients better |
|---|---|---|---|---|---|---|
| P1 tumor SI range from the initial session (M1) | 11 | 43 | 1.50 | 2.44 | -0.94 (-1.78 to -0.15) | 8 |
| P2 initial response times the later session's tumor-side lung base shift (M3) | 11 | 34 | 1.92 | 2.59 | -0.67 (-1.59 to +0.12) | 6 |
| P3 3D tumor trajectory (centered), initial session against "no motion" | 11 | 43 | 1.36 against 1.56 | | -0.21 (-0.60 to +0.23) | 7 |

P2 has fewer sessions because the lung base measure is not valid in all of them. Per patient, the error of M1 and of M0 (mm): 107 1.29 and 2.93; 108 0.83 and 3.31; 110 2.68 and 1.00; 111 2.52 and 2.52; 113 0.88 and 1.44; 114 3.80 and 3.61; 115 0.45 and 0.58; 116 1.01 and 2.50; 117 1.81 and 2.13; 118 1.05 and 3.18; 119 0.16 and 3.62. The pooled error over all 43 sessions is 1.19 mm for M1 and 2.54 mm for M0. For the trajectory, the other patients' mean trajectory gives 1.44 mm (difference to "no motion" -0.12, interval -0.43 to +0.25), and the initial trajectory scaled to the later session's known amplitude gives 1.17 mm (-0.39, interval -0.71 to -0.06). The contour trajectories are small (the error of "no motion" is 1.6 mm).

Exploratory, same outcome: averaging the earlier sessions helps (32 later sessions with at least two earlier sessions, 10 patients: M2 1.22 mm, M1 1.43 mm, other patients 2.84 mm). With the driver of the later session, on the same 43 sessions where M1 gives 1.50 mm: M3 with the lung volume range 1.77 mm, with the skin swept volume 3.10 mm, with the mean skin motion 2.76 mm; M4 gives 2.43, 3.51 and 3.55 mm and M5 2.66, 2.47 and 2.44 mm, against 2.44 mm for the other-patient mean. A line of y on the tumor height D of the later session (34 sessions): 2.01 mm against 2.59 mm (-0.57, interval -1.31 to +0.08); on tumor volume: no gain. Within a patient the contour range does not follow the drivers:

| Driver | Within-patient r | Permutation p | Between-patient r of the patient means |
|---|---|---|---|
| Lung base shift, tumor side | -0.06 | 0.77 | +0.67 |
| Lung base shift, both lungs | -0.06 | 0.72 | +0.55 |
| Lung base shift, other side | -0.03 | 0.87 | +0.19 |
| Lung volume range | +0.08 | 0.57 | +0.16 |
| Front skin swept volume | +0.23 | 0.059 | -0.20 |
| Mean front skin motion | +0.19 | 0.057 | -0.25 |
| Tumor height above the lowest lung point | +0.08 | 0.76 | -0.69 |
| Tumor volume | +0.09 | 0.57 | +0.48 |

11 patients, 45 to 54 sessions. Pearson correlation after subtracting each patient's mean from both quantities; y permuted within patient, 10,000 permutations. The last column is the correlation of the 11 patient means, so each patient counts once.

Persistence of the other quantities (M1 against M0, mean absolute error): lung volume range 122 against 167 mL (-45, interval -111 to +20; 8 of 13 patients better); front skin swept volume 46.7 against 38.5 mL (7 of 13); mean skin motion 0.82 against 0.62 mm (7 of 13); lung base shift of both lungs 2.25 against 3.44 mm (-1.19, interval -2.28 to -0.20; 11 of 13); tumor-side lung base shift 2.66 against 3.23 mm (-0.57, interval -2.38 to +0.76); tumor height 7.2 against 38.7 mm; tumor volume 20 against 68 mL.

### Breathing curves

RMS error over the 9 non-reference phases of the phase-by-phase curve of a later session, for four predictions: zero, the mean curve of the other patients, the initial session's curve, and the initial session's curve scaled to the later session's peak-to-peak (the amplitude of the later session known).

| Curve | Patients | Later sessions | Zero | Other patients | Initial session | Initial, amplitude known |
|---|---|---|---|---|---|---|
| Lung volume change (mL) | 13 | 60 | 300 | 122 | 111 | 74 |
| Lung base shift, both lungs (mm) | 13 | 47 | 6.60 | 2.62 | 2.24 | 1.67 |
| Lung base shift, tumor side (mm) | 13 | 46 | 5.88 | 2.43 | 2.29 | 1.70 |
| Tumor SI, contours (mm, centered) | 11 | 43 | 1.24 | 1.09 | 0.99 | 0.78 |
| Tumor SI, tracked (mm, centered) | 13 | 59 | 1.72 | 1.45 | 1.21 | 0.98 |

### Tumor motion tracked in the images (exploratory)

Sessions: 79 of 80 (the session with contours on 9 phases cannot be tracked). Outcomes: tracked SI range ("tracked range") and the tracked centered trajectory.

| Analysis | Patients | Later sessions | Result |
|---|---|---|---|
| Initial session's tracked range against the other patients' mean (M1 against M0) | 13 | 59 | 1.85 against 3.41 mm; -1.56 (interval -2.91 to -0.14); 10 patients better |
| The same without the one session with a failed registration | 13 | 58 | 1.66 against 3.18 mm; -1.52 (-2.77 to -0.13); 11 patients better |
| Mean of the earlier sessions (M2), at least two earlier sessions | 13 | 46 | M2 1.68, M1 1.81, other patients 3.73 mm |
| Initial response times the later session's lung volume range (M3) | 13 | 59 | 1.60 mm; -1.81 (-3.08 to -0.63); 9 better |
| ... times mean skin motion / skin swept volume | 13 | 59 | 2.11 / 2.65 mm |
| ... times lung base shift, both lungs / tumor side | 13 | 46 | 2.42 / 2.53 mm against 3.83 mm for the other-patient mean |
| Line on tumor height D of the later session | 13 | 46 | 2.85 against 3.83 mm; -0.97 (-2.18 to +0.34); 8 better |
| Line on tumor height and lung volume range / skin swept volume / mean skin motion / tumor-side base shift | 13 | 46 | 2.86 / 2.89 / 2.91 / 2.69 mm |
| Trajectory, 3D error: no motion / other patients / initial session / initial scaled to the later amplitude | 13 | 59 | 1.91 / 1.61 / 1.40 / 1.19 mm; differences to "no motion": -0.31 (-0.76 to +0.20), -0.52 (-1.00 to -0.04), -0.72 (-1.18 to -0.30) |
| Same, SI component only | 13 | 59 | 1.56 / 1.29 / 1.04 / 0.83 mm |

M4 and M5 (the other patients' median ratio times a driver; a fitted line) were within 0.4 mm of the other-patient mean or worse (up to +1.8 mm for the skin measures); none was clearly better. Within a patient, the tracked range follows the session's amplitude:

| Driver | Within-patient r | Permutation p | Within-patient r without the one session | Between-patient r of the patient means |
|---|---|---|---|---|
| Lung volume range | +0.34 | 0.004 | +0.52 | +0.06 |
| Front skin swept volume | +0.41 | 0.0001 | +0.42 | -0.39 |
| Mean front skin motion | +0.45 | 0.0001 | +0.50 | -0.48 |
| Lung base shift, tumor side | +0.18 | 0.32 | +0.40 | +0.56 |
| Lung base shift, both lungs | +0.20 | 0.17 | +0.37 | +0.50 |
| Tumor height above the lowest lung point | -0.15 | 0.15 | -0.24 | -0.80 |

13 patients, 59 to 72 sessions (58 to 71 without the one session). The between-patient comparison of the 20 baseline sessions (one per patient), with the tracked range and with the contour range:

| Quantity | Spearman, tracked range (n; p) | Spearman, contour range (n; p) | Leave one patient out, tracked range: line against mean of the others (mm) |
|---|---|---|---|
| Lung volume range | +0.22 (20; 0.36) | +0.14 (19; 0.58) | 3.09 against 3.08 |
| Front skin swept volume | -0.12 (20; 0.62) | -0.14 (19; 0.57) | 3.23 against 3.08 |
| Mean front skin motion | -0.08 (20; 0.74) | -0.22 (19; 0.37) | 3.32 against 3.08 |
| Lung base shift, both lungs | +0.38 (17; 0.13) | +0.51 (16; 0.041) | 3.29 against 3.29 |
| Lung base shift, tumor side | +0.58 (17; 0.016) | +0.62 (16; 0.013) | 2.67 against 3.29 (-0.62, interval -1.51 to +0.32) |
| Tumor height above the lowest lung point | -0.87 (17; 0.0001) | -0.34 (16; 0.20) | 1.72 against 3.29 (-1.57, interval -2.67 to -0.43; 10 of 17 better) |

The baseline sessions of patients with a valid lung base: 17 of 20. The same patients appear in the repeat analysis above and in the earlier baseline note.

## Reading

1. The tumor SI range is a property of the patient that is stable over the weekly sessions, and an earlier 4DCT predicts it better than the other patients do. This holds with both measures of the range: with contours 1.50 against 2.44 mm, with the tracker 1.85 against 3.41 mm. Averaging two or more earlier sessions gives a little more (1.22 and 1.68 mm).
2. Which measure of the range to trust. The contours are copies in 16 repeat sessions, are off from gold markers by 1.32 mm on average, and give 0.19 mm for a patient whose tumor the images show moving 11.5 mm. The tracker is closer to the markers (0.67 mm), agrees with the moving contours (Spearman 0.79) and had one failed registration among 79 sessions (caused by its reference phase; see `notes/tracker_check_4dlung.md`). I read the tracked range as the more credible one, but it was added after the planned analysis, it was checked against markers in baseline sessions only, and a translation-only tracker can follow the wrong structure.
3. With the tracked range, a session's breathing amplitude explains part of the change of the tumor range from one session to the next of the same patient (r +0.34 to +0.52 for lung volume and skin, +0.18 to +0.40 for the lung base shift). With the contour range it explains none. The two readings of the planned test (P2: the driver does not help) and of the tracked test (the later session's lung volume range with the initial response, 1.60 against 1.85 mm) therefore differ, and the difference follows the outcome measure.
4. Between patients, the tumor range is carried by where the tumor sits, not by the amplitude of the breathing. The tumor height above the lowest lung point (a quantity of a single static CT, ICC 0.96) has Spearman -0.87 with the tracked range of the 17 baseline patients with a valid lung base, and a line on it has a leave-one-out error of 1.72 mm against 3.29 mm. Lung volume, skin swept volume and skin motion have no between-patient relation to the tumor range (+0.22, -0.12, -0.08). In the repeat framework, a line on the tumor height gives 2.85 mm against 3.83 mm (13 patients, 46 sessions), a smaller gain than at baseline.
5. What data a prediction of a later session needs, for the tracked tumor SI range (errors on the same kind of target, other-patient mean 3.4 to 3.8 mm): the static CT of the session alone, through the tumor height, 2.85 mm; an earlier 4DCT, 1.85 mm (1.66 mm without the failed session); an earlier 4DCT plus the lung volume range of the later session, 1.60 mm. The breathing amplitude of the later session is not predicted by the earlier session: skin swept volume and mean skin motion persist no better than the other patients' mean, lung volume range and lung base shift a little better (ICC 0.57 and 0.66), so the amplitude has to be measured in the session.
6. The shape of the breathing curves is shared by the patients; an earlier session adds little to it, and knowing the amplitude of the later session removes a fifth to a third of the remaining error (19 to 33 percent over the five curves).

## Not supported

- That the contour range of the tumor is a reliable measure of motion in 4D-Lung: it is a copy in 16 repeat sessions and one baseline session, and its error against gold markers is 1.3 mm.
- That the earlier null result for the skin and lung volume amplitude against the tumor range (`notes/tumor_range_4dlung.md`) says anything about the tumor height: with the tracked range the height has Spearman -0.87 and with the contour range -0.34.
- That the tracked range is correct. It was checked against markers in 7 baseline patients and agrees with moving contours in the other sessions; one session has a failed registration (21.5 mm).
- That the amplitude of a session can be predicted from an earlier session (skin measures), or that a single CT gives the tumor range to 1 to 2 mm (the line on the height has 1.72 mm at baseline, exploratory, 17 patients, and 2.85 mm in the repeat framework).

## Not checked

- The tracker on the repeat sessions against an independent measure (there are no markers); the tracker on tumors attached to the chest wall or the mediastinum. The reference phase and other settings of the tracker were checked afterwards (`notes/tracker_check_4dlung.md`).
- Thirteen sessions were looked at in the images afterwards (`notes/tracker_check_4dlung.md`), among them the copy sessions of patients 109, 110, 111, 112 and 114, the baseline of patient 109 and the session with the failed registration; the other copy sessions and the 9-phase session of patient 115 were not.
- Lung masks of the sessions whose lung base is near the scan end, phase-sorting artifacts, differences of scan length between sessions of a patient, treatment effects (tumor volume falls in several patients), and pairs of sessions on the same day (patient 118, sessions 5 and 6).
- Another cohort. Patients 100, 101, 102, 104, 105, 106 have no repeat session; patient 103's baseline is its only processed session.
- The 100 comparisons and 33 correlations are not corrected for multiplicity; the tracked-range analyses were chosen after the planned analysis had been seen, and the same 13 patients were used throughout.
