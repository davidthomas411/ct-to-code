# Check of the image tracker for tumor motion in TCIA 4D-Lung (December 17, 2026)

## Summary

- The tumor motion that the tracker finds in the images does not depend much on the method. A deformable (B-spline) tracker and the translation tracker agree on the superior-inferior (SI) range of the tumor to a median of 0.26 mm over 79 sessions (90th percentile 0.93 mm, Spearman 0.98). One session differs by more than 2 mm: patient 118, 20001204, the registration failure found earlier (translation tracker 21.5 mm, deformable tracker 6.7 mm). Over the five variants that exist for every session (the translation tracker with three template sizes and two reference phases, and the deformable tracker) the SI range of a session varies by a median of 0.52 mm and a 90th percentile of 1.53 mm; six sessions vary by more than 2 mm (the three sessions of patient 118 that were affected, and three sessions of patient 110).
- Against implanted gold markers (the 7 baseline patients that have them), the SI position by phase of every tracker variant differs from the marker trajectory by 0.51 to 0.54 mm RMS (mean over patients), the clinic's tumor contour by 1.12 mm.
- How the copied contours were made is now known from the structure-set files. In all 17 sessions whose tumor contour does not move (16 repeat sessions and the baseline of patient 112) the contour was drawn on phase 0 and the same polygons were attached to the other phases: in 15 of the 17 the slice positions, slice areas and slice centroids of phases 10 to 90 equal those of phase 0 to 0.0 mm; in the other two (patient 112) the largest difference in a slice is 0.5 mm in the centroid. The dataset paper says each structure was drawn on one phase, copied by rigid registration and then adjusted by hand on each phase; these 17 sessions were not adjusted (apart from small edits at one phase in two sessions of patient 112).
- A contour that does not move does not mean a tumor that does not move. In 11 of the 17 sessions the tracker variants find 3.9 to 14.6 mm of SI motion (patients 108, 109, 110, 111, 114); in the 6 sessions of patient 112 they find 0.1 to 0.7 mm, and the images show no motion there. Looking at the CT (13 sessions) the lung edge, airway or tissue boundary next to the tumor shifts between phases by about the tracked amount while the copied contour stays.
- The first tracker took 50 percent as its reference phase in 74 of 79 sessions (72 of them because the lungs are not contoured on all phases), so in a copied-contour session its template came from a contour that is right on phase 0 only. With phase 0 as the reference phase the SI range of those 17 sessions changes by a median of 0.13 mm (largest 4.2 mm, patient 110, 5.9 to 14.4 mm over the settings). It also removes the registration failure of patient 118, 20001204 (7.0 mm instead of 21.5 mm).
- The earlier tracked-range results were run again with five tracker variants. Unchanged in sign and size, with intervals that exclude zero in all five: tumor height above the lowest lung point against the tracked range between patients (Spearman -0.85 to -0.87, leave-one-patient-out error 1.68 to 1.81 mm against 3.22 to 3.32 mm); the initial session's response times the later session's lung volume range (-1.60 to -1.84 mm against the mean of the other patients); scaling the initial trajectory by the amplitude (-0.72 to -0.81 mm); the within-patient correlation of the tracked range with lung volume range (+0.33 to +0.57), front skin swept volume (+0.26 to +0.41) and mean skin motion (+0.31 to +0.49). Not unchanged: the initial session's range against the mean of the other patients is 1.38 to 1.60 mm better in all five, but the 95% interval excludes zero in two of the five; the skin-based version of the response model excludes zero in one of five; the line on tumor height for later sessions includes zero in all five; the correlation with the lung base shift is +0.18 with the first tracker and +0.35 to +0.44 with the others.
- No tracker has an independent reference outside the 7 baseline patients that have markers. All variants register image intensities, so a failure they share would not show here.

## Question

The image tracker (`scripts/tumor_track_4dlung.py`) measures the motion of the tumor from the CT of the 10 phases, because the clinic's contours were found to be copies in 17 sessions. Its results carry the tracked-range analyses of `notes/repeat_4dlung.md`. Before they are used further: does the tracked motion depend on the method or on its settings, does it follow the tumor in the images, how were the copied contours made, and do the earlier results change when another tracker is used?

## Data and methods

- 80 sessions of TCIA 4D-Lung (20 baseline, 60 repeat; 13 patients have more than one) were read again from the external disk, once, and for each session the CT of all 10 phases was cut to the bounding box of the clinic's tumor contour on the reference phase plus 60 mm on every side (int16 HU), together with the contour of each phase on the same crop (`scripts/tumor_roi_4dlung.py`, `scripts/run_sessions_staged.py`; 1.98 GB in `results/tumor_roi_4dlung`, not tracked). All later steps use these crops. Run from the crops with the settings of the first tracker, the translation tracker reproduces the first tracker's displacements in all 79 sessions with a largest difference of 0.024 mm in any component. Session 115 of 20000511 has contours on 9 phases and is not used (79 sessions).
- Translation tracker T1 (`scripts/tumor_track_4dlung.py`, unchanged): the reference CT in the bounding box of the clinic's tumor mask on the reference phase plus 12 mm in x and y and 15 mm in z is the template; the metric mask is the tumor mask dilated by 4 mm; for each other phase the translation that maximizes the correlation is the displacement. Reference phase: smallest total lung contour volume if the lungs are contoured on all phases (7 of 79 sessions; their reference phases are 30, 40, 50 twice, and 60 three times), otherwise 50 percent (72 sessions).
- Variants of T1 run from the crops (`scripts/tumor_track_variants_4dlung.py`): T1 tight (margins 6 and 7.5 mm, mask dilated by 2 mm), T1 loose (24 and 30 mm, 8 mm), T1 ref0 (settings of T1, reference phase 0 percent). The margins are T1's halved and doubled; nothing was tuned.
- Deformable tracker T2 (`scripts/tumor_track2_4dlung.py`): cubic B-spline registration of the reference CT (tumor bounding box plus 30 mm) to each other phase, correlation metric on the tumor mask dilated by 15 mm, LBFGSB optimizer, 3 resolution levels, 2 mm isotropic voxels, CT values clipped to -1000 to 200 HU, identity start (no input from T1); the displacement of a phase is the mean displacement of the voxels of the reference tumor mask. T2a: one control point cell per 30 mm, 30 percent of the mask voxels sampled; all 79 sessions. T2b: 45 mm and 50 percent; 17 sessions (patients 100 to 106 baseline, 107 and 108). T2a0: T2a with phase 0 percent as the reference phase; 30 sessions (the 17 sessions with copied contours, the 6 sessions of patient 118, and 7 others). T2b and T2a0 were stopped there (time, and the memory of the machine was close to its limit with other programs running); the questions above did not need them.
- Contour provenance: the 800 structure-set files of the 80 sessions that have them were read for header fields and for the tumor contour coordinates (`scripts/rtstruct_provenance_4dlung.py`, `scripts/rtstruct_copy_geometry_4dlung.py`). Dataset paper: Hugo et al. 2017, Medical Physics 44:762, [doi:10.1002/mp.12059](https://doi.org/10.1002/mp.12059); its contouring paragraph was read from the PubMed Central page by a helper agent, not by me, and is paraphrased here.
- Plan: the checks and their order are in the header of `scripts/tumor_track_check_4dlung.py`. It was written after T2a had been run on baseline patients 109 and 110 to get the code working (their ranges are in the header), and before any other result of T2a, T2b or the T1 variants was read. Amendments, each stated in the header: phase 0 as reference phase (added after the contour provenance was read, before any result with it); trajectory agreement and smoothness; setting dependence and template quality; the spread over variants; the marker comparison was changed to the RMS difference of mean-centered SI trajectories over the 10 phases (the first version took the 9 non-reference phases without centering, which cannot compare different reference phases); the lung volume correlation is also given for sessions with an SI range of at least 2 mm (for a tumor that hardly moves it is noise). The re-run of the earlier analysis with other trackers was decided after the first agreement tables were read. 13 sessions were looked at in the images, chosen where the contour range and the tracked range differ or are extreme, not at random.

## Results

### How the contours were made

- All structure sets are Pinnacle3 9.710 (ADAC) exports; every structure has the generation algorithm SEMIAUTOMATIC. The two sessions of patient 103 without phase labels have no structure files.
- Sessions whose tumor centroid does not move (largest range below 0.1 mm; 17 of 79): in 12 the contour of phase 0 has different coordinate data from the one shared by phases 10 to 90, and those nine phases share one contour bit for bit; in 2 (patient 112, the sessions ending 06674377 and 58588085) there are three groups (phase 0, phase 10, phases 20 to 90); in 3 (patients 110 twice and 112) all 10 phases share one contour. Comparing slice by slice (z position, polygon area, polygon centroid) against phase 0: 15 of 17 sessions have a largest difference of 0.0 mm and 0.0 mm2; in the two sessions of patient 112 with three groups the largest difference in a slice is 8.6 mm2 (6.3 percent) and 31.9 mm2 (3.9 percent) in area and 0.53 and 0.47 mm in the centroid.
- Sessions with a moving centroid (62): 58 have a different contour on every phase, 4 have 6 to 9 different contours. Patient 109's baseline has 10 different contours whose centroid range is 0.19 mm, with per-slice area differences of up to 36 percent between phases and per-slice centroid differences of up to 3.4 mm: the shapes were edited, the centroid of the whole contour hardly moves, while the tracker finds about 12 mm.
- Reading: in the 17 sessions the contour drawn on phase 0 was attached unchanged (no shift) to the other phases and was not adjusted afterwards; the paper describes a copy by rigid registration followed by a manual adjustment on each phase.

### Looking at the images (13 sessions)

CT through the centroid of the reference-phase contour, in the reference phase and in the phase where the tracker is farthest from it, with the clinic's contour of that phase, the reference contour moved by the tracker, and the CT value along the SI line through the centroid (`scripts/tumor_track_view_4dlung.py`; figures in `results/tumor_track_view_4dlung/`, not tracked). Sessions (study uid endings): 109 baseline (60832263), 111 baseline (39934158), 109 repeat 02218291 and 89100556, 111 repeat 03847741, 110 repeat 77977845, 90794490 and 99144676, 114 repeat 83011761, 118 repeat 98171576 and 94093663, 112 repeat 15484295, 105 baseline (80484518). Profile positions below are read from the plots, not measured.
- 109 baseline (contour range 0.2 mm, tracker 12.0 mm with phase 0 as the reference): at 60 percent the lung edge and an air-filled airway at the upper edge of the tumor are visibly higher than at 0 percent in the coronal and sagittal slices, by roughly the tracked 10.6 mm; the contour stays, the moved contour follows them. On the line through the centroid the lung edge above the tumor is about 10 mm higher at 60 percent.
- 109 repeat sessions (copied contours, tracker 5.4 to 6.3 mm in the four sessions): the tumor is a large mediastinal mass with little contrast inside; an air-filled airway at its upper edge appears lower at 0 percent than at 50 percent in the sagittal slice, by a few millimeters, about the tracked 5.8 and 6.3 mm, in the two sessions viewed.
- 111 (03847741, copied, tracker 13.9 mm), 110 (77977845, copied, 11 mm) and 114 (83011761, copied, 9.6 mm): the tissue-to-lung transition on the line through the centroid is shifted by roughly 12 mm (111), 12 mm (110) and 12 to 13 mm (114) between the phases; the moved contour follows the tumor edge better than the copy, which at the displaced phase sits off the tumor.
- 105 baseline: contour range 7.9 mm, tracker 7.0 to 7.2 mm, markers 8.0 mm; the contour of the phase and the moved reference contour overlap.
- 112 (15484295, copied, tracker 0.1 mm): the CT values along the line through the tumor are the same in the two phases; nothing moves in that region.
- 118, 20001204 (98171576): with phase 50 as reference the translation tracker puts the structure 15 and 16 mm away at 0 and 90 percent (the contour range is 7.6 mm; the structure is a thin line next to the diaphragm); the registrations at those phases have correlations as low as 0.12. With phase 0 as reference the displacements are smooth, the range is 7.0 mm, and the contour of the phase and the moved contour coincide. The deformable tracker gives 6.7 mm.
- 118 (94093663) with phase 0 as reference: one phase (60 percent, correlation -0.13) fails, giving 12.5 mm against 8.9 to 9.0 mm with the first settings and the deformable tracker. A failure of the same kind in another setting.
- 110 (90794490, copied, hilar mass): the mean correlation of the registrations is 0.67 to 0.68 and the lowest 0.48; the range is 5.9 to 14.4 mm depending on the setting (T1 10.2, tight 14.4, loose 5.9, ref0 6.0, T2a 9.8, T2a0 7.8). By eye the tissue edge on the line through the centroid moves 6 to 8 mm. Unresolved.

### Agreement between methods and settings (SI range, 79 sessions)

| Pair | Spearman | median absolute difference (mm) | 90th percentile (mm) | sessions above 2 mm |
|---|---|---|---|---|
| T1 and T2a (translation, deformable) | 0.98 | 0.26 | 0.93 | 1 (118, 20001204) |
| T1 and T1 tight | 0.98 | 0.10 | 0.45 | 4 |
| T1 and T1 loose | 0.99 | 0.14 | 0.68 | 2 |
| T1 and T1 ref0 | 0.99 | 0.09 | 0.54 | 3 |
| contour and T1, all sessions | 0.48 | 0.92 | 6.11 | 22 |
| contour and T1, 62 sessions with a moving contour | 0.79 | 0.87 | 2.82 | 11 |
| contour and T2a, 62 sessions with a moving contour | 0.76 | 0.77 | 2.41 | 10 |
| T2a and T2b (17 sessions) | 0.99 | 0.08 | 0.24 | 0 |
| T2a and T2a0 (30 sessions) | 0.99 | 0.09 | 1.01 | 2 |

- The 17 copied-contour sessions: T1 and T1 ref0 Spearman 0.99, median difference 0.13 mm, 90th percentile 0.91 mm, largest 4.16 mm; T1 and T2a median 0.24 mm, largest 1.51 mm; T2a and T2a0 median 0.09 mm, largest 2.02 mm. The mean correlation of the translation registrations is 0.892 with the first reference phase and 0.905 with phase 0 (higher with phase 0 in 10 of 17 sessions); in the other 62 sessions 0.902 and 0.887.
- Sessions in which one translation setting fails at one or two phases (correlation below 0.3 or a jump of 12 to 17 mm): 118 (98171576) in T1, 118 (33155956) and 118 (94093663) in T1 tight (19.5 and 20.6 mm against 6.4 and 8.9 mm), 118 (94093663) in T1 ref0. In patient 118 the structure sets reference a series of another phase than their names say (reader warnings), so its contours are the least reliable. Sessions where the settings disagree without a clear failure: 110 (90794490) as above, 110 (99144676; 4.2 to 8.0 mm) and 110 (84516116; spread 2.0 mm).
- Median spread of a session's SI range over T1, T1 tight, T1 loose, T1 ref0 and T2a: 0.52 mm; 90th percentile 1.53 mm; 20 sessions above 1 mm and 6 above 2 mm; in the copied sessions the median is 0.46 mm and the largest 8.47 mm (110, 90794490). As a share of a session's median range (sessions with 2 mm or more) the median spread is 10 percent.
- T2: 711 registrations of T2a; none has a folded transform (Jacobian determinant at or below 0) inside the tumor, 16 have one in the 15 mm band around it; median correlation in the tumor mask dilated by 4 mm 0.972 (T1: 0.907), lowest 0.822 (T1: 0.117). The deformable fit has more freedom, so its higher correlation does not mean a better displacement.

### Gold markers (7 baseline patients, 100 to 106)

SI position by phase of the mean of the markers contoured on all 10 phases (2 to 4 markers per patient), mean-centered, against each method's SI trajectory; RMS over the 10 phases, mean over patients, and mean absolute difference of the SI range.

| Method | RMS difference to the marker trajectory (mm) | mean absolute difference of the SI range (mm) |
|---|---|---|
| clinic contour | 1.12 | 1.25 |
| T1 | 0.52 | 0.60 |
| T1 tight | 0.52 | 0.62 |
| T1 loose | 0.51 | 0.49 |
| T1 ref0 | 0.54 | 0.69 |
| T2a | 0.53 | 0.70 |
| T2b | 0.54 | 0.58 |
| T2a0 (5 patients) | 0.53 | 0.86 |

The tumor and the markers are not the same object (the markers lie in or near the tumor and the nodes); the 7 patients have contours that move; none of the 17 copied-contour sessions has markers.

### Lung volume and smoothness

- Pearson r of the tracked SI position with the session's lung volume curve over the 10 phases (lung volume from the skin test, every session): median -0.93 for T1, T1 ref0 and T2a (79 sessions each), -0.87 for the clinic contour (62 sessions with a moving contour). In the sessions whose SI range is at least 2 mm (53 for each tracker): median -0.95 for the trackers (3 to 5 sessions with r above -0.5), -0.91 for the contour (41 sessions).
- RMS residual of the SI trajectory from a fit of the mean and the first two harmonics of the breathing cycle (5 parameters for 10 phases): median 0.09 to 0.12 mm for all variants, 0.27 mm for the contour.

### The earlier results with five trackers

`scripts/repeat_prediction_4dlung.py` with a tracker folder and a tag; table by `scripts/summarize_tracker_runs_4dlung.py` (`results/tracker_runs_summary_4dlung.json`). The planned results and all results that do not use the tracker are identical in the five runs; 100 comparisons and 33 correlations were computed in each. Columns: first tracker (T1), phase 0 as reference (ref0), template margins halved (tight), doubled (loose), deformable (T2a). Sessions used: 79, 79, 78, 79, 79.

| Result (tracked SI range) | T1 | ref0 | tight | loose | T2a |
|---|---|---|---|---|---|
| ICC over 13 patients | 0.71 | 0.80 | 0.73 | 0.83 | 0.81 |
| Initial session against the mean of the other patients, difference of mean absolute error (mm), 59 targets | -1.56 (-2.91, -0.14) | -1.39 (-2.80, +0.11) | -1.60 (-2.90, -0.22) | -1.43 (-2.81, +0.02) | -1.38 (-2.83, +0.28) |
| the same, error of the initial session (mm) | 1.85 | 1.71 | 1.89 | 1.64 | 1.78 |
| Mean of earlier sessions, difference (mm), 46 targets | -2.06 (-3.34, -0.84) | -1.89 (-3.21, -0.67) | -2.10 (-3.40, -0.89) | -1.95 (-3.28, -0.71) | -1.97 (-3.32, -0.67) |
| Initial response times later lung volume range (M3 A), difference (mm) | -1.81 (-3.08, -0.63) | -1.72 (-3.02, -0.58) | -1.84 (-3.10, -0.65) | -1.81 (-3.09, -0.63) | -1.60 (-2.94, -0.40) |
| Initial response times later mean skin motion (M3 E), difference (mm) | -1.30 (-2.63, -0.03) | -0.76 (-2.29, +0.81) | -0.90 (-2.49, +0.81) | -0.79 (-2.39, +0.94) | -0.66 (-2.35, +1.13) |
| Line on tumor height for later sessions (M5 D), difference (mm), 46 targets | -0.97 (-2.18, +0.34) | -0.92 (-2.09, +0.37) | -1.09 (-2.27, +0.12) | -1.04 (-2.11, +0.17) | -1.03 (-2.24, +0.26) |
| Trajectory, initial scaled by amplitude against no motion, difference (mm) | -0.72 (-1.18, -0.30) | -0.74 (-1.19, -0.33) | -0.72 (-1.19, -0.29) | -0.80 (-1.27, -0.34) | -0.81 (-1.32, -0.34) |
| Within-patient r, lung volume range | +0.34 | +0.53 | +0.33 | +0.57 | +0.47 |
| Within-patient r, front skin swept volume | +0.41 | +0.37 | +0.26 | +0.40 | +0.41 |
| Within-patient r, mean skin motion | +0.45 | +0.46 | +0.31 | +0.49 | +0.49 |
| Within-patient r, tumor-side lung base shift | +0.18 (p 0.32) | +0.44 (p 0.011) | +0.35 (p 0.09) | +0.42 (p 0.019) | +0.40 (p 0.035) |
| Within-patient r, both-lung base shift | +0.20 (p 0.17) | +0.36 (p 0.017) | +0.34 (p 0.09) | +0.38 (p 0.021) | +0.36 (p 0.036) |
| Within-patient r, tumor height | -0.15 (p 0.15) | -0.25 (p 0.043) | -0.23 (p 0.12) | -0.26 (p 0.056) | -0.18 (p 0.19) |
| Baseline, Spearman tumor height against range (17 patients) | -0.87 | -0.87 | -0.87 | -0.87 | -0.85 |
| Baseline, Spearman tumor-side lung base shift | +0.58 | +0.58 | +0.62 | +0.62 | +0.63 |
| Baseline, leave one patient out, line on tumor height, difference (mm) | -1.57 (-2.67, -0.43) | -1.56 (-2.66, -0.41) | -1.51 (-2.65, -0.34) | -1.64 (-2.67, -0.54) | -1.41 (-2.54, -0.19) |

Intervals are 95 percent bootstrap intervals over patients; the within-patient r of lung volume range, skin swept volume and mean skin motion have permutation p of 0.0058 or less in the first, second, fourth and fifth columns and 0.0195, 0.0223 and 0.0069 in the third. The first tracker's M0 (mean of the other patients) is 3.41 mm against 3.07 to 3.50 mm for the others, partly because the failed session of patient 118 raised the population mean.

## Reading

1. The tracked SI range is reproducible across method, template size and reference phase to about 0.5 mm in the median session, and agrees with gold markers to about 0.5 mm where markers exist. The earlier statement that the tracker is within 0.67 mm of the markers (mean absolute difference of the SI range, taken against the mean of the markers' individual ranges) stands; the same comparison against the range of the mean marker trajectory gives 0.60 mm, and the trajectory comparison 0.52 mm.
2. The contours of the 17 sessions are the phase-0 contour attached to every phase without adjustment, and the images show motion of 4 to 14 mm in 11 of them. The conclusion of `notes/repeat_4dlung.md` that the contour range is a weak measure in these data stands, with the cause now known.
3. In the 17 copied sessions the first tracker's reference phase (50 percent) was not the phase where the contour is right (0 percent), but it changed the range by little (median 0.13 mm); the changes are concentrated in a session that is hard to register (patient 110, 90794490) and in the sessions of patient 118, whose structure sets reference series of other phases.
4. Single registrations fail in some settings (a phase with correlation below 0.3). A minimum correlation per session, as used in the sensitivity analysis of `notes/repeat_4dlung.md`, flags them; a median over settings would remove them but was not done.
5. For the earlier analyses: what rests on tumor height between patients, on the response times the amplitude, and on the within-patient correlation with lung volume and skin amplitude holds with every variant. What does not hold with every variant: the persistence interval of the initial session (the size, 1.4 to 1.6 mm, is stable; the upper end of the interval ranges from -0.22 to +0.28 mm), the skin-based response model, the line on tumor height for later sessions (zero is inside the interval with all five), and the within-patient link of the tumor range to the lung base shift (r +0.35 to +0.44, p 0.011 to 0.09, with the four other trackers; +0.18, p 0.32, with the first, whose failed session in patient 118 weakens it; the sensitivity analysis of `notes/repeat_4dlung.md` that leaves that session out gave +0.40).

## Not supported

- That the tracker is accurate in the 17 copied-contour sessions or in any session of a patient without markers: there is no independent reference there. Agreement between T1 and T2 shows that the result does not depend on the transform model or the template size; both register CT values, so a failure they share (a tumor attached to a structure that moves differently, a sorting artifact in the phase images) would not show.
- That the tracker follows the tumor core rather than its edge or its surroundings in tumors attached to the mediastinum or the chest wall (patients 109, 110, 111, 114): by eye the tissue boundary next to the tumor moves with it, which is what the tracker follows.
- That the tracked motion in the xy plane is accurate: the markers and the profiles check the SI direction only.
- That a deformable tracker is better than the translation tracker: the correlation inside the tumor is higher, the marker agreement is the same.

## Not checked

- T2b (17 sessions) and T2a0 (30 sessions) were not run on all sessions; the analysis of `notes/repeat_4dlung.md` was not repeated with them.
- The 13 sessions looked at are those where methods and contours differ or are extreme; most sessions with agreement were not viewed. I did not measure edge positions in the images.
- The contouring paragraph of the dataset paper was read by a helper from the PubMed Central page (the first 39,942 of 66,639 characters verbatim, which hold that paragraph); I did not read the paper myself, and the helper's statements about repeat sessions are from the paper's table text, which it called hard to read.
- Patient 118 (structure sets reference series of other phases), 110 (90794490, 99144676) and the other sessions with a spread above 2 mm were not resolved.
- A median over tracker settings as the outcome (it would remove isolated failed registrations) and an ensemble with the deformable tracker.
- Whether a tracker with the reference phase chosen from the contours (phase 0 where the contour was copied from phase 0) is better for sessions with moving contours.
- The abstract text of `notes/aapm_abstract_D_draft.md` was not reworded for these results; only its repeat-session section was updated.
