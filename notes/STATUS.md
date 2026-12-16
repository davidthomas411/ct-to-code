# CT-to-code: status

Updated December 16, 2026. Numbers are medians over cases of per-case medians unless stated. Evidence files are in results/ (not tracked) or notes/.

## Done

| Status | Item | Result | Evidence |
|---|---|---|---|
| Done | Anatomy program from chest CT | About 97,000 to 99,000 numbers per COPDgene case; Dice skin 0.987, lungs 0.945, ribs 0.80, vertebrae 0.82; drawn back R2 0.69 (case 1) | results/copd_01_*.json; README |
| Done | Batch runner and server driver | One scan in about 160 s with masks supplied; resumable; features equal the single-scan pipeline for ribs, vertebrae, lungs on case 2. Not run on the server | scripts/batch_phantom.py, scripts/server_run.sh |
| Done | Breath-hold motion given the observed inhale surfaces | COPDgene 22.8 mm unregistered, 5.8 elastic, 3.7 with vessel matching, 1.5 GPU registration. 4DCT 6.77 unregistered, 1.84 CT-native vessel matching | results/fem_copd_NN.json, results/agy_xcheck/summary.json |
| Negative | Prediction of motion from one CT | Mean field of other patients 13.56 mm (COPDgene), 3.45 mm (4DCT); adding the lung volume change improves by 0.2 mm or less | results/lung_predict_fem_nodriver.json |
| Negative | Phase from one image by lung size | Cycle-position error 0.30, the same as predicting the mean; with the patient's own range 0.094 | results/phase_from_image.json |
| Mixed | Physical consistency of the elastic field | Mean J matches volume ratio (0.03); density error 83 to about 18 HU, but one uniform J gives 17 HU; folds in 0.15% of lung voxels; regional J correlation 0.34 | results/physical_check.json |
| Mixed | Poisson ratio inside literature range | 0.40: density error 15.7 HU (from 17.9), landmark error 6.5 mm (from 5.8); 0.49 degrades everything | results/physical_check_nu0*.json |
| Done | Interpolation control | Smoothed thin-plate fill of the same boundary displacements 5.84 mm against 5.77 elastic; without the tangential slip 18.6 mm: the gain comes from the sliding at the boundary | results/interp_control_*.json |
| Done | Surface-correspondence control | Radial correspondence 6.82 mm (COPDgene), 2.91 (4DCT) against 5.77 and 2.29 elastic; elastic lower in 19 of 20 cases, by about 1 mm | results/surface_corr_*.json |
| Done | Population model, first version | 9 cases, 4,370 numbers, PCA; held-out error falls most for vessel summary and skin, little for lungs; no sampling or realism test | results/population_pca2.json |
| Done | Literature and planning notes | Lu 2005 and Lin 2019 read; 4D-Lung reviewed; parameter map with bounds; triage sample sizes (about 800 for a deployable classifier, 100 for a pilot) | notes/*.md |
| Done | Merged agy branch (6412469, 5616ab7) | Physical vessel brightness; whole-body CT rendering R2 0.906 on T00 and 0.881 held-out T50 (4DCT, fitted on T00); WEPL median error 1.20 mm; held-out hysteresis test (airflow term wins 9 of 10 cases); surrogate-to-3D-motion 8.46 to 3.72 mm. Their numbers were not rerun here | commit 694f029; README sections of that branch |
| Mixed | Density-dependent E (E ~ density^n) | Stiffer where denser (n > 0) is worse on every measure; softer where denser (n = -2, consistent with moduli rising with inflation) improves landmark error 5.77 to 4.81 mm, regional J correlation 0.34 to 0.45, better than uniform J in 7 of 10 cases; n = -2 chosen in every leave-one-case-out fold. With nu = 0.40: 6.52 to 5.53 mm. On 4DCT (tidal strain) it does not replicate: n = -2 gives 2.54 mm against 2.27 homogeneous, leave-one-case-out picks n = 0 in every fold; the effect is so far a COPDgene finding | notes/physical_parameters.md section 7; results/fem_copd_NN_nm2.json |
| Mixed | Stronger competitor: TPS-ICP surface registration | COPDgene 5.36 mm against 5.77 homogeneous elastic (ICP lower in 7 of 10); 4DCT equal at 2.30; the earlier 1 mm advantage was against the weak radial competitor only. Elastic n = -2 (4.81) beats ICP in 7 of 10, margin 0.37 mm, both choices made on the same cases | notes/physical_parameters.md section 8; results/tps_icp_*.json |
| Positive | Poisson ratio at tidal strain; bounded fit | 4DCT: nu 0.30 2.27, 0.40 2.29, 0.45 2.50 mm (literature nu costs nothing at tidal strain; costs 0.75 mm on COPDgene). Literature-bounded fit (nu 0.40, n = -2) 5.53 mm against 4.81 unrestricted | notes/physical_parameters.md section 9 |
| Done | 4D-Lung baseline set: 20 sessions downloaded and read | Contours fall on the expected tissue by mean HU (checked on one session). 19 of 20 sessions have tumor contours edited on at least 5 phases (112 has 9 identical copies, motion 0.0 is an artifact). Tumor SI peak-to-peak range: median 4.5 mm, IQR 2.3 to 5.8, max 11.3; 1 of 19 at 10 mm or more. Contour range against fiducial markers (7 patients): mean absolute difference 1.32 mm, correlation 0.80 | scripts/fourdlung.py, scripts/fourdlung_batch.py; results/fourdlung_summary.json |
| Negative | Step 2: anatomy plus physics without a driver (4DCT, leave one case out) | Mean field 3.45 mm; elastic lung under the atlas normal motion 5.09; under the full atlas boundary motion 3.30 (0.15 mm gain). Best single amplitude scale per case ranges 0.3 to 1.6; with it known exactly the error is 2.90 mm | notes/physical_parameters.md section 10; results/lung_predict_atlasfem_d4.json |
| Negative | Amplitude of the mean motion from exhale-scan anatomy (4DCT, leave one case out) | Lung volume, height, depth, width: correlations with the best amplitude factor +0.17, +0.06, +0.31, +0.45; held-out error 3.44 to 3.84 mm against 3.45 unscaled. No size number predicts the amplitude (10 cases) | notes/physical_parameters.md section 11 |
| Reviewed | agy 4DCT viewer (3-up real, build-up, rendered; residual; scorecard) | Helpful for explaining the representation to people; see notes/agy_viewer_review.md for what to change before it is used as evidence. Change list for agy committed as notes/for_agy.md (agy gets it by pulling main) | notes/agy_viewer_review.md |
| Done | Skin shape against lung volume and type (after Tsoli et al. 2014), DIR-Lab 4DCT 10 cases x 10 phases | Front skin motion is linear in lung volume within a patient (R2 0.88 per pixel, leave one phase out; 0.98 for the swept volume) but carries a median 13% of the lung volume change (slope 0.014 to 0.237); one slope for all patients errs 32% of range, the patient's own 11%. No skin-derived breathing type was stable against the internal measure of diaphragm motion (the two internal measures disagree, r 0.00); skin numbers did not beat the mean field for internal motion (3.75 to 3.99 against 3.45 mm). The scans end within 32 mm of the lung base, so the abdominal wall is not seen; the 4D-Lung version (abdomen included) is running | notes/skin_volume_test.md; results/skin_volume.json, results/skin_volume_internal.json |

## In progress

| Status | Item | Detail |
|---|---|---|
| Running | Batch runner on the 20 4D-Lung baseline sessions (end-exhale phase), in WSL with TotalSegmentator on the GPU | Started 16:29; 2 workers; first two scans done in 554 s and 638 s each; the rest pending. Files are copied to C: because WSL does not see the D: drive. Success rate and timing to be read from the summary when it ends |
| Running | Skin and volume extraction on 4D-Lung (20 patients x 10 phases; abdomen is inside the scan) | scripts/skin_volume_extract_4dlung.py, about 35 s per phase scan, 2 workers; then the same tests as the DIR-Lab run |

## Next

| Order | Item | Needs |
|---|---|---|
| 1 | Test whether the heterogeneous elastic model's advantage over TPS-ICP survives with n and the ICP smoothing fixed in advance (needs held-out data; 4DCT says it does not carry over) | Code only |
| 2 | Add vessel and fissure constraints to the non-physical competitor, to compare with the vessel-matching pipeline | Code only |
| 3 | 100-scan batch run for failure rate and timing | GPU server access (you) |
| 4 | 4D-Lung: repeat sessions (another 62 sessions, about 36 GB) for within-patient variability; anatomy-only predictor of tumor range against mean and location baselines on the 19 usable baselines (a 10 mm endpoint has only 1 positive here, so use the continuous range) | Your approval to download the repeat sessions; code |
| 5 | Tumor displacement: physics against location regression on 4D-Lung | Item 5 |
| 6 | Fix case 10 skeleton failure; sample and check phantoms from the population model | Code only |

## Needs you

| Item | Why |
|---|---|
| Choose the abstract: B (what the physics adds, with the program as setup) recommended; see notes/aapm_options_and_plan.md | Sets the next two weeks |
| Clinic counts: 4DCT patients, contours, repeats, rate above 10 mm; which 4DCT is stored for repeated patients | Sets the sample size and whether positives exist in the stored data |
| Server access or a run of scripts/server_run.sh | Failure rate and timing of the batch runner on many scans |
| Abstract scope: program and motion explanation (supported) with triage as outlook | Decides what the January 26, 2027 abstract states |
| Permission to show DIR-Lab images; AAPM length and figure rules; co-author review | Abstract submission |
