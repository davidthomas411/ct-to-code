# Motion blur, prior diagnostic imaging, and phrasing for publication (December 16, 2026)

Papers read in full text from the PDFs supplied (text extracted with pdftotext; figures not examined):
- Lu W, Parikh PJ, Hubenschmidt JP, Politte DG, Whiting BR, Bradley JD, Mutic S, Low DA. Reduction of motion blurring artifacts using respiratory gated CT in sinogram space: a quantitative evaluation. Med Phys 2005;32:3295-3304. doi:10.1118/1.2074187
- Lin H, Zou W, Li T, Feigenberg SJ, Teo BK, Dong L. A super-learner model for tumor motion prediction and management in radiation therapy: development and feasibility evaluation. Sci Rep 2019;9:14868. doi:10.1038/s41598-019-51338-y

## 1. Lu et al. 2005: what it shows

- Setting: cine CT, couch stationary, 16-slice scanner, 0.5 s rotation, 0.25 s dead time; 100 scans per position for phantoms, 15 for patients. Wedge phantoms moved along the craniocaudal axis at constant 5, 10, 15, 20 mm/s over 3 cm.
- Forward model (their Eqs. 1 to 3): the blur is the shift of the interface during the half rotation that matters for the projection pair. dz = v t, dy = dz tan(alpha), t = 0.25 s, alpha = angle between the motion direction and the slanted surface.
- Measurement (Eqs. 4 to 7): the CT profile across the interface is fit with two error functions; blur d = distance between the 25% and 75% points. Resolution limit: blur under about 1 pixel (0.94 mm) is not measurable.
- Phantom result: d is linear in v and in tan(alpha); the fitted effective time t = 0.242 +/- 0.006 s against the expected 0.25 s; 30 of 32 cases agreed with the model within 1 mm.
- Patients (9 sets, from 6 lung and 3 upper-abdomen patients): blur measured at the lung-diaphragm interface, range 0 to 24 mm in the example case; gating reduced it by 9% to 41% over both lungs. In 3 of the 12 data sets the patient breathed 1.5 breaths or fewer in the 11 s, so no narrow window was possible. Patient blur was not compared with a measured diaphragm speed; the spirometer tidal volume was the surrogate for position.
- Statements useful to us: blur is largest at mid-inhalation or mid-exhalation, where speed is highest, and smaller at the ends of breathing; hysteresis means inhale and exhale scans must be kept apart; they note that diagnostic helical CT is usually acquired in one held breath, while planning CT is free breathing.

What this gives us: a quantitative physical relation, d = v * t_half * tan(alpha), validated on a phantom at constant speed. Inverted, v = d / (t_half * tan(alpha)): blur measures the speed of an interface at the moment it was scanned. It does not give position, amplitude, or phase directly.

Limits for our use:
- Validated for cine mode with a 0.5 s rotation, not for helical scans, current scanners, or breath-hold protocols. t_half must come from the scan (rotation time is in the DICOM header on most scanners); the helical interpolation changes the effective time and was not modeled.
- Speed is zero at the turning points, so no blur means end-inhale, end-exhale, or a breath-hold. The sign of the motion is not in the blur.
- Interface angle alpha must be measured from the image; small alpha makes d small and unmeasurable.
- Constant-speed phantom; patient speed varies through the cycle.

## 2. Lin et al. 2019: what it shows

- 150 consecutive lung cancer patients treated with proton therapy at one institution, 2014 to 2018, retrospective, IRB waiver.
- Inputs: 16 imaging features from the pre-simulation diagnostic CT (free-breathing acquisition, 3 mm slices) and 11 EHR features (Table 1): tumor centroid and edge position relative to the lung apex and the chest wall, lung dimensions in SI, AP, LR, target and contralateral lung volume, GTV volume, GTV density, density of tissue around the GTV, target lung density, tumor contact with chest wall; age, weight, respiratory rate, pack-years, stage, lung side, lobe, performance status. The imaging features were extracted by hand (stated as a limitation).
- Targets: tumor motion range in SI, AP, LR from the institution's 4DCT motion evaluation records, cross-checked by two physicists.
- Model: super-learner of random forest, MLP, LightGBM and XGBoost; XGBoost recursive feature elimination (12 of 27 features for SI, 17 for AP and LR); feature selection and hyper-parameter tuning inside the training data.
- Validation: ten repeated random splits, each with 10% (15 patients) held out; five-fold cross-validation inside the training set. No external validation. The ten test sets overlap across rounds.
- Results: SI MAE 1.23 mm, RMSE 1.70; AP 0.81 and 1.19; LR 0.70 and 0.95. 95th percentile error 2.51 (SI), 2.10 (AP), 1.65 (LR) mm; 99th 3.50, 3.81, 2.35 mm. Imaging features ranked above clinical ones. Top SI features: lung SI dimension and tumor centroid distance to the apex. Top AP features: tumor edge distance to chest wall and contralateral lung volume. Top LR: tumor centroid distance to the chest wall and GTV density.
- Proposed workflow (their Fig. 4): predicted motion under 8 mm leads to passive management, otherwise active management (breath-hold or compression) before the 4DCT.
- Stated limitations: manual features; error near the 8 mm threshold changes the decision (a prediction of 7.5 for a true 8 mm); plan to add uncertainty.

Not in the paper (as read): the distribution of the true ranges, so the MAE cannot be compared with a mean-value predictor; any baseline model; external data; any image-blur or artifact feature; per-patient trajectories or ITV.

## 3. How the two fit with what we are building

- Lin shows that a non-4D CT already carries information on motion range, through anatomy (tumor position in the lung, lung size) and a few clinical numbers. Our anatomy program and the physical response model (notes/physical_parameters.md) are a mechanistic version of the same information, and the Lin feature set is the baseline to beat.
- Lu gives a physical way to read motion evidence directly from the pixels. Blur is a measurement of speed at the scanned instant, and is the only motion-specific information a single free-breathing scan carries (besides slice-to-slice discontinuities).
- Combining: anatomy gives how far a tumor moves for a given diaphragm excursion; blur and prior scans give evidence of the patient's own excursion and speed. Neither paper has both.

## 4. How multiple prior scans could carry motion information (hypotheses, none tested)

Per scan, features that could be extracted:
1. Blur d at the diaphragm dome, at the tumor edge, and at the heart border, with the local angle alpha and the scanner rotation time: gives speed v at the scanned moment (Lu).
2. Diaphragm dome height relative to the spine (rigid frame), and lung volume: gives the position in the breathing range at the scanned moment (and, for a breath-hold scan, the breath-hold depth).
3. Discontinuity of the diaphragm or tumor between slices in a helical or multi-position scan (the 4DCT artifact score literature measures this at couch junctions): gives displacement over the time between slices.

Across scans of one patient (PET/CT, prior chest CT, simulation CT, cone-beam CT):
- The spread of dome height over free-breathing scans estimates the tidal range, if enough scans are free breathing; breath-hold scans give inspiration depth instead.
- The largest speed seen gives v_max; for sinusoidal breathing with period T and peak-to-peak amplitude A, v_max = pi A / T, so A = v_max T / pi. T could come from the EHR respiratory rate (also a Lin feature). This is an assumption: real breathing is not sinusoidal and rate varies.
- The sign of motion is not given by blur; direction needs slice-to-slice information or a breathing trace.

Why this may fail (to be tested before it is claimed):
- Most diagnostic chest CTs are breath-hold on fast scanners; their respiratory blur may be below 1 pixel. With Lu's relation, at 10 mm/s and t = 0.25 s the interface shift is 2.5 mm times tan(alpha); at t = 0.14 s (a 0.28 s rotation) it is 1.4 mm times tan(alpha); small at shallow angles.
- Free-breathing images in a PACS are mainly the CT of PET/CT (acquired during shallow breathing; attenuation-correction studies report errors at the lung-diaphragm interface from the fast CT, in search results not read in full), CT-guided procedures, scans with failed breath holds, simulation CT, and cone-beam CT.
- Session-to-session variation in a patient's breathing may exceed what a prior scan can predict. This is measurable on 4D-Lung, which has repeat 4DCT in 13 or 14 of 20 patients: the within-patient spread of tumor range across sessions is a ceiling for any predictor based on earlier scans.

## 5. Public data pairing 4DCT with prior diagnostic imaging

Searched (web, three queries, TCIA collections page not browsed directly): none found.
- TCIA 4D-Lung: 20 patients, planning and weekly 4DCT and 4DCBCT with tumor contours; no prior diagnostic CT or PET/CT listed (modalities CT and RTSTRUCT). Useful for repeat-session variability and for the response model.
- TCIA NSCLC-Cetuximab (RTOG 0617): 490 subjects with CT, RTSTRUCT, RTDOSE, RTPLAN (a February 2022 table); whether 4DCT is included was not checked.
- A 43-patient set from CHRU (primary tumors and lung metastases, 30 with two 4DCT): public availability not established.
- Not checked: LCTSC, SPARE challenge, POPI.
- Diagnostic and PET/CT collections exist on TCIA (for example NSCLC Radiogenomics, Lung-PET-CT-Dx), and NLST has serial low-dose CT, but none of the results linked these patients to a 4DCT; I did not verify each collection.

Conclusion: the paired data needed for the PACS idea most likely exist only inside an institution. A cohort query that would show whether it is feasible (to be run by someone with PACS access and IRB approval):
- Patients with a lung radiotherapy course that has a 4DCT and a tumor or ITV contour.
- At least one earlier chest CT or PET/CT of the same patient, before simulation, with the series kept in PACS.
- Counts by prior modality (diagnostic CT, PET/CT CT, cone-beam), slice thickness, scanner model and rotation time (DICOM tag for rotation time where present), and whether the prior was free breathing (usually not coded; PET/CT is a proxy).
- The number of patients with 2 or more priors.

## 6. Phrasing the outputs for publication

Take the form of Lin et al. and add what is missing there.
- Output: predicted tumor motion range per axis (SI, AP, LR) in mm with an interval, and a flag for motion above a threshold (Lin used 8 mm; the threshold should be a stated parameter), before a 4DCT is acquired. State it as a triage or pre-simulation estimate; do not state it as a replacement for 4DCT or as an ITV.
- Report: MAE and RMSE per axis, 95th and 99th percentile error, fraction within 2 mm (as Lin), sensitivity and specificity for the threshold, and calibration of the interval.
- Baselines in the same table: population mean range; regression on tumor position in the lung and diaphragm excursion (the Liu et al. relation); a re-implementation of the Lin feature model on our data; then ours with anatomy only, anatomy plus physical response, and anatomy plus prior-scan evidence (blur, dome height). Without the mean baseline, an MAE cannot be interpreted.
- Validation: patient-level splits only, nested feature selection, an external institution or an external public set (4D-Lung) for the final number; repeated splits reported as repeated splits.
- Ground truth: state how the range was measured on the 4DCT (centroid or contour extent, which phases) and its uncertainty; for 4D-Lung, contours were propagated by registration then edited, so the contour trajectory carries some error (size not stated in the paper text read).
- Claims to avoid: "predicts the ITV", "replaces the 4DCT", "physics-based" for the data-driven parts. Claims that fit: the response model is a mechanistic description with bounded physical constants (notes/physical_parameters.md); the evidence from prior scans is extracted by a stated physical relation (Lu) and is tested separately for added value.
- Report negative results: if blur adds nothing over anatomy, say so.

## 7. Proposed order of work

1. Obtain the institutional cohort counts (section 5). Without paired data, the blur and multi-scan claims cannot be tested.
2. On 4D-Lung: tumor ranges from the contours, within-patient session variability (ceiling), anatomy-only and anatomy-plus-physics predictors against the mean and Lin-type baselines.
3. Blur estimator: implement d from edge profiles (two error-function fit, 25% to 75%) with the angle alpha and rotation time; test first on free-breathing or cine scans with a breathing trace (institutional), since no public data with a trace was found. A simulated blur from 4DCT phases would only test the code, not the claim, and would not be shown as a figure.
4. Multi-scan aggregation on the institutional cohort, scored against the 4DCT.

## Sources
- Lu 2005 and Lin 2019, PDFs supplied; Lin also at https://pmc.ncbi.nlm.nih.gov/articles/PMC6795883/
- TCIA 4D-Lung: https://www.cancerimagingarchive.net/collection/4d-lung/ ; Hugo et al.: https://pmc.ncbi.nlm.nih.gov/articles/PMC5912888
- 4DCT artifact severity from diaphragm discontinuity at couch junctions: https://www.osti.gov/biblio/22317948 (abstract only)
- PET/CT attenuation-correction motion artifacts at the lung/diaphragm interface: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5718739/ (search result, not read)
