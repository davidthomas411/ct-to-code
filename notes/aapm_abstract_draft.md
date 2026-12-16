# AAPM abstract, first draft (December 15, 2026)

Deadline: January 26, 2027. The length limit and figure rules of the AAPM submission page were not checked; this draft is about 330 words and should be trimmed to the limit. Square brackets mark numbers that need the 10-case runs. Every other number was printed by a run on DIR-Lab COPDgene case 1, except where "10 cases" is stated. DIR-Lab images cannot be shown in the abstract without permission.

## Title options

1. A patient-specific anatomy program for thoracic CT: primitives, materials and a kinematic tree
2. Writing a thoracic CT as a physical program: reconstruction and breath-hold motion with interpretable parameters

## Purpose

To test whether a thoracic CT can be written as a compact program of anatomical primitives, each with a material and a place in a kinematic tree, that reproduces the scan and explains a second breath-hold with a few interpretable parameters.

## Methods

Expiration and inspiration breath-hold CT pairs from DIR-Lab COPDgene (10 cases; programs built for [N] cases). The program has: a skin contour (radial Fourier series per axial slice), lung and lobe surfaces (spherical harmonics), ribs (tubes with elliptic cross-sections and one hinge joint each), vertebrae (ellipsoids), and a pulmonary vessel tree (rooted branches whose radius is read from the CT boundary and was tested on a phantom of known radii). Each structure carries a material (mean and SD of HU from TotalSegmentator labels). Local expansion J was computed from a registration field and, independently, from CT density under mass conservation. Rib motion was fitted as one hinge angle per rib after a rigid spine fit. Lung sliding was measured as the tangential motion of the lung against the nearest rib at the pleura. Scores: Dice per structure, HU R2 over the body when the program is drawn back, and error on the 300 landmarks.

## Results

Case 1: about 99,000 numbers describe 3.4 million body voxels. Median Dice was 0.987 for the skin contour, 0.945 for lung and lobe surfaces, 0.80 for ribs and 0.82 for vertebrae. Drawn back, the program reproduced the CT with R2 0.69 over the body (RMSE 219 HU). Vessel radius error on a phantom was at most 0.31 mm (earlier scale-based method: -1.08 to +0.58 mm); three touching 3 mm vessels were recovered as three tubes. One hinge angle per rib reduced the median rib centerline distance to the inspiration rib from 24.4 to 7.6 mm. Across 10 cases the lung volume ratio ranged from 1.25 to 2.06; predicting inspiration density from expiration density and J had a median error of 92.3 HU with no change, 28.1 HU with mass conservation and 22.4 HU with a fit on the other nine cases. At the pleura the lung slid a median 13.7 mm along the chest wall while normal motion agreed within 2.1 mm. Lung motion was computed from the programs alone, with no CT intensities and no registration field: each lobe as a linear-elastic body whose boundary slides onto the inhale lobe surface, and matched exhale and inhale vessel trees. Over the 10 COPDgene cases the median landmark error (median over cases of each case's median) was 22.8 mm without registration, 5.8 mm for the elastic per-lobe model, 3.7 mm with vessel-tree matching, and 1.5 mm for the GPU deformable registration. The elastic per-lobe model, unchanged, on the 10 DIR-Lab 4DCT cases (T50 to T00, tidal breathing) gave 2.3 mm against 6.8 mm without registration. Predicting the inhale motion without any inhale lung surface or vessel tree, from the exhale scan and one number (the lung volume change) with a population atlas of displacement fields learned from the other cases, gave 13.4 mm (COPDgene) and 3.2 mm (4DCT), against 22.8 and 6.8 mm unregistered; the mean displacement field of the other cases with no observed number gave 13.6 and 3.5 mm, so the volume number added 0.2 mm or less; a model trained on one breathing regime did not carry over to the other. Across the intermediate 4DCT phases (T00 to T40 against T50) the volume-only atlas stayed within 0.6 mm of the elastic model and both stayed between 1.4 and 2.6 mm. Physical consistency of the elastic field against the registration field (10 COPDgene cases, medians over cases): mean J over the lung differed from the measured lung volume ratio by 0.03 (registration 0.04); predicting inhale density from exhale density with mass conservation lowered the median error from 83 HU (no change) to 18 HU (elastic J) and 15 HU (registration J), but one J for the whole lung, set to the measured volume ratio, gave 17 HU; the elastic field folded (J at most 0) in a median 0.15% of lung voxels (largest 0.95%), the registration field in none; regional J correlated 0.34 between the two. [All-case program results.]

## Conclusion

A thoracic CT can be written as a program of about 10^5 numbers that draws back to the scan and carries interpretable motion terms (rib hinges, lung expansion, pleural slip). Given the observed inhale lobe surfaces and vessel trees, registration through the program reaches 3.7 mm median landmark error on COPDgene (deformable registration 1.5 mm) and 1.84 mm on 4DCT (CT-native vessel matching, median over 10 cases, against 6.77 mm unregistered). Predicting the second scan from one scan is weaker (13.6 mm on COPDgene and 3.5 mm on 4DCT with the mean displacement field of other patients; 13.4 and 3.2 mm when the lung volume change is also given), so the program as built does not replace a 4DCT or a deformable registration, and tumor motion and margins were not tested. The lung volume change and mass conservation are reproduced; regional expansion and folding are not yet consistent with the registration field. The diaphragm, density-gradient and viscous terms and tumor data are the next step.

## What each number came from

| Number | File |
|---|---|
| 98,970 numbers; R2 0.693, RMSE 219.0 HU; 3,447,076 body voxels | results/copd_01_exp_full_recon_lungsh_k10.json (numbers: contour 1,050, ribs and vertebrae 12,804, other bones 14,844, vessel tree 69,908, lung polynomial 20) plus 2 x 172 lung surface numbers |
| Dice 0.987 (contour, 10 mm knots, 16 harmonics) | results/copd_01_exp_body.json |
| Dice 0.945 (lung and lobe surfaces, degree 12, median) | results/copd_01_lungsurface.json |
| Dice 0.802 ribs, 0.815 vertebrae | results/copd_01_skeleton_exp.json |
| Vessel radius errors | results/radius_phantom.json |
| 24.41 to 7.62 mm | results/copd_01_skeleton_hinge.json |
| Volume ratios, density errors | results/density_vs_J.json (10 cases) |
| Slip 13.74 mm, normal mismatch 2.1 mm | results/copd_01_pleura.json |
| Landmark errors 22.79, 5.77, 3.71, 1.52 mm (10 COPDgene cases) | results/fem_copd_NN.json, results/copd_NN_vessel_match.json |
| 4DCT 6.77 to 2.28 mm (10 cases, TotalSegmentator lobes) | results/fem_d4_caseNN.json |
| 4DCT CT-native rerun, 10 cases: surface FEM 3.08, vessel matching 1.84 mm; leave-one-phase-out 1.42 (volume) and 1.10 mm (volume plus airflow); loop width T20 vs T80 2.29 mm | results/agy_xcheck/summary.json (scripts/xcheck_agy.py) |
| Phases T00 to T40 against T50: 2.46, 2.60, 2.21, 2.08, 1.58 mm (elastic); atlas 3.08 to 1.40 mm | results/phase_analysis.json |
| Prediction from volume change: 13.4 mm (COPDgene), 3.2 mm (4DCT), leave one out; with no number (mean field): 13.56 and 3.45 mm | results/lung_predict_fem.json, results/lung_predict_fem_nodriver.json |
| Physical consistency, 10 COPDgene cases: J-minus-volume-ratio 0.027 (elastic) and 0.036 (registration); density error 82.6 (none), 15.0 (registration J), 17.9 (elastic J), 16.9 HU (one J = volume ratio); J at most 0 in 0.147% (elastic, largest 0.95%) and 0% (registration) of lung voxels; regional J correlation 0.34 | results/physical_check.json (scripts/physical_check.py) |

## Open before submitting

- Decide the single motion pipeline for the abstract: CT-native (agy; 1.84 mm on 4DCT, no TotalSegmentator) or TotalSegmentator lobes (2.27 mm). The CT-native one has COPDgene numbers only from vessel matching (3.71 mm); its COPDgene program has not been run end to end.
- Hysteresis: the airflow term lowers the leave-phase-out error from 1.42 to 1.10 mm in all 10 cases, but against tracked fields, not landmarks; landmarks exist at T00 and T50 only. State it as a fit to tracked motion.
- Programs, Dice and landmark errors for all 10 cases (now one case).
- Motion: the program-based registration is at 3.7 mm (COPDgene) and 2.3 mm (4DCT). Say plainly that the sliding targets are observed inhale surfaces. The prediction version (exhale plus a few parameters, learned correction: 4.8 mm leave-one-out) is weaker.
- Novelty wording: SMPL-family fits to CT with bones and organs (BOSS, a 2026 digital twin), vessel-tree registration and 5DCT exist (notes/literature.md). The claim is the tissue layer (materials, density, expansion, slip) on a kinematic tree, scored on the same scans.
- Figure with permission to show DIR-Lab images, or a figure from other data.
- AAPM length limit, figure rules, co-author review.

## What the abstract can and cannot claim (December 16, 2026)

Supported by runs on this computer:
- A CT can be written as about 10^5 numbers that draw back to the scan (R2 0.69 on case 1), with interpretable motion terms.
- Given the observed inhale surfaces or vessel trees, the program explains breath-hold motion to 3.7 mm (COPDgene) and 1.84 mm (4DCT, CT-native), with no CT intensities in the motion step.
- The elastic lung reproduces the global volume change, and mass conservation holds.

Not supported:
- "Predicts motion": from the exhale scan and the volume change the error is 13.4 mm (COPDgene, against 22.8 unregistered) and 3.2 mm (4DCT, against 6.8). The atlas that does this is a regression on displacement fields, not a mechanism, and the mean field of other patients alone (no number) gives 13.56 and 3.45 mm, so the volume number contributes almost nothing.
- "Replaces a 4DCT": the same prediction leaves about half of the tidal displacement; the models were fit or checked on 10 patients, at two phases for landmarks; irregular breathing and hysteresis are not covered; hysteresis is checked against tracked fields only.
- "Predicts tumor motion or ITV margin": no tumor appears in any scan used; the landmarks are vessel and airway points; no ITV was defined or compared. A margin needs the tumor trajectory over the cycle to about 1 to 2 mm.
- "Physically consistent": the elastic field folds in a median 0.15% of lung voxels, its regional expansion correlates 0.34 with the registration field, and one uniform J equals it on density error (17 against 18 HU).

What would support a tumor claim: a 4DCT set with tumor contours in every phase (for example the TCIA 4D-Lung collection; availability, size and contours not checked), the model driven by one phase plus its few parameters, and ITV (union over phases) from the model against ITV from the contours, scored by Dice, volume ratio and per-axis margin error against a fixed population margin as the baseline.
- Physics evidence added December 16, 2026 (notes/physical_parameters.md sections 6 to 9): the sliding elastic solve's gain comes from the tangential slip; against a regularized surface registration (TPS-ICP) the homogeneous elastic model has no advantage (5.77 against 5.36 mm, COPDgene); density-dependent stiffness (softer where denser, n = -2) lowers the COPDgene error to 4.81 mm and raises regional J agreement from 0.34 to 0.45, with n chosen on the same 10 cases, but it does not help on the 4DCT cases (2.54 against 2.27 mm). State physics claims at this level, not as validated mechanism.
