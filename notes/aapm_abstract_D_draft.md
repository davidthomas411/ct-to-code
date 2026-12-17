# AAPM abstract, option D: patient-derived phantoms at scale (draft, December 16, 2026)

Deadline: January 26, 2027. The AAPM length and figure rules were not checked; the abstract body below is about 300 words. Square brackets mark numbers that the 20-scan and 100-scan server runs must supply. Every unbracketed number was printed by a run on this computer. DIR-Lab images cannot be shown without permission; the figure should use other data or plots of numbers.

## Title options

1. Converting clinical thoracic CT scans into parametric phantoms: an automated pipeline and a population model
2. Patient-derived computational phantoms from routine CT: a fast pipeline with exact labels, materials and a kinematic tree

## Purpose

To test whether routine thoracic CT scans can be converted automatically, in minutes per scan, into computational phantoms that carry exact structure labels, tissue materials and a kinematic tree, so that in-silico studies can use many real patient anatomies instead of a few hand-built ones.

## Methods

Each CT is segmented with TotalSegmentator and written as a program: skin contour (radial Fourier series), lung and lobe surfaces (spherical harmonics), ribs (tubes with elliptic sections and one hinge joint each), vertebrae and other bones (ellipsoids and tubes), and a rooted pulmonary vessel tree (radius read from the CT boundary). Each structure has a material (mean and SD of HU). A batch runner processes scans from a manifest, resumes after failure and records the status and timing of each stage. It was run on [N] scans from [source: TotalSegmentator dataset / DIR-Lab / 4D-Lung]. Fidelity was scored by drawing the program back to the CT (HU R2 over the body), Dice per structure, and water-equivalent path length (WEPL) error along beam rays. A fixed-length description of each program (4,370 numbers) was analyzed with PCA, and held-out scans were reconstructed from the leading components.

## Results

The pipeline completed [x]% of [N] scans, at [y] min per scan on [hardware]. The program has about 10^5 numbers per scan (case 1: 98,970 numbers for 3.4 million body voxels). On case 1, Dice was 0.987 (skin), 0.945 (lungs and lobes), 0.80 (ribs) and 0.82 (vertebrae), and the program redrawn as a CT had R2 0.69 over the body. Across [N] scans, median [Dice, R2] was [..]. On the 10 DIR-Lab 4DCT cases, the median WEPL error was 1.20 mm (pipeline of a second tool; not rerun here). Over nine COPDgene cases, five principal components held 0.907 of the variance of the 4,370-number description, and the leave-one-out error of the vessel block fell to 0.47 of the error of the mean program with five components. Programs for the [M] scans reproduced the expiration-to-inspiration breath-hold motion with one elastic model: median landmark error 5.8 mm against 22.8 mm unregistered (COPDgene, 10 cases) and 2.3 mm against 6.8 mm (4DCT, 10 cases).

## Conclusion

A routine thoracic CT can be converted to a phantom with exact labels, materials and a kinematic tree, automatically, in [y] min per scan. [N] phantoms were produced with [x]% success. The population description captures most anatomical variance with a few components, but it was fit to nine cases, and new phantoms sampled from it were not yet checked for realism [update after the check]. The phantoms are an approximation of the source CT (R2 0.69 on case 1), and the sliding elastic motion model is less accurate than deformable registration (5.8 against 1.5 mm).

## What each number came from

| Number | File |
|---|---|
| 98,970 numbers, R2 0.693, Dice 0.987, 0.945, 0.80, 0.82 | results/copd_01_exp_full_recon_lungsh_k10.json, copd_01_exp_body.json, copd_01_lungsurface.json, copd_01_skeleton_exp.json |
| PCA, 9 cases: cumulative variance 0.404, 0.626, 0.762, 0.862, 0.907; vessel block ratio 0.47 at K=5 | results/population_pca2.json |
| Landmark errors 22.8, 5.8, 2.3, 6.8 mm | results/fem_copd_NN.json, results/fem_d4_caseNN.json |
| WEPL 1.20 mm | second tool's result, not rerun; see notes/status.json |
| Timing, success rate, fidelity over [N] scans | to come from results/batch_* of the server run |
| Tumor range against skin and lung-volume measures, 19 4D-Lung patients: Spearman +0.14, −0.14, +0.51 (n 16); leave-one-out error 2.39 mm for the mean of the others; tumor-side base shift +0.62 (exploratory) | results/tumor_range_4dlung.json; notes/tumor_range_4dlung.md |
| Repeat 4DCT sessions (13 patients, 80 sessions): tumor SI range from an earlier session 1.50 mm against 2.44 mm for the mean of the other patients (clinic contours, 11 patients, 43 sessions); 1.85 against 3.41 mm with the range tracked in the images (13 patients, 59 sessions; exploratory); tracker 0.67 mm and contours 1.32 mm from gold markers (7 patients) | results/repeat_prediction_4dlung.json; notes/repeat_4dlung.md |
| Pilot batch, 20 4D-Lung baseline scans: 19 of 20 completed on the first pass, 20 of 20 after one fix; median 444 s per scan (first-pass 19) | run folder `C:\Users\david\Documents\Thomas-lab\ct-to-code-run\out` (`summary.csv`, `scans/*/status.json`); not under version control |

## Pilot batch run (December 16, 2026): 20 4D-Lung baseline scans on a laptop

What was run: `scripts/batch_phantom.py`, 2 scans in parallel, one TotalSegmentator job at a time on one NVIDIA RTX 4060 (8 GB), WSL, input DICOM series of the 50% phase of the 20 baseline sessions (3 mm slices, 0.98 to 1.16 mm in plane, 231 to 447 mm in z). Another job (the skin extraction of note `skin_volume_test.md`) ran on the same machine and competed for CPU and disk, so the times are not those of an idle machine.

- Completion: 19 of 20 scans produced the full 4,370-number description on the first pass. Scan 109 failed in the skeleton stage: its right 12th rib mask is one 144-voxel blob with no usable centerline. After the fix (commit f97f392: the rib is left out and its numbers are NaN) the scan completed, so the rate is 95% on the first pass and 100% after one code change. "Completed" means every stage ran and wrote its output; it does not mean the fit is accurate.
- Time per scan, 19 first-pass scans: median 444 s, mean 457 s. Stage medians: masks (TotalSegmentator) 157 s, vessel filter 116 s, vessel tree 51 s, skeleton 37 s, bones 31 s, HU classes 24 s, features 7 s. Wall time for all 20 scans: 1.3 h, about 3.9 min per scan of throughput with 2 scans in parallel. The rerun of scan 109 took 196 s (masks cached; the first attempt had taken 326 s before it failed).
- Missing parts in the 20 programs: 11 scans have at least one rib missing (mean 5.0% of the 24 ribs, about 1.2 ribs per scan), 2 scans have a vertebra missing (mean 1.7% of the 12 thoracic vertebrae in the feature vector); no scan is missing skin, lungs, vessels or materials.
- Not checked on these 20 scans: fidelity (Dice, R2, WEPL), the accuracy of the vessel and rib programs, the DICOM-to-working-grid conversion beyond the orientation check, and whether 3 mm slices are enough for the vessel tree (the working grid is 2 mm in z).

## Open before submitting

- The server runs supply the bracketed numbers; without the 100-scan run, only one-case fidelity and nine-case PCA can be stated.
- Realism check of sampled phantoms does not exist yet; a rendering from the 4,370-number description back to a CT does not exist either (the description is a summary of the program, not an invertible code).
- Case 10 skeleton fit fails; report as an exclusion with the rate.
- Source dataset and its license for redistribution of derived phantoms.
- WEPL from the second tool: either rerun in this repository or state as a cross-check.

## Synthetic motion test (December 16, 2026; scripts/synth4d_test.py, results/synth4d.json, gitignored)

Generator: mean displacement field of the other cases in the dataset plus draws along their first 5 modes (Gaussian scores with the training variances); leave one case out; 100 draws per case; landmark error, median over cases. COPDgene uses the registration field as the training field; 4DCT uses the per-lobe FEM field (a model field, not measured). Single phase pair only (exhale to inhale, or T50 to T00); no time series, no hysteresis, no tumor.

| Median over cases | COPDgene (10) | 4DCT (10) |
|---|---|---|
| No motion | 22.79 mm | 6.77 |
| Mean field (no draw) | 12.66 | 3.45 |
| Random draw, median | 15.83 | 4.56 |
| Real field of another patient applied | 17.34 | 4.23 |
| Own coefficients fitted to own landmarks, 5 modes (ceiling) | 6.94 | 2.74 |
| Own real field | 1.88 | 2.29 |
| Draws better than no motion | 91% | 85% |
| Percent of lung voxels with J <= 0 in draws (mean field: 0) | 0.04 | 0.03 |

Reading: draws are as plausible as another patient's real field by landmark error, are smooth and rarely fold, and have an amplitude spread that includes each patient's own (own amplitude falls at the 58th and 40th percentile of the draws, median over cases). They do not predict the patient's own motion (the mean field is better than a random draw). On COPDgene the 5-mode family fitted to the patient's own landmarks still leaves 6.9 mm, so nine training cases do not span the real motion; on 4DCT it reaches 2.7 mm against 2.3 mm for the real field. Not tested: whether draws are distinguishable from real fields in spatial detail, intermediate phases, any tumor.

## Tumor range against skin and lung-volume measures (December 16, 2026; scripts/tumor_range_vs_skin_lung.py, note tumor_range_4dlung.md, results/tumor_range_4dlung.json, gitignored)

19 4D-Lung baseline patients (112 left out, its tumor contours are copies); outcome: peak-to-peak range of the tumor centroid along z over the 10 phases (median 4.5 mm; 1 patient at 10 mm or more). Predictors were measured on the same 4DCT by this repository's segmentation; the plan was written in the script before the first run.

- Spearman correlation with the tumor SI range: lung volume range +0.14 (n 19, p 0.58), swept volume of the front skin −0.14 (n 19, p 0.56), lung base shift +0.51 (n 16, p 0.045, not below 0.017, the threshold for the three planned comparisons).
- Leave one patient out, mean absolute error of the range: 2.39 mm for the mean of the other patients (16 patients); no model with these predictors, alone or with the tumor height above the lung base, was better than that by more than 0.14 mm, and every interval of the difference includes zero.
- Exploratory, added after the planned results were seen: base shift on the tumor's own side +0.62 (p 0.012, uncorrected; 16 patients), error 1.96 mm; the opposite side +0.15.
- Use in the abstract: do not state that skin or lung-volume amplitude predicts tumor motion. The tumor-side base shift is a lead that needs new patients. The static-phantom claim does not depend on this test.
- Not checked: tumor lobe and attachment, contours of the two patients with the least tumor motion and large skin motion (109, 119), another cohort, the 62 repeat sessions (not downloaded).
- Update of December 17: the repeat sessions were downloaded and read. The contours of patient 109 are the same on all phases in all four repeat sessions, and a tracker working on the images finds 11.5 mm for its baseline (contour 0.19 mm). The contour range is therefore not a reliable outcome here; see the next section.

## Repeat 4DCT sessions of 4D-Lung (December 17, 2026; scripts/repeat_prediction_4dlung.py, scripts/tumor_track_4dlung.py, note repeat_4dlung.md, results/repeat_prediction_4dlung.json, gitignored)

62 repeat sessions of 14 patients were downloaded (34.5 GiB) and read; 80 sessions of 20 patients were processed, 13 patients have more than one session.

- Data quality: in 16 of 60 repeat sessions the tumor contour is the same on all 10 phases. Against gold markers (7 baseline patients) the contour range is off by 1.32 mm, a tracker on the images by 0.67 mm.
- Tumor SI range predicted from the patient's first session (mean absolute error), against the mean of the other patients: 1.50 and 2.44 mm with the contour range (planned comparison; 11 patients, 43 sessions; difference -0.94 mm, interval -1.78 to -0.15); 1.85 and 3.41 mm with the tracked range (exploratory; 13 patients, 59 sessions; -1.56 mm, interval -2.91 to -0.14). The range is stable between weekly sessions (ICC 0.79 with contours, 0.71 tracked); lung and skin amplitudes are less stable (ICC 0.48 to 0.66).
- Within a patient the tracked range follows the session's lung volume and skin amplitude (r +0.34 to +0.45); with the first session's response and the later session's lung volume range the error is 1.60 mm. Between patients the tracked range follows the tumor height above the lowest lung point (Spearman -0.87, 17 baseline patients), not lung volume or skin amplitude.
- Use in the abstract: motion stays a labeled add-on. A statement that an earlier 4DCT predicts the tumor range of a later session within about 1.5 to 1.9 mm (against 2.4 to 3.4 mm for the population mean) is supported by 13 patients; the tracked-range results were chosen after the planned analysis and are not corrected for multiplicity. Do not use the contour range as an outcome without the copies removed.
- Tracker check (December 17, note tracker_check_4dlung.md): a deformable tracker, three template sizes and a reference phase of 0 percent give the same SI range as the first tracker to a median of 0.1 to 0.3 mm over 79 sessions; every variant is within 0.51 to 0.54 mm (RMS, SI position by phase) of the gold markers in 7 baseline patients, the contours within 1.12 mm. The copied contours (17 sessions) are the phase 0 contour attached unchanged to the other phases; the tracker finds 4 to 14 mm in 11 of them. With five tracker variants the following hold: the initial session's response times the later lung volume range (-1.60 to -1.84 mm against the other patients' mean), the tumor height between patients (Spearman -0.85 to -0.87), the within-patient correlation of the tracked range with lung volume and skin amplitude. The initial session's range against the other patients' mean is 1.4 to 1.6 mm better with every variant, but the 95 percent interval includes zero with three of the five; state it as about 1.4 to 1.6 mm better, not as significant.
- Not checked: the tracker on tumors attached to the chest wall, the tracker against an independent measure outside the 7 baseline patients with markers, another cohort.
