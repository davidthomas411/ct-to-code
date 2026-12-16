# Pre-4DCT motion triage: sample size and project plan (December 16, 2026)

## Goal

Before the first 4DCT, predict whether the tumor will move more than 10 mm (the clinic's rule: repeat the 4DCT with compression when motion exceeds 10 mm). Current workflow: 4DCT without compression, then a second 4DCT with compression if the motion is above 10 mm. A useful tool lets the clinic start the high-motion patients with compression, avoiding the repeat, without sending low-motion patients to compression needlessly.

Related: Lin et al. 2019 (same decision, threshold 8 mm, 150 patients, SI MAE 1.23 mm, single institution, no external validation); notes/blur_and_pacs_plan.md; notes/physical_parameters.md.

## 1. How many patients

Everything below is planning arithmetic from `scripts/sample_size_triage.py`. The inputs are assumptions, not clinic data. The most important input is the fraction of patients whose motion exceeds the threshold (p). One published figure: about 10.8% of 166 tumors moved more than 1.0 cm during quiet breathing (Liu et al. 2007, from a search summary, not read in full). The clinic's own p is known from its records: patients who had a compression repeat divided by all 4DCT patients. Measure it first.

The count that matters is positive patients (motion above the threshold), not total patients.

| Question | Patients needed (positives) | By prevalence p = 0.08 / 0.11 / 0.15 / 0.25 |
|---|---|---|
| Estimate sensitivity 0.85 to within +/-0.10 | 49 positives | 612 / 445 / 327 / 196 |
| Estimate sensitivity 0.85 to within +/-0.07 | 100 positives | 1,249 / 909 / 666 / 400 |
| Estimate specificity 0.90 to within +/-0.05 | 138 negatives | 150 / 155 / 163 / 184 |
| Develop a model with 5 predictors, moderate strength (Cox-Snell R2 at 30% of its maximum), shrinkage 0.9 (Riley criterion 1) | | 325 / 274 / 237 / 196 |
| Same, weak signal (R2 at 15% of maximum) | | 677 / 575 / 500 / 419 |
| Same, 10 predictors, weak signal | | 1,353 / 1,149 / 1,001 / 838 |
| Same, 10 predictors, moderate signal | | 651 / 549 / 474 / 392 |

AUC precision (true AUC 0.85, 95% half-width, Hanley-McNeil), p = 0.11: n = 150: +/-0.119; 300: +/-0.084; 500: +/-0.065; 800: +/-0.051; 1,200: +/-0.042. At p = 0.15: 300: +/-0.073; 500: +/-0.056; 800: +/-0.044.

Continuous range (SI mm) against a baseline: 71 patients detect a 0.5 mm lower mean absolute error (80% power, alpha 0.05, standard deviation of the paired error difference assumed 1.5 mm); 196 patients detect 0.3 mm; 31 detect 0.75 mm.

Reading these together:
- A first look at feasibility needs about 100 patients (measures p, pipeline failures, label quality, and the range error against a mean baseline). It cannot assess a threshold classifier: at p = 0.11 it contains about 11 positives.
- A development set of about 500 to 600 patients is reasonable if the model has about 5 physically motivated predictors, p is 0.11 or higher, and the signal is moderate; fewer predictors is the main way to reduce the requirement, which is the argument for bounded physical parameters over a long feature list.
- A separate validation set from a later time period (and ideally a second site): 150 to 200 patients gives AUC +/-0.07 at best; it will estimate sensitivity only to about +/-0.15 at p = 0.11 (about 20 positives). Sensitivity to +/-0.10 needs about 49 positives, roughly 445 patients at p = 0.11.
- Working target: about 800 patients in total (about 600 for development and about 200 or more for temporal validation), adjusted once the clinic's p is known. If p is 0.25 or more, about 400 may suffice; if p is 0.08, plan for 1,000 or more or restrict the claim to the continuous range.
- The count is of patients with a usable 4DCT, tumor contour, and the inputs available before the 4DCT. The input requirement (section 2) is likely to cut the number below the 4DCT count.

## 2. What the inputs can be (decides which patients count)

At the time of prediction the 4DCT does not exist. Available inputs:
1. Prior diagnostic CT or PET/CT of the chest (anatomy, lung size, tumor position relative to the chest wall and lung apex, tumor density): the Lin et al. route. Requires a tumor locator (manual click or an automatic detector) and the prior in PACS.
2. EHR numbers: age, weight, respiratory rate, smoking history, stage, lobe.
3. Optional: motion evidence in the prior scans (blur, dome height). Hypothesis only; see notes/blur_and_pacs_plan.md.
4. Optional, if the simulation session begins with a quick free-breathing or scout CT: that scan, which would add dose and time.

Training inputs must be of the same kind as the deployment inputs. Using the planning CT for training and a diagnostic CT at deployment would overstate performance.

## 3. Labels

- Truth: tumor motion per axis from the 4DCT contours (GTV on each phase, centroid peak-to-peak and contour extent), one definition fixed in advance. The clinic's decision uses a single number; confirm whether it is SI only or the 3D vector.
- Secondary: whether compression was used, and the motion after compression (shows what the decision gained).
- Record scanner, breathing-trace type, and who contoured, for error analysis.

## 4. Where ct2code fits

- It can run on a clinic computer: read DICOM CT, run TotalSegmentator, build the program and the fixed-length numbers, and write only those numbers (no pixel data, no DICOM headers). The runner `scripts/batch_phantom.py` already does this for single 3D CTs with a per-scan status log and resumable runs.
- Whether the output counts as anonymized is a decision for the clinic's privacy office and IRB. I cannot make that determination. Points to review: dates and UIDs must not enter the output; a patient-to-study key stays with the clinic; combinations of rare anatomy and tumor features could in principle identify a person, so small cell counts need review. Agents (including me) should receive only the reviewed feature tables, not images.
- Not yet built for this project: 4DCT ingestion (phase series per patient), RTSTRUCT reading (GTV per phase), the motion-label extractor, a tumor locator for the prior diagnostic CT, packaging to run offline on the clinic server (container), and a check that the outputs contain no identifiers. The program features were developed on DIR-Lab COPDgene (10 cases); their failure rate on clinical scans of varied quality is unknown (the 100-scan run on the TotalSegmentator dataset has not been done).

## 5. Phases

0. Governance and counts (can start now): IRB and privacy approval route; cohort counts (section 6); the clinic's p.
1. Pipeline on public data while approval proceeds: 4DCT and RTSTRUCT readers and the motion-label extractor on TCIA 4D-Lung; within-patient session variability as the ceiling; the 100-scan batch run for failure rates.
2. Pilot on about 100 clinic patients: p, extraction failures, label agreement between two readers on a subset, range error against the mean baseline.
3. Full extraction (about 800), in batches, with the extraction QC report.
4. Development on the earlier period; fixed analysis plan written before looking at the validation period: primary endpoint = discrimination of >10 mm (AUC) and sensitivity at a fixed specificity; secondary = SI MAE and 95th percentile error; calibration; decision curve or the fraction of repeat 4DCTs avoided at a stated rate of unnecessary compression.
5. Temporal validation on the most recent period; then a silent prospective run (predictions logged before the 4DCT, not used) on consecutive patients before any change in workflow.

Baselines in every table: population mean; location-only regression; a re-implementation of the Lin feature model; then anatomy only, anatomy plus physical response model, anatomy plus prior-scan evidence.

Grey zone: report a probability, and treat predictions close to the threshold (for example 7 to 13 mm) as undecided; Lin et al. note that errors near the threshold flip the decision.

## 6. Counts to request from the clinic

- 4DCT patients per year since the 4DCT program started; of these, number with a GTV or ITV contour; number repeated with compression; number whose first-scan motion was above 10 mm.
- Of those, number with a prior chest CT or PET/CT in PACS before simulation, by modality and by how many priors.
- Scanner models and rotation times for priors; slice thickness distribution.
- Breathing-trace system used for 4DCT sorting.

## 7. Timing against the AAPM deadline (January 26, 2027)

About 6 weeks. Realistic for an abstract: the design and sample-size justification, the review of Lin et al., the 4D-Lung analyses (tumor ranges, session variability, anatomy-based predictors) if the download and readers are done, and the pipeline failure rates on public scans. Clinic results (sections 3 to 5) will not exist by then; do not state them.

## 8. If the clinic can supply about 100 patients (added December 16, 2026)

Assumptions checked with the clinic's workflow: one stored 4DCT per patient (the first, uncompressed one) plus one prior chest CT or PET/CT; the compression repeat is not stored and is not needed, because the label comes from the first 4DCT. Open: if the stored 4DCT of a patient who was repeated is the compressed one, the stored label understates the true motion for exactly the patients with high motion; the first-scan motion would then have to come from the report or notes, or those patients are lost, which biases the cohort toward low motion.

What 100 patients can show (arithmetic from the same script; Lin et al. numbers used for the error spread):
- Expected patients above 10 mm: 8, 11, 15, 25 at rates of 8%, 11%, 15%, 25%. With a rate of 11%, the chance of fewer than 10 positives is 0.33.
- Mean absolute SI error: 95% half-width about 0.23 mm (spread taken from Lin et al. MAE 1.23 and RMSE 1.70). A difference of about 0.42 mm against a baseline is detectable with 80% power (assumed paired spread 1.5 mm).
- Correlation between predicted and observed range: a true 0.6 would have a 95% interval of 0.46 to 0.71.
- Threshold classification: sensitivity observed 0.85 would have a 95% interval of 0.52 to 0.95 at 11 positives and 0.65 to 0.94 at 25. AUC 0.85 would have a 95% half-width of 0.146 (rate 11%) or 0.100 (rate 25%).
- External validation of a classifier is usually advised with at least 100 events and 100 non-events (about 909 patients at 11%, 400 at 25%); 100 patients is far below that.

Use of 100: a pilot and a first paper on the continuous range (is there signal beyond the mean and a location regression, with intervals), plus the measured rate, extraction failure rate and reader agreement. It supports a statement such as "the model ranks tumor motion with correlation r (interval)". It does not support a claim that the tool can decide who needs compression. Plan the analysis in advance so that further batches can be added later without changing the endpoints.
