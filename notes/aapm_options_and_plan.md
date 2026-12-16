# AAPM abstract options and a two-week plan (December 16, 2026)

Deadline January 26, 2027. Length limit and figure rules of the submission page were not checked. DIR-Lab images cannot be shown without permission; plots of numbers are allowed.

## What we have (all numbers printed by runs in this repository)

| Area | Strength of evidence |
|---|---|
| Anatomy program (about 97,000 to 99,000 numbers; Dice skin 0.987, lungs 0.945, ribs 0.80, vertebrae 0.82; R2 0.69 drawn back) | One COPDgene case. The 10-case summary of this pipeline was not made. agy's CT-native pipeline has 10-case 4DCT numbers (R2 0.906 fitted phase, 0.881 held-out phase) |
| Breath-hold motion given the second scan | 10 COPDgene and 10 4DCT cases: unregistered 22.8 and 6.8 mm; sliding elastic 5.8 and 2.3; with vessel matching 3.7 and 1.84; GPU registration 1.5 (COPDgene) |
| Controls on what the physics adds | 10 + 10 cases: smooth fill of the same boundary data equals the elastic interior (5.84 and 5.77 mm); the gain is the tangential slip; a regularized surface registration (TPS-ICP) matches the homogeneous elastic model (5.36 against 5.77 mm COPDgene, equal on 4DCT); density-dependent stiffness (softer where denser) helps on COPDgene (4.81 mm; regional J agreement 0.34 to 0.45) and not on 4DCT (2.54 against 2.27 mm); literature Poisson ratio costs 0.75 mm on COPDgene and nothing on 4DCT |
| Physical consistency | Volume ratio and mass conservation hold (density error 83 to about 17 HU) but one uniform J does the same; folding 0.15% of lung voxels |
| Prediction without the second scan | Mean field of other patients 13.56 mm (COPDgene), 3.45 mm (4DCT); anatomy plus physics adds 0.15 mm; no lung-size number predicts amplitude (best factor 0.3 to 1.6 across patients) |
| Tumor motion | 4D-Lung baseline set read (19 usable sessions): tumor SI range median 4.5 mm; contour against fiducial markers 1.3 mm mean absolute difference (7 patients); no predictor tested |
| Scale | Batch runner about 160 s per scan; 4,370-number description and PCA over 9 cases; not run on many scans; no sampling or realism test |

## Options

| Option | Message | What is supported now | Work still needed | Risk |
|---|---|---|---|---|
| A. The program | A thoracic CT as a compact, interpretable program (about 10^5 numbers) that draws back to the scan and carries motion terms | Case 1 fidelity; 4DCT numbers from agy's pipeline; motion given the second scan | 10-case fidelity table of one pipeline; decide which pipeline's numbers to state | Overlap with other body-model work; registration is worse than GPU registration, so the case rests on interpretability |
| B. What the physics adds | Controlled comparison on 20 cases: the sliding elastic lung against smooth fills, a regularized surface registration, and stiffness laws; the gain comes from boundary slip, interior elasticity is not specific, stiffness heterogeneity is cohort dependent | Complete: all runs done on COPDgene and 4DCT | One summary table and one bar plot; a sentence on limits; check wording | Modest novelty (methods critique); the density exponent was chosen on the same 10 cases and did not transfer |
| C. Pre-4DCT motion triage | Limits of predicting tumor motion from a single scan: mean field 3.45 mm, anatomy plus physics adds 0.15 mm, amplitude unpredictable from size; sample-size plan for the clinic rule | Negative results and the plan; 4D-Lung label statistics | An anatomy-only predictor of tumor range on 19 patients against mean and location baselines (about 2 to 3 days); clinic counts | Few positives (1 of 19 at 10 mm); a plan more than a result; clinic data will not exist by the deadline |
| D. Patient-derived phantoms at scale | A fast pipeline (about 3 min per scan) and a population model for in-silico studies | Timing on one scan; PCA on 9 cases; agy's WEPL fidelity (1.20 mm median, 4DCT) | The 100-scan server run (failure rate, fidelity), sampling and a realism check, case 10 fix | Highest effort; the population claim rests on few cases unless the server run is clean |

Recommendation: B as the main abstract, with the program (A) as its setup paragraph, since B is complete, every number is reproducible, and it states results at the strength the data support. C as a short second abstract only if you want one and the 19-patient predictor is built; D only if the 100-scan run is clean (it can add one sentence on scale to B or A).

Draft title for B: "What does physics add to lung motion models built from a parametric anatomy program? Controls on a sliding elastic lung in 20 DIR-Lab cases".

## Next two weeks (effort estimates are mine)

1. Decide the scope (B with A as setup) and which pipeline's numbers are stated. State COPDgene and 4DCT results from this repository's pipeline, and agy's 4DCT numbers as a separate cross-check, not mixed (1 hour, a decision from you).
2. One results table and one plot built from the result files: methods in rows, COPDgene and 4DCT in columns, with the case counts and win counts; no DIR-Lab images (3 to 4 hours).
3. Rewrite the abstract from the controls (2 to 3 hours); ask co-authors; check the submission page length and figure rules.
4. Server: 20-scan smoke test, then the 100-scan tier (section below), for one sentence on scale and failure rate (1 hour of attention, about half a day of machine time).
5. Optional, only if time remains: the 19-patient tumor-range predictor (option C), or the cross-dataset check of the density exponent (choose on one dataset, test on the other, already negative in one direction).
6. Buffer: submit by about January 20.

## Running on the server while still iterating

Aim: no rerun of the expensive part when the code changes.
- Stages by cost and stability: (a) DICOM to NIfTI and TotalSegmentator (expensive, stable: tool version fixed); (b) program fits and features (about 3 min per scan on CPU, changes often); (c) population analysis (seconds). Only (a) is worth protecting.
- Keep the masks. The runner currently deletes the working folder after each scan, masks included. Change: store the TotalSegmentator output as one multi-label file per scan (a few MB) in a masks cache keyed by scan id, TotalSegmentator version and options; delete only the large intermediates (vessel filter cache, CT copies). 1,000 scans then cost a few GB.
- Version every later stage: write the git commit and parameters into each scan's status file, and add `--from-stage` (rerun from a stage) so a code change reruns the CPU stages only (about 3 min per scan, about 8 to 9 hours for 1,000 with 6 workers, in my estimate), never the segmentation.
- Tiers, each a subset of the next (fixed random seed, so finished scans are reused): 20 scans (smoke test, half an hour); 100 scans (a few hours; read the failure reasons and the fidelity table); then the segmentation pass over everything (GPU, about 17 to 33 hours if 1 to 2 minutes per scan, which was not measured; zero for the TotalSegmentator dataset, which ships masks); then the program passes, repeated as needed.
- Gate before the large run: failure rate under about 10%, the 10 fixed canary scans reproduce the same numbers after a code change (compare feature hashes), and the memory and disk use per worker are known.
- Practical: one command with `nohup`, a run folder per code version, `summary.csv` after every run, results copied back rather than data; do not start the 1,000-scan segmentation until the 100-scan tier is read.
