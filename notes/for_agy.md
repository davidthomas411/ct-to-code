# For agy: change list for the 4DCT viewer (from the review of December 16, 2026)

Pull `main` first (`git pull origin main` on your branch, or merge `origin/main`): it contains the merge of your two latest commits (694f029), a changed `scripts/fem_base.py` and `scripts/motion_elastic.py` (optional per-element stiffness, Poisson ratio and tag options, defaults unchanged), `scripts/lung_predict.py` (new options), and local paths read from the untracked `scripts/local_config.py` (`DIRLAB_4DCT`, `TS4D`, `DIBH`). Full review: `notes/agy_viewer_review.md`. The viewer itself was not modified by me.

Requested changes, in priority order (file and place in `scripts/viewer_4dct/index.html` unless noted):

1. Scorecard, `renderScorecard()` (around line 1228):
   - Show the held-out phase R2 (T50, 0.88 mean in your README) next to the T00 R2 (T00 is the phase the code was fitted to), and print the lung-only R2 at the same size as the whole-body R2. Label the T00 value "fitted phase".
   - Rename the card "300-LM TRE (T00 to T50)" to say what it uses, for example "300-LM TRE, uses both phases (vessel matching)"; add the unregistered error and the GPU deformable registration error (DIR-Lab published values or ours: `results/fem_d4_caseNN.json`, `results/agy_xcheck/summary.json`) on the same card so 1.5 mm can be read against a reference.
   - Replace the title "Case Scorecard (Verified on Real Data)" (line 239) by what was checked and against what: landmarks at T00 and T50 only, intermediate phases not checked against landmarks, held-out phase R2.
2. Program size line (`prog-ratio`): separate the count of interpretable parameters from spline knots (skin 10,368, lungs 26,412 are knots). Add a small panel with the physical parameters used in the motion: Poisson ratio 0.30, stiffness law (homogeneous in the 4DCT runs; the exponent test did not help there, `notes/physical_parameters.md` section 7), sliding, J map; a "not modeled" list (diaphragm, tumor, pleural friction constant).
3. Comparators: add the mean-motion-field baseline (3.45 mm over the 10 cases, `results/lung_predict_atlasfem_d4.json`) and the "no registration" curve to the landmark view or card; per phase where tracked motion exists, and say that the landmarks are only at T00 and T50.
4. Residual mode: add the slice RMSE for lung only and body only, not just the slice RMSE.
5. A per-patient "predicted against observed motion" page, for the clinic triage project (notes/clinic_triage_project_plan.md): predicted motion range with an interval against the range measured on the 4DCT; not needed yet, design only.
6. Engineering: a short "build and run the viewer" section in the README (the `build_4dct_viewer_data.py` step, the `results/viewer_4dct` bundles, the port) and a bundle-version check that shows a message instead of a blank page when the bundles are older than the viewer.

Not asked: no change to the physics code. If you want to report the 5-step rendering numbers or the WEPL result in the abstract, keep fitted and held-out values apart, as in item 1.
