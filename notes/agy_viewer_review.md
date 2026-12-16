# Review of agy's 4DCT viewer ("CT-to-Code interactive 3D / 4D DIR-Lab viewer"), December 16, 2026

Run from the merged `main` (`scripts/serve_4dct_viewer.py 8780`, local only; data bundles linked from agy's working folder). Looked at case 1: 3-up and residual modes, the build-up steps, the scorecard. Not examined: the swipe mode, play, other cases, sagittal and axial views.

## What it shows
- Three panes: the real 4DCT slice with landmarks and lobe outlines; the step-by-step build (skin, bones, lungs, vessels, HU and 4D) as a schematic with the FEM grid and expansion overlay; the code rendered back to a CT slice. A residual mode replaces the build pane with real minus code (plus or minus 300 HU).
- A scorecard (landmark error, surface-only FEM, whole-body R2, Dice), a code listing, and a 10-phase tidal volume curve with phase scrubbing. Zoom and pan are locked across panes.

## Is it a helpful representation
For explaining what a "program of the anatomy" is, yes:
- Putting the real slice beside the rendered slice, with the numbers of each layer in the listing, makes the idea concrete in one screen. The build-up steps show what each layer adds.
- The residual mode is honest: it shows structured errors at the diaphragm, heart border and large vessels (slice RMSE 100 HU on the slice viewed) and the lung R2 of 0.46 is printed in the scorecard.
- The tidal volume curve and phase scrubbing connect the code to motion.

## What I would change before it is used as evidence or shown to others
1. The headline numbers mix fitted and held-out results. Whole-body R2 0.92 is on T00, which the code was fitted to; the held-out phase value (0.88 in agy's README) should be shown next to it, with the lung-only R2 (0.46 for this slice) at the same size. Whole-body R2 is dominated by air and soft tissue.
2. "300-LM TRE (T00 to T50) 1.48 mm" uses the observed T50 phase (vessel matching to the second scan). It is a registration result, not a prediction; the label should say what it uses ("uses both phases"), and show the unregistered and GPU-registration comparators in the same card.
3. "Verified on real data" should say what was verified against what (landmarks on T00 and T50 only; intermediate phases are not checked against landmarks).
4. The numbers counted include spline knots (10,368 for the skin, 26,412 for the lungs), which are model parameters but not interpretable ones. The physical quantities that matter for the motion claims (Poisson ratio, stiffness exponent, sliding, rib hinge angles, J) are not shown; an "equations and parameters" panel (as in results/parameters_slide.html) would tie the picture to the physics.
5. No uncertainty or comparator is drawn: no landmark error per phase, no GPU registration, no mean-field baseline. A reader cannot tell how good 1.5 mm is.
6. It contains only DIR-Lab cases (images cannot be shared); there is no tumor, no breathing amplitude, and nothing for a clinic user to enter. For the triage project the useful variant is a per-patient page: predicted motion range with an interval against the observed range from the 4DCT.
7. Engineering: the viewer needs bundles built from the raw data (about 52 files); a short "how to build and run" in the README and a check that the bundle version matches the code would avoid a blank page after a merge.
