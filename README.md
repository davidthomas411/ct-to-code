# ct-to-code

Represent a patient's CT as a parametric program that a physics model can run. First target: the lung vessel tree as tubes, matched between expiration and inspiration breath-hold scans.

## Layout

| Path | Content |
|---|---|
| `scripts/vessel_program.py` | CT and lobe masks to a tube program, with scores |
| `results/copd_01_exp_vessels.py` | Tube program of DIR-Lab COPDgene case 1, expiration (one `tube([[z, y, x, radius], ...])` line per segment, mm) |
| `results/copd_01_exp_vessels.json` | Its scores |
| `scripts/native.py`, `vesselness.py`, `native_tree.py` | Original 0.625 mm CT, multiscale tube filter, one rooted vessel tree per lung with parent links |
| `scripts/tree.py` | Mask to rooted tube tree, sphere fill, rasterization |
| `scripts/bone_program.py` | Ribs, vertebrae, sternum, shoulder girdle as tube trees plus spheres |
| `scripts/show_ct.py`, `program_vs_ct.py`, `tree_vs_ct.py`, `bone_vs_ct.py`, `tree_score.py` | Figures and scores |
| `scripts/hu_classes.py`, `representation_fig.py` | HU per TotalSegmentator structure; figure drawn from the program files |
| `scripts/skeleton.py`, `skeleton_program.py` | Ribs with elliptic sections, vertebra ellipsoids, joints, hinge fit exhale to inhale |
| `scripts/ventilation.py` | Jacobian and CT-density expansion of the lung from the registration field |
| `scripts/bodymodel.py`, `body_fig.py`, `full_recon.py` | Body contour model; reconstruction floor over the whole field of view |
| `scripts/make_deck.py` | Builds `results/ct_to_code_deck.html` (contains DIR-Lab images; do not redistribute) |
| `notes/literature.md` | Prior work found on December 15, 2026 |
| `CLAUDE.md` | Direction, rules, data paths, next steps |

## Run

```
pip install -r requirements.txt
D=/path/to/dibh-itv
python scripts/vessel_program.py $D/data/copd_ds/copd_01_exp.nii.gz $D/seg_copd/copd_01_exp results/copd_01_exp_vessels
```

## Status (December 15, 2026)

One scan run: DIR-Lab COPDgene case 1, expiration, on the 1.5 x 1.5 x 2 mm working grid. Run time 3 seconds on CPU.

| Measure | Value |
|---|---|
| Lung volume | 4.13 L |
| Vessel mask | 43,922 voxels (4.78% of the lung) |
| Program | 4,548 tube segments, 40,772 numbers, 314 kB of text |
| Total centerline length | 25.56 m |
| Dice, rendered program against vessel mask | 0.597 |
| Mask voxels inside the rendered tubes | 59.6% |
| Mask voxel to nearest centerline | median 1.5 mm, 95th percentile 3.87 mm |

Limits of this result:

- The vessel mask is a threshold and was not checked by eye.
- Most radii equal one voxel (1.5 mm) because of the working grid.
- The segments carry no parent-child links, and junctions are split into short pieces.
- Nothing has been matched between expiration and inspiration.

## Update (December 15, 2026, later)

- Vessel tree rebuilt from the original CT: one rooted tree per lung, 4,149 branches, 35.1 m. Radii are filter-scale estimates, not validated. See the deck.
- Bone program for case 1 expiration: 46 bones, Dice 0.863 against the TotalSegmentator union.
- Needs `matplotlib` and `pillow` in addition to `requirements.txt`.
- Priorities set December 15, 2026: (1) the entire skeleton as one articulated tree (this chest scan covers 46 of 63 bone classes; the rest needs whole-body CT), (2) intensity and material properties per object from TotalSegmentator labels and HU. Case 1 expiration: one constant HU per structure explains R2 0.786 of body HU variance.

## Update (December 15, 2026, evening)

- Articulated rib cage and spine, case 1: 12,804 numbers, Dice 0.814; hinge fit exhale to inhale, one case, heuristic axes.
- Lung expansion (J) from the registration field and from CT density, case 1: volume ratio 1.60 (masks) and 1.58 (field); the two J estimates correlate 0.57 and differ in mean (1.57 against 1.45).
- Body contour program: Dice 0.968 with 345 numbers, 0.987 with 1,050. Reconstruction floor over the body: R2 0.54 to 0.75 with programs, 0.89 with the CT body mask in place of the contour.
- The deck (28 slides) has a formal description and the layer status.
- Ventilation run on all 10 cases (`scripts/ventilation.py`, `scripts/density_model.py`): volume ratios 1.25 to 2.06. Predicting inhale density from exhale density and J: median RMSE 92.3 HU with no change, 28.1 HU with mass conservation, 22.4 HU with a fit on the other nine cases. Pooled log-log slope -0.49 (noisy J flattens it). Case 2 is worse with mass conservation than with no change.
- Lung surface programs (`scripts/lungsurface.py`): radial spherical harmonics per lobe and lung, median Dice 0.945 at degree 12 (172 numbers each), exhale; 0.954 inhale. Using them in the reconstruction floor lowers HU R2 from 0.887 to 0.825 (CT body mask as contour).
- Hysteresis is not modeled (two breath-hold states). 5DCT papers read: Thomas 2014, Lauria 2025 (see `notes/literature.md`).
- Pleural interface (`scripts/pleura.py`): lung-chest wall slip on case 1: median tangential slip 13.7 mm against nearest rib, normal mismatch 2.1 mm; 4.2% of the lung surface program's boundary voxels lie inside bone masks (clipping raises Dice 0.943 to 0.945).
- `scripts/term_figures.py NAME` makes the step-by-step figures of how each term is built (`results/terms_*.png`); the deck has a section for them (slides 7 to 19).
- `scripts/smplx_fit.py CASE PHASE MODEL_DIR OUT` fits SMPL-X (17 parameters) to the CT skin and compares it with the per-slice contour and a hybrid; needs `SMPLX_NEUTRAL.npz` from the SMPL-X site, `torch`, `smplx`, `shapely`.

## Update (December 15, 2026, night)

- Vessel radius fault fixed (`scripts/native_tree.py`, `scripts/radius_phantom.py`): radius from the image boundary (above -400 HU near a detection) plus half a voxel. Phantom: error at most 0.31 mm for radii 0.6 to 9 mm (old filter-scale method: -1.08 to +0.58 mm); three touching 3 mm vessels came out as three tubes (3.1 to 3.4 mm), not one 7.9 mm tube. Case 1 tree: 4,128 branches, 36.4 m, largest radius 4.2 mm (old: 11.3 mm).
- Root branches that start at one point are now one tree (earlier versions dropped some).
- Inhale vessel tree built (`results/copd_01_insp_tree.py`).
- Motion model (`scripts/motion_model.py`, `motion_model2.py`): median landmark error 27.4 mm (none), about 14 to 15 mm for the parameter models, 1.3 mm (GPU registration); sliding boundaries help where the boundary is kinematic. `scripts/animate.py` writes `results/copd_01_motion.gif`.
- Organ HU (`scripts/organ_hu.py`): solid organs vary by noise and texture, not trend; a blur in rendering raises whole-body R2 by 0.02 to 0.06.
- SMPL-X first fit (`scripts/smplx_fit.py`, models in `models/smplx`, gitignored): poor optimum; not a fair comparison yet.
- Lung motion over the 10 COPDgene cases (`scripts/lungmotion.py`, `lungmodel_learn.py`): observed rib, organ and heart motion as boundary drivers with a sliding smooth interior, a sliding surface fit to the inhale lung surface, and a leave-one-out learned residual in a normalized lung frame. Median over cases of the median landmark error: 22.8 mm (none), 10.0 mm (base), 6.1 mm (base plus learned residual); registration 1.3 mm (case 1).
- DIR-Lab 4DCT: loader and unit check (`scripts/dirlab4d.py`: the in-plane spacings reproduce the listed mean T00 to T50 landmark displacement for all 10 cases), conversion to the working grid (`scripts/prep_4dct.py`); `scripts/lungmotion.py` takes `KIND=d4`. Data in `data/` (gitignored).


## Update (merged from branch `agy/physics-motion-upgrade`, December 15, 2026)

- Articulated rib kinematics (`scripts/rib_kinematics.py`): reads voxel spacing from NIfTI headers, anchors each rib to its parent vertebra's flexing frame, and replaces the 25 mm local axis heuristic with a bilaterally symmetric anatomical costovertebral axis (36.1 deg posterolateral, 0.0 deg elevation on case 1). Median rib centerline error to inhale dropped from 7.62 mm (left 9.92, right 2.77) to 2.24 mm (left 2.16, right 3.76) with 1 DoF, and 1.84 mm with 2-DoF pump-handle plus bucket-handle (3-DoF floor: 1.73 mm).
- Voxel-FEM linear elastic lung motion with iterative sliding contact (`scripts/motion_elastic.py`): Q1 hexahedral linear elasticity (Poisson ratio 0.30, exact anisotropic spacing, preconditioned CG) plus geometric diaphragm classification (2,022 diaphragm boundary nodes vs 248 previously). On case 1 (300 landmarks, no registration 27.38 mm, GPU registration 1.26 mm): kinematic sliding dropped from 15.26 mm (max 66.6 mm) to 12.20 mm (max 42.2 mm); iterative sliding onto the SH lung surface program gave 10.31 mm (whole lung) and 6.99 mm (per lobe, allowing inter-lobar fissure slip).
- Fissure-aware vessel tree matching (`scripts/vessel_match.py`): matches exhale and inhale pulmonary vessel tree programs per lobe using annealed EM-FEM (CPD/Sinkhorn with radius and tangent terms + elastic lung sliding, zero CT intensity registration, zero GPU DVF; builds on point-set and varifold vessel registration, e.g. Hansen 2019, Zhai 2018, Pan 2016 in `notes/literature.md`). On case 1 (`f=2` grid): median landmark error 3.99 mm (mean 5.08 mm, p95 12.89 mm, max 22.62 mm). Because it uses both scans' surfaces and vessel trees, this is program-space registration rather than single-scan prediction.
- Calibrated lung density (`scripts/density_calibrated.py`, all 10 COPDgene cases): per-scan trachea-air to liver-tissue HU calibration gives a clean lobe-level OLS log(rho_insp/rho_exp) vs log(J) slope of -0.921 (-0.975 under equal-variance Deming regression; raw voxel OLS -0.495), consistent with mass conservation (theoretical -1.000), reduces leave-one-case-out inhale HU RMSE to 21.1 HU, and flags the Case 2 right-middle-lobe registration anomaly (J_field 0.863 vs J_HU 1.215).
- Closed parametric body contour (`scripts/bodymodel_closed.py`), region-stratified reconstruction test (`scripts/recon_closed_test.py`), real-CT visual verification script (`scripts/make_visual_checks.py`), and multi-case batch runner (`scripts/run_all_cases.py`).

## Update (December 15, 2026, late): combination and 4DCT

- Per-lobe FEM sliding model (`scripts/fem_base.py`, uses `motion_elastic.py`), all 10 COPDgene cases: median over cases of the median landmark error 5.77 mm (none 22.79). Leave-one-out learned residual on top (`scripts/lungmodel_learn.py results/lung_learn_fem fem_per_lobe`): 4.76 mm.
- Vessel-tree matching (`scripts/vessel_match.py`) on all 10 cases, with inhale vessel trees built for cases 2 to 10 (vesselness, `native_tree.py`): 3.71 mm median over cases (per case 3.99, 9.58, 2.27, 5.84, 3.92, 3.50, 2.21, 3.01, 2.00, 5.20); GPU registration 1.52 mm. `vessel_match.py` now falls back to inhale lobe masks when per-lobe surface programs are absent.
- DIR-Lab 4DCT, T50 (exhale) to T00 (inhale), TotalSegmentator on both phases (WSL GPU), FEM per lobe unchanged (`KIND=d4 python scripts/fem_base.py 1 ... 10`): 2.27 mm median over cases against 6.77 mm unregistered. Sliding targets are the observed inhale lobe masks, so this is registration through lobe surfaces, not prediction.
- Intermediate 4DCT phases (T10 to T40) were converted and are being segmented; no analysis yet.
- Prediction version (`scripts/lung_predict.py`, `TARGET=fem`): displacement atlas in each lung's canonical frame, regressed on a few observed numbers, leave one case out over 20 cases (10 COPDgene, 10 4DCT). Volume change alone: COPDgene 22.8 to 13.4 mm, 4DCT 6.8 to 3.2 mm (trained within the same regime); a model trained on the other regime does not carry over. Extra regressors (liver and sternum shifts) do not help with 9 training cases.
- 4DCT intermediate phases (`scripts/phase_analysis.py`): reference T50, phases T00 to T40, 75 landmarks each. Median over cases: no registration 7.56, 6.05, 3.99, 2.59, 1.26 mm; elastic per lobe 2.46, 2.60, 2.21, 2.08, 1.58 mm; volume-only atlas (leave one case out) 3.08, 2.98, 2.41, 1.98, 1.40 mm. Parameters (volume, liver, sternum) change smoothly with phase.
- `scripts/make_compare.py AGY_RESULTS_DIR`: side-by-side page of Claude Code and agy figures (agy's 4DCT work was unpushed when this was written).


## Update (merged from branch `agy/physics-motion-upgrade`, December 15, 2026: 10-case 3D/4D DIR-Lab 4DCT viewer and per-lobe 4DCT vessel EM-FEM)

- CT-native 10-phase 4DCT program and hysteresis runner (`scripts/dirlab4d_native.py`, `scripts/run_4dct_case.py`, `scripts/make_overview_figs.py`): segments body, bones, left/right lungs (100.0% of all 6,000 landmarks enclosed across cases 1 to 10 without TotalSegmentator) and multiscale vessel trees across T00 to T90. On 4DCT case 1: 300-landmark T00-to-T50 error 1.36 mm mean (1.25 mm median, p95 2.66 mm; none 3.89 mm); scaling T00-to-T50 by the 1-number tidal volume predicts intermediate 4D-75 phases T10 to T40 within 0.42 to 1.56 mm mean error; 10-phase leave-one-phase-out 5DCT error 0.87 mm mean (0.72 mm median); measured T30 vs T70 vessel hysteresis loop 1.18 mm median (2.59 mm p95).
- Interactive local 3D/4D viewer for all 10 DIR-Lab 4DCT cases (`scripts/build_4dct_viewer_data.py`, `scripts/serve_4dct_viewer.py`, `scripts/viewer_4dct/index.html`, all bundle data kept local in gitignored `results/viewer_4dct/`): axial, coronal and sagittal slicing, 10-phase 4D playback, 3-up (`Real CT | How the Code Works | Code Image`), swipe curtain and HU residual views, TotalSegmentator 5-lobe overlays (T00 to T50) plus CT-native real lung contours (T60 to T90), real and predicted 300-landmark overlays, Lagrangian expansion J grid, 3D bounding-box B-spline SDF lung surfaces, and anti-aliased sub-voxel partial-volume vessel rendering.
- All 10 DIR-Lab 4DCT cases in the viewer (`T00 -> T50`, 300 landmarks, using `ts4d` 5-lobe fissure masks on cases 8 and 10 and CT-native whole-lung surfaces on cases 1 to 7 and 9): 10-case mean error dropped from 8.46 mm (none) to 3.26 mm (surface FEM) and 2.48 mm (vessel EM-FEM; mean of per-case medians 2.08 mm, median over cases 2.51 mm mean / 2.10 mm median). On Case 8 (1,075 mL swing, 14.99 mm unregistered), per-lobe fissure EM-FEM reduced mean error from 5.88 mm (whole-lung) to 2.74 mm (median 2.35 mm) and Case 10 from 6.09 mm to 2.47 mm (median 2.03 mm). Whole-body Code CT reconstruction across the 10 cases: median R2 0.784, median RMSE 152.8 HU.
- Cross-check of agy's CT-native 4DCT pipeline (`scripts/xcheck_agy.py`; `run_4dct_case.py` rerun on cases 1 to 10, 380 to 1,000 s per case, three jobs in parallel). Median over cases of the per-case median, mm, T00 to T50, 300 landmarks: no registration 6.77; surface-only FEM 3.08; vessel EM-FEM 1.84 (the viewer reported 2.27 for the same step, because cases 8 and 10 use TotalSegmentator lobes there); my per-lobe FEM 2.27. Case 1 reproduced exactly. Tracked-field tests, not landmarks: leave-one-phase-out volume only 1.42 mm, volume plus airflow 1.10 mm (better in all 10 cases); hysteresis loop width T20 vs T80 2.29 mm.
- Pipeline timing, COPDgene case 2 exhale, one scan, stages run one after another (results not committed). TotalSegmentator-based program: vessel filter 128 s, vessel tree 37 s, ribs and vertebrae 28 s, other bones 445 s, body contour 10 s, lung surfaces 248 s (exhale and inhale), HU table 6 s, draw back 18 s: about 15 min. CT-native stages (`scripts/time_native.py`): body and lung segmentation 16.6 s, vessel trees 25.0 s, closed body contour 9.8 s: 51.6 s, with no individual ribs, vertebrae, organs or lobes. After this change, `bone_program.py` fits each bone on its bounding box in parallel (445 s to 14 s; per-bone scores equal in 7 of 39 bones, median Dice 0.854 against 0.852, union Dice 0.869 in both, 65,032 against 65,292 numbers) and `lungsurface.py` takes `DEGREE12_ONLY=1` to skip the degree sweep (248 s to 110 s, degree-12 Dice identical in 14 of 14). Sequential total about 6 min; vessel filter and tree (165 s) are now the longest stage.
- Vessel filter (`scripts/vesselness.py`) computes the four largest scales (2.8 to 8 mm) on a 2x or 4x coarser grid (`EXACT=1` restores the full grid). COPDgene case 2 exhale: 128 s to 86 s. Against the full-grid result: thresholded vessel mask Dice 0.969, filter scale equal on 92% of shared voxels, tree branches 1,835 and 2,352 against 1,846 and 2,364 (left, right), total length 13.37 and 16.26 m against 13.34 and 16.38 m. Radius accuracy on the phantom (`radius_phantom.py`) was not rerun for this change. The four small scales still take about 60 s.

## Batch runner for many scans (December 16, 2026)

`scripts/batch_phantom.py` turns a folder of chest CTs into one fixed-length program description per scan (the 4,370 numbers of `scripts/program_features.py`) and records timing, failures and missing numbers per scan.
`scripts/server_run.sh DATA_DIR N` downloads the TotalSegmentator dataset (CC BY 4.0, CT plus masks, 1,228 scans, about 23.6 GB), lists it, and runs a random sample of N scans; it can be started with `nohup` and restarted (downloads resume, finished scans are skipped).
Scans without masks need TotalSegmentator on the GPU (`TotalSegmentator` on the path, or `--totalsegmentator`). Usage and the manifest format are in the docstring of `batch_phantom.py`.
Checked on one scan (COPDgene case 2, native CT with its existing masks): the runner's features equal the existing pipeline's for ribs, vertebrae and lungs, and differ by small amounts for other bones, skin, vessels and materials (see commit message). Not checked: a TotalSegmentator run through the runner, DICOM input, Linux.
`scripts/make_deck.py` also writes `results/parameters_slide.html`, one page with the equations and parameter counts.
- Physical consistency check (`scripts/physical_check.py`, `results/physical_check.json`, 10 COPDgene cases): the per-lobe elastic field matches the lung volume ratio and mass conservation holds (density error 83 HU with no change, 18 HU with the elastic J), but one uniform J gives 17 HU, the elastic field folds in a median 0.15% of lung voxels (registration: none), and regional J correlates 0.34 with the registration field. Claims the abstract can and cannot make are in `notes/aapm_abstract_draft.md`.
- Physical parameters and tumor-motion plan (`notes/physical_parameters.md`, December 16, 2026): map from program parameters to physical quantities with literature bounds, review of TCIA 4D-Lung, and a tumor-motion test design. `scripts/fem_base.py` now takes `NU` and `TAG`; Poisson ratio 0.40 to 0.45 lowers the density error against 0.30 (15.7 against 17.9 HU) and raises the landmark error (6.5 and 7.2 against 5.8 mm); 0.49 degrades all measures.
- Phase from one image (`scripts/phase_from_image.py`, `results/phase_from_image.json`, DIR-Lab 4DCT, 10 cases x 10 phases): absolute lung volume and craniocaudal extent do not identify the phase (leave-one-case-out RMSE of the cycle position 0.30, the same as the constant 0.30; the within-case volume range is a median 0.42 L, the between-case SD of mean volume 0.98 L). With the patient's own range known the RMSE is 0.094. Driver-free motion baseline: `scripts/lung_predict.py` variant N.
- Interpolation control (`scripts/interp_control.py`, notes/physical_parameters.md section 6): given the elastic solve's boundary displacements, a smoothed thin-plate fill matches the elastic interior (5.84 against 5.77 mm). With only the normal part of the boundary displacement the error is 18.6 mm: the tangential slip from the sliding elastic solve carries the gain.
## Update (branch `agy/physics-motion-upgrade`: physical lung vessel brightness, locked 3-pane zoom/pan, and atelectasis roadmap)

- Physical pulmonary vessel brightness modeling (`scripts/build_4dct_viewer_data.py`): replaces single-constant (+20 HU) double-blurred vessel rendering with analytic `erf`-PSF cylindrical cross-sections ($\sigma_{xy} = 0.58$ mm) integrated across 3 sub-slices of each 2.5 mm axial CT slice, partial-volume-calibrated sub-voxel radii (0.42 to 0.92 mm below -410 HU; boundary EDT capped at 4.0 mm above -410 HU so hilar vascular rings wrap around dark bronchial lumens without bridging across them), `(22, 30, 30)` 3D B-spline lung SDF knots, and closed-form Empirical-Bayes ridge-peak per-branch lumen HU deconvolution (`+1` number per branch, shrunk toward each scan's central blood-pool reference, 64 to 99 HU), rendered directly from deformed 3D tubes at every phase (T00 to T90) on a `256 x 256` viewer grid.
- All 10 DIR-Lab 4DCT cases rebuilt with 5-lobe `ts4d` fissure Voxel-FEM + Vessel EM-FEM and physical vessel brightness (`T00 -> T50`, 300 landmarks): 10-case mean landmark error dropped from 8.46 mm (none) to 2.57 mm (per-lobe surface FEM, mean of medians 2.28 mm, median of medians 2.45 mm) and 2.04 mm (per-lobe vessel EM-FEM; mean of per-case medians 1.77 mm, median over cases 2.17 mm mean / 1.92 mm median; Case 8 dropped from 14.99 mm to 2.37 mm mean / 1.96 mm median). Intra-lung HU R2 on T00 rose from <= 0 (-0.13 on Case 1, 0.00 on Case 8 previously) to a 10-case mean of 0.630 (median 0.619, range 0.574 to 0.749; intra-lung RMSE median 78.9 HU; whole-body Code CT median R2 0.789, median RMSE 148.5 HU).
- Viewer and contour fixes (`scripts/viewer_4dct/index.html`, `scripts/serve_4dct_viewer.py`, `scripts/bodymodel_closed.py`): added synchronized 3-pane zoom (1x to 8x) and drag-pan locked across Real 4DCT, How the Code Works, Code Image, Swipe, and Residual views with zoom-invariant vector contours and shape-keyed `realseg` caching; visual inspection of Case 8 axial slices caught and fixed a 1-pixel `0 / 2*pi` `arctan2` phase-wrap slit along clipped lateral FOV walls in `bodymodel_closed.py`.
- Planned extension (not yet implemented): regional lung atelectasis and lobar compliance heterogeneity (motivated by Case 8's +29.5% LUL / +32.3% RUL vs +6.1% LLL expansion and posterior left apical volume loss) via pleural-hull lobe inclusion of airless parenchyma, density-dependent FEM stiffness `E(rho), nu(rho)`, and rooted-subtree deflation eigenstrain under mass conservation (`rho * J = rho_0`).

## Update (branch `agy/physics-motion-upgrade`: 5-iteration LOCO R2 upgrade and clinical physics benchmarks across all 10 DIR-Lab 4DCT cases)

- Five-iteration whole-body HU forward-model upgrade (`scripts/parametric_ct_layers.py`, `scripts/build_4dct_viewer_data.py`; global PSF/threshold hyperparameters selected via 10-fold leave-one-case-out [LOCO] across cases 1 to 10, material HU constants and adipose/lobe splines fitted on T00 only and evaluated on T00 and held-out T50, visually audited on 10-case CT contact sheets at every step):
  1. Cut-plane-aware 3D B-spline exterior skin SDF (`(18, 24, 24)`) + anisotropic slice-profile partial volume (`sigma_xy = 1.20 mm`, dermis `2.8 mm`), fixing Case 2's 2D Fourier arc-length twist and top/bottom FOV cut-plane fat bars: Skin Dice `0.9927 -> 0.9960` mean; T00 Body R2 `0.790 -> 0.845` mean (`0.800 -> 0.865` median), Held-Out T50 R2 `0.777 -> 0.817` mean (`0.802 -> 0.835` median).
  2. Extrapulmonary tracheobronchial airway tube tree + up to 5 tight-bbox `(10, 12, 12)` GI gas-fraction splines: T00 Body R2 `0.845 -> 0.863` mean (`0.865 -> 0.878` median, RMSE `123.2 -> 116.5 HU`), Held-Out T50 R2 `0.817 -> 0.843` mean (`0.835 -> 0.858` median; Case 9 `+0.076` T00 / `+0.096` T50).
  3. Per-lung tight-bbox `(22, 30, 20)` 3D B-spline SDFs (`mode='nearest'`, fixing a 1-px `cval=0.0` bbox-face seam caught visually on Cases 6 and 9) + 2.5 mm orientation-dependent pleural/diaphragm partial volume (`sigma_xy = 1.15 mm, k_z = 0.38, delta = -0.10 mm`): Lung SDF Dice `0.9730 -> 0.9805` mean; T00 Body R2 `0.863 -> 0.885` mean (`0.878 -> 0.897` median, RMSE `106.9 HU`), Held-Out T50 R2 `0.842 -> 0.857` mean (`0.858 -> 0.875` median).
  4. T00 parametric Deep Muscular-Fascia subcutaneous fat thickness spline `D_fat_0` (`(12, 16, 16)`, convected across phases via `sd_fascia(t) = D_fat_0 + sd_skin(t)` with no T50 interior CT fitting) + T00 mediastinal/visceral adipose spline `F_visc_0` (`(12, 16, 16)`): T00 Body R2 `0.885 -> 0.895` mean (`0.897 -> 0.905` median, RMSE `102.1 HU`), Held-Out T50 R2 `0.857 -> 0.868` mean (`0.875 -> 0.883` median).
  5. Two-compartment thoracic skeleton (outer cortical shell `~529 HU` + inner trabecular marrow core `~195 HU`, excluding the `<85 HU` spinal canal) + hierarchical whole-lung quadratic + Empirical-Bayes regularized 5-lobe parenchymal density offsets/gradients (preventing quadratic extrapolation blowup on FOV-clipped lobes in Cases 9 and 10): T00 Body R2 `0.895 -> 0.906` mean (`0.905 -> 0.919` median, RMSE `96.5 HU` mean / `95.1 HU` median; 7 of 10 cases `> 0.90`, 8 of 10 `< 100 HU` RMSE), Held-Out T50 Body R2 `0.868 -> 0.881` mean (`0.883 -> 0.899` median; 5 of 10 cases `> 0.911`), at `37.6x to 87.7x` compression.
- Clinical physics validation across all 10 DIR-Lab 4DCT cases:
  1. 360-degree radiotherapy Water-Equivalent Path Length (`WEPL`, bilinear stoichiometric HU-to-RSP inside the TPS External body contour, 300 internal lung targets x 36 coplanar gantry angles = 10,800 rays/case/phase, 216,000 rays total): T00 median `|dWEPL|` dropped from `2.48 mm` (`3.75 mm` mean, `4.1%`) to `1.20 mm` (`1.74 mm` mean, `1.9%` of the `90.7 mm` mean radiological path, `-0.21 mm` signed bias); Held-Out T50 median `|dWEPL|` dropped from `2.45 mm` (`4.0%`) to `1.41 mm` (`2.05 mm` mean, `2.2%`).
  2. Held-out inhalation (`T70` and `T80`) real-CT hysteresis test (10-phase leave-one-phase-out; 3D ZNCC vessel-patch tracker verified at `1.17 mm` mean / `1.21 mm` median error against manual DIR-Lab `4D-75` intermediate landmarks; observed 3D loop separation `2.96 mm` mean / `3.13 mm` median, up to `4.24 mm` on Case 8): scored directly on untouched `T70` and `T80` real CT 3D target patches, 2-DOF reversible nonlinear volume `[v, v(1-v)]` gave no gain over 1-DOF linear volume `[v]` (`ZNCC 0.6585 -> 0.6546`, patch RMSE `102.7 -> 101.4 HU`), whereas 2-DOF 5DCT airflow hysteresis `[v, dv/dt]` raised ZNCC to `0.7393` (winning 9 of 10 cases vs 1-DOF volume and 10 of 10 cases vs 2-DOF reversible nonlinear volume) and reduced unseen `T70/T80` patch RMSE to `90.4 HU`.
  3. Treatment-room surrogate-to-3D-motion forward prediction (`T00 -> T50`, 3,000 manual landmarks across cases 1 to 10, strict 10-fold LOCO driving the T00 `VoxelElasticMesh` with no 3D T50 CT): static T00 `8.46 mm` mean (`6.95 mm` mean of medians) -> zero-dose optical SGRT exterior skin surface `5.44 mm` (`4.74 mm` mean of medians, `4.02 mm` median of medians) -> single planar 2D AP kV DRR dome-crest + SGRT `4.46 mm` (`3.95 mm` mean of medians, `3.63 mm` median of medians) -> orthogonal stereo 2D AP + Lateral kV DRRs `3.72 mm` (`3.20 mm` mean of medians, `3.04 mm` median of medians) -> full 3D 4DCT vessel-matched EM-FEM program `2.04 mm` (`1.77 mm` mean of medians, `1.92 mm` median of medians).
- 4D-Lung readers (`scripts/fourdlung_fetch.py`, `scripts/fourdlung.py`, December 16, 2026): list and fetch 4DCT sessions from the IDC copy of TCIA 4D-Lung; read the 10 phase series and per-phase RTSTRUCT contours, rasterize them onto the CT grids, and report tumor, node, fiducial marker and lung centroid ranges and the contour-based ITV. Checked on one session only (patient 101_HM10395, session 1): contours fall on the expected tissue by mean HU. Data under D:/Thomas-lab/data/4dlung are not tracked.
- Skin and lung-volume tests (`scripts/skin_volume_test.py`, `scripts/tumor_range_vs_skin_lung.py`, December 16, 2026; notes `notes/skin_volume_test.md`, `notes/tumor_range_4dlung.md`): front-skin motion against lung volume on the DIR-Lab 4DCT (10 cases) and 4D-Lung (20 patients); skin and lung-volume measures against the tumor SI range on 19 4D-Lung patients. Spearman correlation with the tumor range: lung volume range +0.14, front-skin swept volume -0.14 (n 19), lung base shift +0.51 (n 16); in leave-one-patient-out prediction no model beat the mean of the other patients by more than 0.14 mm. Results files under results/ are not tracked.

## Update (branch `agy/physics-motion-upgrade`: 5-lobe pleural fissure sheets, 20-patient/40-scan Population CT Code, Live `/code` Explorer & viewer review fixes)

- True 5-lobe visceral pleural fissure sheets & lobe-isolated vessels (`scripts/parametric_ct_layers.py`, `scripts/build_4dct_viewer_data.py`, `scripts/viewer_4dct/index.html`):
  - Separates the `(22, 30, 20)` outer lung SDF interiors with three smooth `(10, 14, 10)` fissure level-sets ($\psi_{L,\text{obl}}, \psi_{R,\text{obl}}, \psi_{R,\text{hor}}$ = `4,200` canonical fissure numbers, convected across phases via 2-step semi-Lagrangian backward advection), composites orientation-aware sub-voxel visceral pleural membranes (`t_fiss` ~ `0.32-0.44 mm`), and isolates vessel tree extraction per lobe (`1..5`) so branches never bridge across inter-lobar fissures.
  - Across all 10 DIR-Lab 4DCT cases (`results/viewer_4dct/case_01..10_meta.json`): 5-Lobe Dice reaches `0.951` median (`0.942` mean) on `T00` and `0.938` median (`0.931` mean) on held-out `T50`; whole-body `T00` `R2` is `0.907` mean / `0.919` median (`0.883` mean / `0.900` median on held-out `T50`); 300-landmark TRE averages `2.05 mm`.
- 20-patient / 40-scan Population CT Code & strict 20-fold LOPO evaluation (`scripts/smpl_thorax_codec.py`, `scripts/population_smpl_thorax.py`, `scripts/make_smpl_thorax_visuals.py`):
  - Encodes all 10 COPDgene (`Exhale/Inhale`) + 10 DIR-Lab 4DCT (`T50/T00`) patients into a homogeneous `(63,912`-number template + `6`-DOF Thoracic Similarity Frame `F_6 = [cz, cy, cx, Lz, Ly, Lx]`) canonical space with factorized 3-subspace shape PCA (`ext / cage / mat`) and a 2-DOF cross-regime breathing pose basis `[ln(V/V0), dy_chest/Ly]`.
  - Held-out 20-fold LOPO 3D CT synthesis from `6 + 15` (`21`) numbers achieves `0.849` median Lung Dice (`0.780` 5-Lobe Dice, `18.3 mm` 24-rib 3D RMSE) vs blurry Voxel-HU PCA (`0.746` Lung Dice, `0.000` 5-Lobe Dice); Full Patient CT Code achieves `0.992` Body Dice, `0.965` Lung Dice, `0.947` 5-Lobe Dice, and `+0.780` median In-Body `R2`.
  - Zero-dose `0 mGy` external 3D skin -> internal 3D CT prediction (20-fold LOPO): lifts Lung Dice from `0.624` (uninformed mean, `-0.759` In-Body `R2`) -> `0.748` (pure `0 mGy` optical skin, `+0.249` `R2`) -> `0.813` median (`0.727` 5-Lobe Dice, `+0.396` In-Body `R2`) with thoracic frame + optical skin.
  - 40-scan breathing pose prediction (20-fold LOPO): raises median Inhale Lung Dice from `0.850 -> 0.909` (`0.930` 4DCT, `0.868` COPDgene), cuts 24-rib 3D RMSE from `16.5 -> 11.6 mm`, and lifts median Inhale `R2` from `0.481 -> 0.576`; cross-regime `COPDgene -> 4DCT` achieves `0.925` Lung Dice (matching in-domain `0.926`).
- Live 23-Slider 4D CT Code Explorer (`scripts/build_code_explorer_data.py`, `scripts/viewer_4dct/code_explorer.html`, `scripts/serve_4dct_viewer.py` `/code` route):
  - Exports full 4D canonical real-CT volumes (`vol_4d` at `128 x 128 x 144` across all 10 measured phases on 4DCT and 6 DVF-warped phases on COPDgene), `code_explorer_basis.bin` (`4.60 MB`), and `code_explorer_meta.json`, decoding all 23 parameters (`6` Frame + `15` Shape + `2` Pose) in real time in browser JS with continuous `128 / 144`-slice scrubbing, mouse-wheel 3D scrolling, synchronized Real CT + CT Code breathing, 10-patient slider tracks, and a 10-patient × 23-parameter fingerprint heatmap.
- 4DCT viewer updates from `notes/for_agy.md`: separates fitted `T00` vs held-out `T50` $R^2$ and brings same-size Lung-Only $R^2$ to the headline scorecard; labels registration cards `"Uses Both Phases (Vessel Matching)"` alongside `No Reg`, `1-Scan Mean Field (LOCO)`, `TPS-ICP`, and published DIR baselines; separates interpretable parameters from B-spline knots and adds a `Physics & Not Modeled` panel; adds a per-phase `75-LM` error + comparator plot (`T60-T90: No manual landmarks`); reports slice-level `Lung-Only` / `Non-Lung Body` / `Whole Body` RMSE in Residual mode; and adds a bundle schema version guard (`v2`).
- Controlled 20-case CT Code physics test (`scripts/tps_icp_vessel_control.py`, `results/tps_icp_vessel_control.json`; fixed pre-chosen hyperparameters across all 10 COPDgene + 10 DIR-Lab 4DCT cases, evaluating 300-LM TRE plus interior 3D Jacobian folding, volume conservation, and inhale mass-conservation HU RMSE / correlation):
  - **Does `E ~ rho^(-2)` cross-cohort transfer?** On surface-only sliding FEM (`nu = 0.30`), density-heterogeneous `n = -2` beats homogeneous `n = 0` on `9 of 10` COPDgene cases (`5.77 -> 4.81 mm` median of medians), but drops to `3 of 10` on unseen DIR-Lab 4DCT (`2.29 -> 2.54 mm`) — failing to transfer across breathing regimes.
  - **Controlled non-physical `TPS` vs `Q1 Voxel-FEM` (`EM-TPS` vs `EM-FEM` on identical 5-lobe fissures and identical annealed Sinkhorn vessel matching):** Surface-only `TPS-ICP` matches homogeneous FEM (`3.19` vs `3.23 mm` 20-case median of medians). Adding vessel trees drives `EM-TPS` to `2.06 mm` (`2.63 mm` COPDgene, `1.81 mm` 4DCT, `0.00%` folded voxels on all `20/20` cases, `80.9 HU` inhale mass-conservation RMSE) vs `2.21 mm` for `EM-FEM` (`3.24 mm` COPDgene, `1.87 mm` 4DCT, `0.176%` median / `1.026%` max folded voxels, `114.1 HU` mass-conservation RMSE, higher `r(J, J_HU) = 0.221` vs `0.145`). `EM-FEM` beats `EM-TPS` on only `2 of 20` cases (`copd_09`, `d4_case09`): small-strain linear elasticity stiffens/folds locally around discrete point-spring vessel anchors under large breath-hold strains, showing that the anatomical 5-lobe fissure + vessel decomposition (not the linear-elastic PDE) carries the registration gain, while motivating continuum/hyperelastic constraints if smooth tissue strains are required.

## Build and run the local 4DCT & CT Code viewers

All viewer bundles stay local in gitignored `results/viewer_4dct/`.

1. Ensure `scripts/local_config.py` defines `DIRLAB_4DCT`, `TS4D`, and `DIBH`.
2. Build the 10-case 4DCT viewer bundles (`case_01..10_vols.npz` and `case_01..10_meta.json`, schema v2):
   - `python scripts/build_4dct_viewer_data.py`
3. Build the 20-patient `/code` explorer packs (`code_explorer_basis.bin`, `code_explorer_meta.json`, `explorer_pat_*.npz`):
   - `python scripts/build_code_explorer_data.py`
4. Start the localhost server (serves both `/` and `/code` on port `8765`, or pass any port):
   - `python scripts/serve_4dct_viewer.py 8765`
   - Open `http://127.0.0.1:8765/` (10-case 4DCT 5-lobe viewer) and `http://127.0.0.1:8765/code` (Live 23-slider 4D CT Code Explorer).
