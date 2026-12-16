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
