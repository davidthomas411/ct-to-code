# From program parameters to physical quantities, and a tumor-motion test (December 16, 2026)

Literature values below come from web and PubMed search results and were not read in full unless stated; each needs checking against the paper before it goes into an abstract. Values marked "(ours)" were printed by runs in this repository. Values marked "(general knowledge)" are not from a source I opened.

## 1. What the current model contains

- The lung is a homogeneous linear-elastic body per lobe (E = 1, Poisson ratio 0.30, `scripts/fem_base.py`), driven by displacement of its boundary onto the observed inhale lobe surface, with sliding.
- With displacement boundary conditions and one E for the whole body, the displacement does not depend on E. The model has no stress units. The only physical constants that act are the Poisson ratio and the geometry.
- E becomes identifiable only when (a) E varies in space (for example with density, or a stiffer tumor), where the ratio matters, or (b) the load is a pressure or force. Absolute E cannot be fitted from displacements alone.
- Linear elasticity assumes small strain. In the COPDgene breath-holds the volume ratio is 1.25 to 2.06 (ours), so J is far from 1 and a hyperelastic law is needed there. Tidal 4DCT motion (J near 1.1) is closer to the linear range, which favors 4DCT for physical tests.

## 2. Parameter map

| Current quantity | Physical quantity | Bound or value | Source and status | How to obtain per patient |
|---|---|---|---|---|
| Lung HU (mean per structure, polynomial) | Mass density rho = air fraction times tissue density; rho = (1000 + HU) / 1000 g/cm3 now (tissue 1.0) | Parenchyma about 0.1 to 0.3 g/cm3; tissue density 1.04 in a two-compartment model | Search results; one paper gives 0.196 g/cm3 (-782 HU, free breathing) and about -884 HU with deep inspiration (paper not identified, calibration dependent) | Voxel HU with a scanner calibration check |
| J = det(I + grad u) | Local volume ratio, ventilation = J - 1 | Volume ratio 1.25 to 2.06 (ours, COPDgene); mass ratio inspiration over expiration 0.97 to 1.21, median 1.05 (ours, `copd_NN_ventilation.json`) | Ours | From the field, or rho_exp / rho_insp |
| Poisson ratio 0.30 (fixed) | Effective Poisson ratio of parenchyma | 0.41 to 0.45 (Lai-Fook and Hyatt, as quoted in a search result); 0.45 and E = 5 kPa used by Brock; models use 0.2 to 0.45 | Search results, not read in full | Fit within bounds; see section 3 |
| E (absent) | Young's modulus of parenchyma | From K = 4 P and shear modulus = 0.7 P (excised dog lung, Lai-Fook, as quoted): E = 9 K mu / (3 K + mu) = 1.98 P and nu = 0.42, with P the transpulmonary pressure. At P = 0.5 to 3 kPa, E is about 1 to 6 kPa. A conference abstract treats 4 to 8 kPa as normal and 1 to 3 kPa as reduced recoil. | Derived here from quoted relations; dog data; abstract not peer reviewed | Only the ratio E(x) / E_ref is identifiable from displacements |
| Density dependence of E (absent) | E(x) = E_ref (rho / rho_ref)^n | n between 1 and 3; prior n = 2 (open-cell foam scaling; general knowledge, not verified for lung) | General knowledge | Fit n per patient inside the bound |
| Tumor (absent) | Stiffer inclusion with soft-tissue density | Human ex vivo median 12.7 kPa (range 2.7 to 199) for tumors against 6.1 kPa for adjacent lung, ratio about 2; tumor HU gives density near 1.0 to 1.06 g/cm3 | Loshusan et al. 2024 as quoted in a search result; small specimen study | Tumor mask from the contour; ratio fitted in [1, 10] |
| Tumor attachment (absent) | Fixed to chest wall or mediastinum, or free | Binary; fixed tumors move less | Seppenwoolde et al. 2002 (abstract only) | From CT: tumor touching pleura or mediastinum |
| Sliding weight w_tang = 0.1 (numerical) | Friction coefficient at the pleura, or viscous traction | Friction coefficients tried 0, 0.1, 0.2 (Al-Mayah 2008); 0.045 and 0.078 measured at high and low speed (cited there). Viscous estimate: fluid viscosity about 1.5 times water (1.5 mPa s), film 10 to 40 micrometers, slip speed 7 mm/s (13.7 mm of slip in an assumed 2 s; ours for the slip, assumed for the time) gives a traction of 0.3 to 1 Pa, against lung stresses of about 1,000 Pa | Search results; estimate by me | Treat as free sliding with traction below about 1 Pa; fit a Coulomb coefficient in [0, 0.2] as a check |
| Rib hinge angle, 1 per rib (median 17.9 degrees, case 1; residual 7.6 mm) | Costovertebral rotation: pump-handle (transverse axis) and bucket-handle (anteroposterior axis) | A free 3-axis rotation leaves 2.3 mm, so one axis is too few; the anatomical axes should come from the rib neck direction | De Troyer 2011 (search result); angle ranges in degrees not found | Two angles per rib about anatomical axes; bound to be found |
| Diaphragm (absent) | Dome displacement along the cranio-caudal axis | Quiet breathing about 1 to 2 cm, deep breathing several cm (general knowledge, not verified) | General knowledge | Measured from the lung mask base or liver dome across phases |
| Global compliance (absent) | C = dV / dP; bulk modulus K = V / C | Static compliance 0.1 to 0.2 L/cmH2O and FRC 2.5 to 3.5 L give K of about 1.5 to 3 kPa (general knowledge) | General knowledge | Check only |

Conversion in order: (1) density map from HU; (2) E(x) = E_ref (rho / rho_ref)^n with a tumor ratio; (3) boundary conditions from the chest wall (rib angles) and the diaphragm instead of the observed inhale lobe surface; (4) fit the few free constants (n, nu, tumor ratio, attachment) inside the bounds above. These constants form a short physical vector per patient and, across a population, a prior for sampling phantoms.

## 3. Check run today: Poisson ratio inside the literature range (ours)

`NU=... TAG=... python scripts/fem_base.py 1 ... 10`, then `TAG=... python scripts/physical_check.py`. Median over the 10 COPDgene cases:

| nu | Landmark error, median of case medians, mm | J at most 0, median % of lung voxels | Mean J minus volume ratio | Density error, elastic J, HU | Regional J correlation with registration | Elastic beats one uniform J |
|---|---|---|---|---|---|---|
| 0.30 | 5.77 | 0.15 | 0.027 | 17.9 | 0.34 | 4 of 10 |
| 0.40 | 6.52 | 0.18 | 0.059 | 15.7 | 0.34 | 7 of 10 |
| 0.45 | 7.20 | 0.23 | 0.116 | 15.9 | 0.28 | 5 of 10 |
| 0.49 | 10.00 | 0.97 | 0.247 | 40.2 | 0.11 | 2 of 10 |

Registration reference: 15.0 HU density error; one uniform J: 16.9 HU; no change: 82.6 HU.
- Inside the literature range (0.40 to 0.45) the density error is lower than at 0.30 but the landmark error is higher, and the global volume match worsens. Near 0.49 the model locks and every measure degrades.
- No single homogeneous Poisson ratio is best on both. This is what density-dependent E and a hyperelastic law would address; it was not tested.

## 4. TCIA 4D-Lung (review)

Facts from the TCIA page, the IDC page and Hugo et al. 2017 (Med Phys, doi:10.1002/mp.12059); the paper text was partly read (about 60% as text, the rest summarized by a tool, so items from it need checking):
- 20 patients with non-small-cell lung cancer, 589 imaging sessions in total: 82 4DCT and 507 4DCBCT, each of 10 phases; 183 GB for everything (the 4DCBCT dominates). Licence CC BY 3.0. Download with the TCIA data retriever or `idc download 4d_lung` (idc-index).
- 4DCT: 16-slice helical scanner, 10 phases, 3 mm slices, in-plane 0.98 to 1.17 mm, one DICOM series per phase.
- Contours (RTSTRUCT): "Tumor", "LN", "LN2", gold markers A to D, Carina, Cord, Esoph, Heart, LL, RL, Trach, Vert, each with a per-phase suffix such as Tumor_c40. Tumor and involved nodes were drawn on all phases of all 4DCTs (80 of 82 delineated); organs on a subset. Each structure was drawn on one phase, copied to the others by rigid registration and adjusted by hand, so trajectories carry contouring error and some registration influence. No GTV or ITV names.
- Fiducials: 2 to 4 gold markers in 7 patients, a second, independent measure of tumor motion.
- Limits: sorting artifacts in the 4DCT (authors did not reacquire); 20 patients; contours on 4DCBCT are not in the dataset; tumor motion amplitudes are not tabulated in the paper text I saw; tumor sites are RUL, RLL, LUL, LLL and mediastinum (Table 2); tumor volumes 7 to 392 cc.
- Repeat 4DCT in 13 of 20 (paper) or 14 of 20 (TCIA page).

## 5. Tumor-motion test (design)

Question: does a model built from the CT and physical constants predict how far the tumor moves better than location alone?

- Truth: tumor centroid trajectory over the 10 phases from Tumor_cXX (peak-to-peak and per-axis amplitude, and the union over phases as the ITV); gold markers in 7 patients as a check on the contour trajectories.
- Drivers measured from the same 4DCT: diaphragm dome excursion, lung volume change, chest-wall expansion. A single CT does not contain the breathing amplitude, which varies between sessions; the test therefore scores the response of the tumor to a given driver, and separately how well the driver can be predicted from an earlier session of the same patient.
- Prediction levels: (L0) population mean amplitude; (L1) regression of amplitude on tumor position in the lung and diaphragm excursion (the relationship reported by Liu et al. 2007: amplitude associated with diaphragm motion, SI position, GTV size and T stage; 95% of 166 tumors moved under 1.34 cm SI, 0.40 cm lateral, 0.59 cm AP, as quoted in a search result); (L2) the elastic program driven by the measured diaphragm and chest-wall motion, with tumor inclusion, attachment and the bounded constants of section 2.
- Primary endpoint: absolute error of SI peak-to-peak amplitude, mm, one value per patient (baseline session), paired comparison of L2 against L1 across 20 patients; secondary: per-axis error, ITV volume ratio and Dice, fraction of patients within 2 mm. Fix these before looking at results.
- Second use of the repeat sessions (13 or 14 patients): predict a later session from the first session's anatomy and driver, to measure how much is anatomy and how much is session-to-session breathing.
- Size: 20 patients is enough to test a difference of a couple of millimeters, not to learn a population prior. The 1,000-scan set has no motion or tumors; it supports the anatomical prior only. More tumor 4DCT would come from a clinical archive, if available and permitted.

Work needed (not done): DICOM to NIfTI per phase for the 4DCT series; read RTSTRUCT (a DICOM-RT reader); TotalSegmentator on end-exhale and end-inhale phases of the 20 baseline sessions (all 10 phases: 200 volumes); a tumor inclusion in the program; a driver extractor; the bounded fit. Estimated at 3 to 4 weeks, with the deadline January 26, 2027 about 6 weeks away; this estimate is mine and untested.

## Sources (search results, not all read in full)

- TCIA 4D-Lung: https://www.cancerimagingarchive.net/collection/4d-lung/ ; IDC: https://portal.imaging.datacommons.cancer.gov/collections/4d_lung ; Hugo et al.: https://pmc.ncbi.nlm.nih.gov/articles/PMC5912888
- Lai-Fook, surface forces in lungs III: https://www.jci.org/references/scholar/23631/B49
- Al-Mayah et al. (friction, compressibility): https://pmc.ncbi.nlm.nih.gov/articles/PMC2852453 ; Brock et al. values as cited in https://pmc.ncbi.nlm.nih.gov/articles/PMC4652597 ; Al-Mayah 2010: https://pmc.ncbi.nlm.nih.gov/articles/PMC3156562
- Human lung and tumor Young's moduli: https://www.gavinpublishers.com/article/view/youngs-moduli-of-human-lung-parenchyma-and-tumours
- Pleural lubrication: https://pmc.ncbi.nlm.nih.gov/articles/PMC2440696 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC2947207 ; https://publications.ersnet.org/content/erj/20/6/1545
- Rib mechanics: https://fmed.uba.ar/sites/default/files/2020-05/detroyer2011.pdf
- Tumor motion: Seppenwoolde et al., Int J Radiat Oncol Biol Phys 2002;53:822-834 (abstract only); Liu et al., Int J Radiat Oncol Biol Phys 2007;68:531-540 (abstract level, via a search summary)

## 6. Interpolation control (December 16, 2026; `scripts/interp_control.py`, 10 COPDgene cases)

Question: is the elastic interior better than a non-physical smooth fill of the same boundary data? Median over cases of the per-case median landmark error, mm (landmarks 300 per case; about 160 to 230 of them within 10 mm of a lobe boundary node):

| Method | All | 10 mm or deeper from the boundary |
|---|---|---|
| No registration | 22.79 | |
| Elastic sliding solve (fixed, no tuned parameter) | 5.77 | 5.60 |
| Thin-plate-spline fill of the elastic solve's boundary displacements, smoothing 1e5 (chosen from four values after seeing the results) | 5.84 | 5.43 |
| Affine map fitted to the same boundary displacements | 6.89 | 6.47 |
| Thin-plate-spline, smoothing 1e7 / 1e3 / 0 | 6.79 / 7.00 / 8.66 | |
| Same fits using only the normal component of the boundary displacement (tangential slip removed) | 18.57 (thin-plate), 18.70 (affine) | 19.31, 20.01 |

- The elastic interior is not better than a tuned smooth fill of the same boundary displacements (5.77 and 5.84 mm; the fill is better at depth, 5.43 against 5.60). It is better than the affine map (lower in 9 of 10 cases, by 0.83 mm on average) and than the untuned or poorly smoothed fills (1.5 to 3.3 mm).
- Without the tangential part of the boundary displacement the error is 18.6 mm, close to no registration. The boundary data from the observed inhale surface carry only the normal displacement; the tangential slip comes from the elastic sliding solve. The physics matters at the boundary (sliding), and the interior fill after that is not specific to elasticity.
- Limits: the fills receive the elastic solve's slip, so this does not test whether the slip is physically right; the smoothing value was picked after seeing the results (this favors the control); a non-physical way to find the tangential slip (for example a surface correspondence from the lung surface programs) was not run and would be the fair competitor for the sliding step.

### Surface-correspondence control (`scripts/surface_corr_control.py`, same cases)

Competitor for the sliding step: a non-physical, star-shaped correspondence between the exhale and inhale lobe surfaces (radial from each lobe's centroid, the correspondence of the lung surface programs), then the same interior fills. Median over cases of the per-case median landmark error, mm:

| Data | No registration | Elastic sliding solve | Radial correspondence + thin-plate fill | Radial correspondence + affine | Elastic solve's boundary, normal part only |
|---|---|---|---|---|---|
| COPDgene, 10 cases (exhale to inhale) | 22.79 | 5.77 | 6.82 | 7.04 | 18.57 |
| 4DCT, 10 cases (T50 to T00) | 6.77 | 2.29 | 2.91 | 3.00 | 4.81 |

- The elastic solve is lower than the radial correspondence in 10 of 10 COPDgene cases (mean difference 1.35 mm; at depth 5.60 against 6.59 mm) and 9 of 10 4DCT cases (mean difference 0.78 mm).
- The radial correspondence recovers most of the tangential motion (18.6 to 6.8 mm on COPDgene), so most of the gain of the sliding step is geometry that a simple correspondence also supplies; the elastic rule adds about 1 mm on COPDgene and 0.6 to 0.8 mm on 4DCT.
- Limits: one non-physical competitor, not the best one available (a regularized surface registration, or vessel and airway matching, were not tried); the elastic solve uses a fixed Poisson ratio of 0.30 and numerical sliding weights, none tuned; the interior fills were not re-tuned; the 4DCT numbers use TotalSegmentator lobes of the T50 and T00 phases only.

## 7. Density-dependent E (December 16, 2026; `EXP_N` in `scripts/fem_base.py`, 10 COPDgene cases)

E per element = (exhale density of the element / lobe median density)^n, density = (1000 + HU) / 1000 of the exhale CT on the 3x coarser grid, scale clipped to 0.2 to 5; n = 0 is the homogeneous model. Median over cases:

| nu | n | Landmark error, mm | Density error with elastic J, HU (uniform J 16.9, registration 15.0) | Regional J correlation with registration | Elastic beats uniform J |
|---|---|---|---|---|---|
| 0.30 | +3 | 7.64 | 21.9 | 0.16 | 0 of 10 |
| 0.30 | +2 | 7.15 | 20.9 | 0.20 | 2 of 10 |
| 0.30 | +1 | 6.53 | 19.6 | 0.26 | 3 of 10 |
| 0.30 | 0 | 5.77 | 17.9 | 0.34 | 4 of 10 |
| 0.30 | -1 | 5.22 | 16.0 | 0.41 | 4 of 10 |
| 0.30 | -2 | 4.81 | 16.1 | 0.45 | 7 of 10 |
| 0.30 | -3 | 4.93 | 17.2 | 0.46 | 6 of 10 |
| 0.30 | -4 | 5.41 | 19.8 | 0.45 | 4 of 10 |
| 0.40 | 0 | 6.52 | 15.7 | 0.34 | 7 of 10 |
| 0.40 | -2 | 5.53 | 16.4 | 0.43 | 6 of 10 |
| 0.40 | -3 | 5.84 | 21.4 | 0.43 | 4 of 10 |
| 0.40 | +1 / +2 | 7.17 / 7.73 | 17.8 / 19.6 | 0.24 / 0.17 | 4 / 3 of 10 |

- Stiffer where the lung is denser (positive n, the open-cell foam scaling I had listed as the prior) makes every measure worse. Softer where it is denser (negative n) improves them, with an interior optimum at n = -2.
- Direction is consistent with parenchymal moduli rising with inflation (Lai-Fook: shear and bulk moduli proportional to transpulmonary pressure, as quoted in section 2): less dense, more inflated tissue is stiffer, so dense tissue deforms more. The prior in section 2 (n between 1 and 3, positive) had the wrong sign for this purpose and is replaced by a range of about -3 to -1.
- n = -2 is better than n = 0 in 9 of 10 cases (mean gain 0.74 mm at nu = 0.30, 0.89 mm at nu = 0.40). Leave-one-case-out choice of n from {0, -1, -2, -3, -4} picks -2 in every fold: held-out median 4.81 mm against 5.77 (nu = 0.30); at nu = 0.40, 5.53 against 6.52.
- With a literature-range Poisson ratio (0.40) the heterogeneous model (5.53 mm) is better than the homogeneous model at 0.30 (5.77 mm), and gives a density error of 16.4 HU.
- Limits: one parameter chosen on the same 10 cases (the leave-one-case-out choice is stable, but the cases are few); the landmark error is still far from the registration (1.5 mm) and the density error is not lower than one uniform J (16.9) in a clear way (16.1); the density field is the exhale CT, which in a COPD cohort includes emphysema, where tissue destruction would lower stiffness, so the sign may not hold in other cohorts; no 4DCT run; clip range 0.2 to 5 binds for large |n|.

## 8. Stronger non-physical competitor: TPS-ICP (`scripts/tps_icp_control.py`, December 16, 2026)

Non-rigid ICP of each exhale lobe surface to the inhale lobe surface with thin-plate-spline regularization (25 iterations, smoothing annealed from 1e6 to a final value, centroid translation start, outlier rejection); no elasticity, no mass, no sliding rule. Final smoothing 1e5, 1e4 or 1e3 per run; the best single value over the 10 cases (1e4) was kept, chosen after seeing the results. Median over cases of the per-case median landmark error, mm:

| Data | No registration | Radial correspondence | Elastic, homogeneous (nu 0.30, n = 0) | TPS-ICP (1e4) | Elastic, n = -2 (nu 0.30) |
|---|---|---|---|---|---|
| COPDgene | 22.79 | 6.82 | 5.77 | 5.36 | 4.81 |
| 4DCT T50 to T00 | 6.76 | 2.91 | 2.30 | 2.30 | not run |

- A regularized surface registration matches or beats the homogeneous elastic solve: on COPDgene it is lower in 7 of 10 cases (mean difference 0.37 mm); on 4DCT the two are equal (elastic lower in 4 of 10, mean difference 0.06 mm).
- The earlier statement that the elastic sliding beats a non-physical correspondence by about 1 mm holds only against the weak radial competitor. Against TPS-ICP, the homogeneous elastic model shows no advantage.
- The density-dependent elastic model (n = -2) is lower than TPS-ICP in 7 of 10 COPDgene cases (mean difference 0.37 mm). Both choices (n, final smoothing) were made on the same cases, so this is a small and not yet independent margin.
- Not tried: surface registration with additional constraints (vessels, airways, fissures), which the vessel-matching pipeline uses and which gives 3.7 mm (COPDgene) and 1.84 mm (4DCT).

## 9. Poisson ratio at tidal strain, and the bounded fit

4DCT (T50 to T00, tidal breathing, 10 cases), homogeneous elastic model, median of case medians: nu 0.30: 2.27 mm; nu 0.40: 2.29 mm; nu 0.45: 2.50 mm.
- At tidal strain a literature Poisson ratio (0.40) costs nothing; on COPDgene (volume ratio 1.25 to 2.06) it costs 0.75 mm (5.77 to 6.52). This agrees with a finite-strain explanation (linear elasticity is a small-strain law) but does not prove it.
- Bounded fit on COPDgene, parameters restricted to nu in [0.40, 0.45] and n in [-3, -1]: best is nu = 0.40, n = -2 at 5.53 mm; unrestricted (nu down to 0.30): 4.81 mm. The restriction costs 0.72 mm on COPDgene and about 0.02 mm at nu = 0.40 on 4DCT (n = -2 was not run on 4DCT).
- Leave-one-case-out choice of n selects -2 in every fold at both Poisson ratios.

### Density-dependent E on the 4DCT cases (tidal breathing, T50 to T00, 10 cases; `KIND=d4`, density from the T50 CT)

Median of case medians, mm: n = 0: 2.27; n = -1: 2.40; n = -2: 2.54; n = -3: 2.68 (nu 0.30). With nu = 0.40: n = 0: 2.29; n = -2: 2.67. n = -2 is better than n = 0 in 3 of 10 cases (mean change +0.12 mm worse); leave-one-case-out selection of n picks 0 in every fold. Elastic n = -2 is lower than TPS-ICP (2.30) in 2 of 10 cases.
- The improvement seen on COPDgene (5.77 to 4.81 mm at n = -2) does not appear at tidal strain on 4DCT; the heterogeneous model is slightly worse there.
- Possible reasons, not tested: strong regional differences in inflation and in tissue state in the COPDgene breath-holds (volume ratio 1.25 to 2.06, COPD cohort) that a density-based stiffness absorbs, against small, nearly uniform tidal strain; cohort differences (COPD against lung cancer patients); the 4DCT floor of about 1.5 mm leaves little room.
- The density exponent is therefore a COPDgene finding so far, not a general one. A physical reading (moduli rising with inflation) predicts an effect that grows with strain; the two datasets are consistent with that but differ in cohort as well as strain, so this is not a test of it.

## 10. Anatomy plus physics without an observed driver, 4DCT (December 16, 2026; `ATLAS_FEM=1 ONLY_KIND=d4 TARGET=fem python scripts/lung_predict.py`)

Question (step 2 of the single-scan-to-4DCT test): given only the exhale scan, does the patient's own anatomy with a physical lung model predict T50 to T00 motion better than the mean motion of other patients? Leave one case out over the 10 4DCT cases; landmark error, median over cases of per-case medians, mm. Atlas = mean displacement field of the other 9 cases in canonical lung coordinates (the elastic per-lobe fields of the observed inhale scans, `fem_base.py`), regressor N = no observed number, A = the lung volume change.

| Method | N (no number) | A (lung volume change given) |
|---|---|---|
| No registration | 6.77 | 6.77 |
| Atlas alone | 3.45 | 3.24 |
| Atlas normal displacement on the patient's boundary, elastic lung decides slip and interior | 5.09 | 5.02 |
| Atlas displacement (all components) on the boundary, elastic lung fills the interior | 3.30 | 3.04 |
| Atlas scaled by the best single factor per case (uses the answer: a bound) | 2.90 | |

- Using the atlas only for the normal motion and letting the elastic lung find the slip is worse than the atlas (lower in 2 of 10 cases, 1.0 mm worse on average); the observed inhale surface that made the slip step work in the registration setting is not available here.
- Filling the interior with the elastic lung under the full atlas boundary motion changes the error by 0.15 mm (lower in 7 of 10 cases). Anatomy plus physics adds almost nothing to the mean field.
- The amplitude is the largest unknown: the best global scale on the mean field per case ranges from 0.3 to 1.6 (SD 0.39). In cases 1 and 2 the atlas error (5.5, 3.5 mm) is larger than no registration (2.8, 2.9 mm). Even with the amplitude known exactly the error is 2.9 mm, so the pattern of the motion also varies between patients.
- Not tested: a measured weak amplitude (blur, dome height, respiratory rate), tumor motion, a non-COPD cohort for density-dependent stiffness. The 4DCT landmarks (T50 and T00 only) have a reading floor of about 1.5 mm.

## 11. Amplitude from the exhale anatomy (December 16, 2026; `scripts/amplitude_from_anatomy.py`, 4DCT, 10 cases, leave one case out)

The mean motion field scaled by one factor per case; the factor predicted from one number of the exhale scan by a line fitted on the other nine cases (target: each case's best factor, found with the landmarks).

| Number from the exhale scan | Correlation with the best factor (n = 10) | Held-out median error, mm |
|---|---|---|
| Lung volume | +0.17 | 3.84 |
| Lung height (SI) | +0.06 | 3.76 |
| Lung depth (AP) | +0.31 | 3.60 |
| Lung width (LR) | +0.45 | 3.44 |
| (mean field, factor 1) | | 3.45 |
| (best factor per case, uses the answer) | | 2.90 |

- No size number predicts the amplitude: held-out errors are the same as or worse than the unscaled mean field (3.45 mm); none of the correlations is distinguishable from zero with 10 cases (r = 0.45 corresponds to p of about 0.2).
- Best factors: 0.3, 0.4, 0.8, 1.0, 0.6, 1.1, 1.4, 1.6, 0.8, 0.7 (case 8 is at the edge of the grid, 1.6).
- Four candidate numbers screened on 10 cases; a positive result would have been optimistic, and this is a negative one. This does not exclude features not tested (blur, dome height, respiratory rate, weight, age, breathing instructions).
