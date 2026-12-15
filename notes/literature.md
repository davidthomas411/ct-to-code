# Prior work

Notes from searches on December 15, 2026. Methods and numbers came from automatic summaries of each paper's full text, not the text itself; check an exact number against the paper before reuse. "(not read in full)" marks a paper seen only as an abstract or search result.

## Body surface to internal anatomy, with a prior CT

Population-trained prediction of the interior from a reference CT and a surface change is published for lung.

- [Chen 2026](https://doi.org/10.1002/acm2.70930), J Appl Clin Med Phys. Reference CT, reference GTV and a signed surface-difference map go into a 3D nnU-Net that predicts the GTV at each 4DCT phase. 119 patients: 75 train, 16 internal test, 28 external test. Internal Dice 0.90, HD95 2.44 mm; external Dice 0.88 and 0.90. Surfaces are 4DCT body contours, not camera data. GTV only. No uncertainty estimate. The authors list missing SGRT validation as a limitation.
- [Zhang 2025](https://doi.org/10.1002/mp.17804), Med Phys. Body-mask deformation features predict the tissue deformation field, which warps the reference CT. Trained on 62 private 4DCTs, tested without fine-tuning on 80 TCIA 4D-Lung sets from 20 patients. Image metrics only (RMSE 61 HU, SSIM 0.990); no landmark or mm error.
- Ranjbar 2019, Med Phys 46(12):5407 (PMC6941204; DOI not checked). VisionRT surface plus a 4DCT motion model, one patient, patient-specific.

Open after these: real camera data, calibrated uncertainty, whole organs, scale past about 100 patients, landmark error on DIR-Lab.

## Body surface to anatomy, no prior CT

- [Keller 2024](https://doi.org/10.1109/CVPR52733.2024.00334), HIT, CVPR (DOI not checked). An implicit function conditioned on SMPL shape and pose predicts fat, lean tissue or long bone per 3D point. 442 prone whole-body MRI scans. Dice 0.78 to 0.81 lean tissue, 0.55 to 0.58 subcutaneous fat, 0.46 to 0.52 bone. No breathing. Model and dataset released.
- [Keller 2023](https://doi.org/10.1145/3618381), SKEL, ACM Trans Graph (not read in full; DOI not checked). SMPL re-rigged with a biomechanical skeleton. The closest existing "medical SMPL"; no organs and no breathing.
- MICCAI 2026 Off-Grid workshop, "Surface-Conditioned Implicit Reconstruction of Internal Anatomy for Automated Patient Positioning". 4,780 train and 1,454 test NAKO subjects, 20 structures, ASSD 2.95 mm. Code: github.com/multimodallearning/implicit-anatomy.

## Physics-based breathing models

- [Boysen 2026](https://doi.org/10.59275/j.melba.2026-1ba1), PRISM-RM, MELBA. Implicit neural representation of respiratory motion with a neo-Hookean regularizer. Patient-specific, 11 patients, simulated spirometry surrogate, landmark error 1.92 to 2.83 mm.
- Fuerst 2012, DOI 10.1007/978-3-642-33454-2_70 (not read in full; DOI not checked). Personalized biomechanical lung model, 3.88 mm landmark error on 5 DIR-Lab 4DCT cases.
- Zhang 2016, BioMed Eng OnLine, DOI 10.1186/s12938-016-0132-y (not read in full; DOI not checked). Finite element thorax with rib cage, intercostal muscles and diaphragm; reproduces pump-handle and bucket-handle rib motion.
- XCAT phantoms (Segars and colleagues; not read in full). NURBS anatomy with a respiratory model driven by diaphragm and chest-wall parameters; fitted to patient CT by a template transform. This is the existing parametric-anatomy precedent.
- [Zhang 2026](https://doi.org/10.48550/arXiv.2607.02156) (not read in full). Articulated digital twin from one CT using SMPL; rigid regions only, no organ sliding.

## Gaussians and particles

Each piece exists separately; no paper found uses them as tissue particles with template identity and material properties.

- [Li 2024](https://doi.org/10.48550/arXiv.2406.03394), GaussianDIR. Gaussians represent the deformation field, not tissue. 0.97 mm mean landmark error on DIR-Lab 4DCT.
- [Gao 2025](https://doi.org/10.48550/arXiv.2505.17338), Render-FM. Feed-forward CT to Gaussians for rendering, trained on 991 scans. No motion or physics.
- PMF-STGR (PMC12340700; DOI not found). Gaussians for reference anatomy and motion bases from CBCT projections, one patient at a time, about 40 minutes.
- [Xie 2023](https://doi.org/10.48550/arXiv.2311.12198), PhysGaussian (not read in full; DOI not checked). Continuum mechanics on Gaussian particles, for graphics.
- Also seen, not read in full: X2-Gaussian (arXiv 2503.21779), DIGS (2506.22280), BreathSplat (2611.33392), bronchoscopy mesh-anchored Gaussians (2604.28179), Simplicits (2407.09497).

## Image to code

- Dust (sandflow.ai/dust). Open-weights model that writes a 3D object as a Python program from photos, text or dimensioned sheets, in one pass. Its page describes no physics and no verification step, and no medical use.
- NV-Generate-CT (huggingface.co/nvidia/NV-Generate-CT). Latent diffusion model that generates CT volumes with paired masks for up to 127 classes, including colon, small bowel and duodenum. Research use only. Test runs used 80 GB GPUs for 512-cubed volumes.

No paper was found that writes a patient's CT as an editable parametric program and scores it in mm. That is a search result, not a confirmed gap.

## Reference values for landmark error

DIR-Lab 4DCT, mean over 10 cases, as quoted in the GaussianDIR paper: GaussianDIR 0.97 mm, pTV 0.95, ccIDIR 1.04, IDIR 1.07, FireANTs 2.24, Demons 2.45, Greedy 2.60. These are for the 4DCT cases, not the COPDgene pairs used here. For the COPDgene pairs, the dibh-itv GPU registration gives median 1.5 mm, mean 2.2 mm.

## Added December 15, 2026 (later): embeddings, compact CT representations, tree and rib-cage work

"Read" means the page was fetched and read. Everything else comes from search-result summaries only; check the paper before quoting a number.

### Google CT Foundation (read)

- Google Research blog, "Taking medical imaging embeddings 3D", October 21, 2024 (https://research.google/blog/taking-medical-imaging-embeddings-3d/).
- Output: a 1,408-dimensional vector per CT volume. Input: DICOM through an API. Built on VideoCoCa (arXiv 2212.04979), which pools slice features; the post does not say whether the encoder is truly volumetric. Trained on over 500,000 de-identified CT volumes paired with radiology reports (captioning and contrastive losses).
- Use: frozen embeddings, small downstream classifiers (MLP or logistic regression) trained on CPU. Evaluated by AUC against amount of training data on six binary tasks (intracranial hemorrhage, chest and heart calcification, lung cancer from NLST, abdominal lesions, kidney stones, aortic aneurysm) plus body-part classification. The text states "over 0.8 AUC" with limited data on all but one harder task; per-task numbers are in a figure only.
- Access: research use through an API on request, not for patient care. Weights are not indicated as released.

### Other compact or structured CT representations (search summaries only)

- GSToken, arXiv 2608.17425 (August 2026): Gaussian tokens with explicit center, scale and rotation per token for 3D medical images; brain MRI tumor segmentation on BraTS 2021 with a frozen-token probe. "Compact" means information per token at a fixed token budget; no compression ratio seen.
- VOLT, arXiv 2612.17316: discrete latent tokenizer for 3D medical volumes. ORCA, arXiv 2608.00345: training-free compression of CT visual tokens for vision-language models.
- Implicit-neural-representation and learned-codec compression of CT volumes (survey arXiv 2507.10615; DeepSTD, PMC12901310; UniCompress, arXiv 2405.16850). These target reconstruction at a stored size.
- Organ-level features from TotalSegmentator masks: radiomics on cardiac structures (accuracy 87.5% against 67.5% for a raw-CT model on ASOCA, one small dataset), CT-IDP (over 900 organ descriptors), ORACLE-CT (organ-pooled foundation features, AUROC 0.86 on CT-RATE), TotalFM (organ-separated pretraining). Nothing seen compares hand-built structure features with foundation embeddings on the same task.
- Raptor, arXiv 2507.08254, VoxelFM, arXiv 2604.04133, SPECTRE, arXiv 2511.17209: other CT embedding models.

### Vessel and airway tree registration (search summaries only)

- Hansen and colleagues, arXiv 1909.07818: point-set registration of COPD lungs, DIR-Lab COPD keypoints, about 4.7 mm residual for a discrete-optimization baseline.
- Zhai and colleagues (Springer 10.1007/978-3-030-00934-2_58): vessel-tree matching as point-set registration with GMMs.
- Pan and colleagues (CVPR 2016 workshop): currents and varifolds for lung vessel and airway trees; currents-based registration with vessel curves plus surfaces, median error 1.85 mm (reported in a related abstract).
- Cao and colleagues (PMC3515912): a vesselness term in intensity registration reduced landmark error by about 25% from roughly 1 mm.
- Tschirren and colleagues (PMC2077841): airway tree branchpoint matching with association graphs, about 97% correct labels.
- No paper seen reports DIR-Lab landmark error for centerline-tree matching as the whole method.

### Rib cage and spine models (search summaries only)

- Moreau and colleagues (lirmm.fr, MFCA 2017): articulated statistical shape model of the rib cage, rib shape separated from pose relative to the spine; 26 CT scans reported in a companion abstract (ESB 2017).
- PubMed 28612467: statistical model from 20,627 ribs in 1,042 adult CTs.
- PubMed 24529962: in vivo thorax modeling from costovertebral joint kinematics (content not confirmed).
- Dworzak and colleagues (Int J CARS 2010): rib cage shape model fitted to radiographs.
- Springer s11044-024-10034-0: multibody thoracic spine and rib cage model; the authors state it does not model breathing.

### Body models fitted to CT (search summaries only; added December 15, 2026, later)

- BOSS, "Bones, Organs and Skin Shape Model", arXiv 2303.04923 (2023): skin, skeleton and organs as one parameterized model in the SMPL framework, learned from about 300 public whole-body and partial CTs; reported average error 3.6 mm for bones and 8.8 mm for organs. This is the nearest prior work to a body model with internal anatomy and narrows the novelty claim.
- "Patient-Specific Articulated Digital Twins from a Single Full-Body CT Scan", arXiv 2607.02156 (2026): SMPL fitted to the CT body surface, overall chamfer distance 15.8 +/- 4.0 mm, 95.9% of the CT skeleton enclosed; the authors note SMPL cannot represent patient-specific soft-tissue distribution.
- SAMe (arXiv 2604.25646): SMPL-H fitted to CT-derived skin, organs anchored to a rig, for robotic ultrasound. HIT (CVPR 2024): internal tissue from the SMPL surface.
- SMPL-X (Pavlakos and colleagues, CVPR 2019): 10,475 vertices, 54 joints including hands, face and eyes. Model files need registration and are licensed for non-commercial scientific research; redistribution is not allowed (project license page, per a search summary; check the current terms).

### 5DCT and breathing motion models with hysteresis (added December 15, 2026, later)

Read: Thomas 2014 (full text, author manuscript PDF) and Lauria 2025 (full text PDF). Other entries are citations inside those papers, not read.

- Low DA, Parikh PJ, Lu W, et al. Novel breathing motion model for radiotherapy. Int J Radiat Oncol Biol Phys 2005;63:921-929 (original 5D model; cited in Thomas 2014).
- Low DA, White BM, Lee PP, Thomas DH, Gaudio S, Jani SS, Wu X, Lamb JM. A novel CT acquisition and analysis technique for breathing motion modeling. Phys Med Biol 2013;58:L31 (cited; fast-helical free-breathing acquisition).
- Thomas D, Lamb J, White B, et al. A novel fast helical 4D-CT acquisition technique to generate low-noise sorting artifact-free images at user-selected breathing phases. Int J Radiat Oncol Biol Phys 2014;89:191-198, doi 10.1016/j.ijrobp.2014.01.016 (PMID 24613815, PMC4097042). Ten patients, 25 fast-helical free-breathing CTs, abdominal bellows, B-spline registration checked on DIR-Lab landmarks (under 1 voxel, 1500 landmarks, 5 data sets). Model: tissue position is linear in tidal volume v and airflow f with voxel-specific vector coefficients, "accounting for motion hysteresis"; coefficients by least squares per voxel. Mean model error 1.19 +/- 0.37 mm (abstract; 1.21 +/- 0.35 mm in the results text), 95th percentile 2.7 +/- 0.76 mm; leave-one-out 0.70 and 0.82 mm at two example voxels. More hysteresis in the upper lung than the lower (their Figure 2). HU correction: HU converted to relative air content between tracheal air and liver, fitted linearly against the bellows signal per voxel. Limitation stated: motion assumed linear in volume and flow; a nonlinear airflow term might help in one patient with a missing rib.
- Lauria M, Kim M, O'Connell D, et al. A Retrospective Analysis of the First Clinical 5DCT Workflow. Cancers 2025;17:531, doi 10.3390/cancers17030531. 169 datasets from 156 patients; model X = X0 + alpha A + beta dA/dt per voxel; used for planning in 82% of cases; clinical since March 2019. Equation has no separate hysteresis term; the rate term carries it.
- Cited, not read: Zhao T, Lu W, Yang D, et al. Characterization of free breathing patterns with 5D lung motion model. Med Phys 2009;36:5183; White B, Zhao T, Lamb J, et al. Distribution of lung tissue hysteresis during free breathing. Med Phys 2013;40:043501.
