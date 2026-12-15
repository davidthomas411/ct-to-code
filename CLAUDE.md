# Notes for Claude Code

Read `README.md` first, then `notes/literature.md`.

## What the project is

CT-to-code: represent a patient's CT as a short parametric program (an "SVG for anatomy") that a physics model can run, instead of voxels with segmentations. First target: the lung vessel tree, written as tubes, then matched between the expiration and inspiration scans of the same patient. Aim: an AAPM annual-meeting abstract (deadline January 26, 2027).

## Direction set by the author (December 15, 2026)

- Start simple.
- Physics-based, skeleton-constrained twin ("a medical SMPL"), not a trained U-Net.
- Lung first: vessels are easy to segment and inhale/exhale matching is the next step. Bowel is a later target.
- Work in code.

## Rules from the author

- US spelling. Plain statements of fact; no clever phrases. Documents read standalone.
- Figures: real data only. No generated or stylized imagery.
- Do not redistribute DIR-Lab images, landmark files, or anything that shows DIR-Lab CT. `results/` is in `.gitignore` for that reason.
- Report only numbers a run printed. State what was not checked.

## Data

This project reads the data of the `dibh-itv` project and does not copy it. Read that project's `README.md` and `CLAUDE.md` for conventions (arrays are (z, y, x); working grid 1.5 x 1.5 x 2 mm; slice 0 inferior; landmark conversion in `surface-internal-motion/scripts/copd_tre.py`).

A copy with data, segmentations and fields is at `C:\Users\david\Documents\Thomas-lab\dibh-itv` (WSL: `/mnt/c/Users/david/Documents/Thomas-lab/dibh-itv`). `D:\Thomas-lab\dibh-itv` also exists; its content was not checked. Confirm which one is current before running.

Per case `copd_NN` (01 to 10) and phase (`exp`, `insp`):

| Item | Path in dibh-itv |
|---|---|
| CT, working grid, HU | `data/copd_ds/copd_NN_<phase>.nii.gz` |
| Lung mask | `data/copd_lm/copd_NN_<phase>.nii.gz` |
| TotalSegmentator masks (lobes, ribs, vertebrae, sternum, organs) | `seg_copd/copd_NN_<phase>/` |
| Original CT, 512 x 512, 0.59 to 0.74 mm in plane, 2.5 mm slices, int16, HU = value - 1000 | `data/dirlab_copd/copdN/copdN/copdN_<e|i>BHCT.img` |
| 300 landmarks, 1-based voxel indices of the original CT | `data/dirlab_copd/copdN/copdN/copdN_300_<e|i>BH_xyz_r1.txt` |
| GPU registration field, exp to insp, mm | `surface-internal-motion/results/dirlab_copd/points/copd_NN_dvf_ca3.npy` |

These chest scans contain no bowel.

## Next steps, in order

1. Look at the vessel mask of case 1 on the CT. It is a threshold against the local lung background and was not checked by eye. Arteries, veins and airway walls are not separated.
2. Rebuild the tree from the original 0.6 mm in-plane CT so radii are real. On the working grid most radii equal one voxel (1.5 mm).
3. Output one connected tree per lung, rooted at the hilum, with parent-child links. The current program is 4,548 unlinked segments, many of them 2 to 3 mm pieces at junctions.
4. Build the same program for the inspiration scan of case 1.
5. Match the two trees branch by branch. Score the motion this gives on the 300 landmarks against no registration and against the GPU registration (median 1.5 mm over the 10 cases, from the dibh-itv README).
6. Run all 10 cases.
7. Then add the physics: rigid spine, ribs with a hinge angle each, a diaphragm displacement per side, lung as an elastic body that slides at the pleura. Fit those few parameters so the exhale program reproduces the inhale tree.

## Not done

- No inhale/exhale matching has been run. No landmark score exists yet.
- A fit of ribs, vertebrae and organs as tubes and spherical-harmonic blobs was written and stopped before it finished. It has no results and is not in this folder.
- The literature review is notes only (`notes/literature.md`); several papers are marked as not read in full and three DOIs are not checked.
- The NLST pilot and the DIR-Lab 4DCT tests proposed earlier were not run. The DIR-Lab 4DCT cases are not on this computer as far as was seen.
