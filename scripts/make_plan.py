"""One-page plan toward the AAPM abstract (letter landscape, printable): what exists with real figures, the numbers, what is next on a six-week timeline.
Usage: python scripts/make_plan.py     writes results/aapm_plan.html (contains DIR-Lab images: keep local). Numbers are read from run outputs in results/."""
import json, io, base64
from PIL import Image
R = "results"; J = lambda f: json.load(open(f"{R}/{f}"))


def crop(f, box=None, w=560, frame=None):
    if f.endswith(".gif"):
        im = Image.open(f"{R}/{f}"); im.seek(frame or 0); im = im.convert("RGB")
    else: im = Image.open(f"{R}/{f}").convert("RGB")
    if box: im = im.crop(box)
    im = im.resize((w, int(im.height * w / im.width))); b = io.BytesIO(); im.save(b, "JPEG", quality=82); return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


rc, rcs = J("copd_01_exp_full_recon_lungsh_k10.json"), J("copd_01_exp_full_recon_lungsh_truebody.json"); sk = J("copd_01_skeleton_exp.json"); hg = J("copd_01_skeleton_hinge.json"); tr = J("copd_01_exp_tree.json")
ph = J("radius_phantom.json"); dm = J("density_vs_J.json"); pj = J("copd_01_pleura.json"); import numpy as _np
m1 = J("copd_01_motion_tre.json"); m2 = J("copd_01_motion2.json"); ls = J("copd_01_lungsurface.json")
lm_none = round(float(_np.median([J(f'copd_{c:02d}_vessel_match.json')['no_registration']['median'] for c in range(1, 11)])), 1); lm_fem = round(float(_np.median([J(f'fem_copd_{c:02d}.json')['per_lobe_fem_sliding']['median'] for c in range(1, 11)])), 1); lm_vm = round(float(_np.median([J(f'copd_{c:02d}_vessel_match.json')['vessel_per_lobe_em_fem']['median'] for c in range(1, 11)])), 1); lm_reg = round(float(_np.median([J(f'copd_{c:02d}_vessel_match.json')['gpu_registration']['median'] for c in range(1, 11)])), 1)
d4_none = round(float(_np.median([J(f'fem_d4_case{c:02d}.json')['no_registration']['median'] for c in range(1, 11)])), 1); d4_fem = round(float(_np.median([J(f'fem_d4_case{c:02d}.json')['per_lobe_fem_sliding']['median'] for c in range(1, 11)])), 1)
v = lambda d: [x for x in d["variants"] if x["name"].startswith("+ heart")][0]; nums = rc["numbers"]; total = sum(nums.values()) + 2 * 172
errs = [abs(s["boundary_error_mm"]) for s in ph["single"] if "boundary_error_mm" in s]; errs_old = [s["scale_error_mm"] for s in ph["single"] if "scale_error_mm" in s]
figs = [
    (crop("terms_recon.png", (0, 0, 1120, 380), 640), "Whole body drawn back from the program", f"R2 {v(rc)['R2']}, RMSE {v(rc)['RMSE_HU']} HU over {rc['body_voxels']:,} body voxels; {total:,} numbers"),
    (crop("terms_fault.png", (0, 350, 1400, 700), 640), "Vessel radius fault fixed", f"old 11.3 mm spheres (red) are separate vessels (green); phantom error at most {max(errs):.2f} mm"),
    (crop("terms_hinge.png", (0, 0, 840, 560), 640), "Rib hinge: one angle per rib", f"median rib distance to inhale {hg['median_mm']['none']} mm, {hg['median_mm']['hinge_1dof']} mm after the hinge"),
    (crop("copd_01_lungsurface.png", None, 640), "Lung surface programs, exhale and inhale", f"median Dice {ls['median_dice_by_degree_exp']['12']} (exhale), {ls['median_dice_L12_insp']} (inhale), 172 numbers each"),
    (crop("copd_01_ventilation.png", (0, 0, 1200, 400), 640), "Local expansion J, two ways", f"field and CT density; volume ratio 1.25 to 2.06 over 10 cases"),
    (crop("copd_01_motion.gif", (0, 40, 800, 400), 640, frame=7), "Model animation, exhale to inhale", f"parameter model landmark error {m2['F_kinematic_boundary_sliding']['tre']['median']} mm (none {m1['no_registration']['median']}, registration {m1['gpu_registration']['median']})")]
cards = "".join(f'<figure><img src="{u}"><figcaption><b>{t}</b><br>{c}</figcaption></figure>' for u, t, c in figs)
weeks = ["Dec 16", "Dec 23", "Dec 30", "Jan 6", "Jan 13", "Jan 20"]
tasks = [("Programs, 10 cases, both phases", 0, 1), ("Body model: own contour (SMPL-X dropped)", 0, 0), ("Vessel trees matched, all 10 cases (done)", 1, 1), ("Motion: prediction version, 4DCT phases", 1, 3),
         ("DIR-Lab 4DCT: segmented, run (done); phases", 0, 2), ("Figures, abstract text, co-author review", 3, 4), ("Submit (one week buffer)", 4, 4)]
gantt = "".join(f'<div class="t">{n}</div>' + "".join(f'<div class="c{" on" if a <= i <= b else ""}"></div>' for i in range(6)) for n, a, b in tasks)
html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Plan toward the AAPM abstract</title><style>
@page{{size:letter landscape;margin:.3in}}*{{box-sizing:border-box}}body{{margin:0;font:10px/1.3 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;color:#1f1f1f;background:#fff}}
.page{{width:10.4in;height:7.9in;margin:0 auto;padding:.05in;overflow:hidden}}
header{{display:flex;justify-content:space-between;align-items:baseline;border-bottom:1px solid #111;padding-bottom:3px;margin-bottom:4px}}h1{{font-size:17px;margin:0;color:#111}}header span{{color:#5c5c5c;font-size:9px}}
.top{{display:grid;grid-template-columns:repeat(3,1fr);gap:5px;margin-bottom:5px}}.grid{{display:grid;grid-template-columns:2.7fr 2.4fr 3.3fr;gap:10px}}h2{{font-size:11px;margin:0 0 3px;color:#111;border-bottom:1px solid #e3e3e3;padding-bottom:1px}}
figure{{margin:0;border:1px solid #e3e3e3;border-radius:3px;padding:3px}}figure img{{width:100%;height:1.5in;object-fit:contain;display:block}}figcaption{{font-size:8.3px;line-height:1.25;color:#5c5c5c;margin-top:2px}}figcaption b{{color:#111}}
table{{border-collapse:collapse;width:100%;font-size:9px}}td{{padding:1.5px 4px 1.5px 0;border-bottom:1px solid #e3e3e3;vertical-align:top}}td:last-child{{text-align:right}}
ul{{margin:1px 0 4px 13px;padding:0;font-size:9px}}li{{margin:1px 0}}.k{{font-weight:700;color:#111;margin-top:4px;font-size:9.5px}}
.g{{display:grid;grid-template-columns:3.4fr repeat(6,1fr);gap:2px;align-items:center;font-size:8.3px;line-height:1.15}}.g .h{{color:#5c5c5c;text-align:center;font-size:7.5px}}.t{{padding-right:3px}}.c{{height:8px;background:#f6f6f6}}.c.on{{background:#111}}
.box{{border:1px solid #111;border-radius:3px;padding:3px 5px;margin-top:4px;font-size:8.6px}}
</style></head><body><div class="page"><header><h1>CT-to-code: plan to the AAPM abstract</h1><span>Deadline January 26, 2027. Status December 15, 2026. Results are DIR-Lab COPDgene case 1 unless stated.</span></header>
<h2>What exists (real data)</h2><div class="top">{cards}</div>
<div class="grid"><div><h2>Numbers printed by the runs</h2><table>
<tr><td>Program size, case 1 exhale</td><td>{total:,} numbers for {rc['body_voxels']:,} body voxels</td></tr>
<tr><td>Dice: skin contour, lungs, ribs, vertebrae</td><td>0.987, {ls['median_dice_by_degree_exp']['12']}, {sk['total']['rib_dice_median']}, {sk['total']['vertebra_dice_median']}</td></tr>
<tr><td>Vessel tree</td><td>{tr['left']['branches'] + tr['right']['branches']:,} branches, {tr['left']['total_length_m'] + tr['right']['total_length_m']:.1f} m</td></tr>
<tr><td>Vessel radius error on a phantom</td><td>at most {max(errs):.2f} mm (old {min(errs_old):+.2f} to {max(errs_old):+.2f})</td></tr>
<tr><td>Whole-body HU R2 drawn back</td><td>{v(rc)['R2']} ({v(rcs)['R2']} with the CT body mask)</td></tr>
<tr><td>Rib distance to inhale: none / hinge</td><td>{hg['median_mm']['none']} / {hg['median_mm']['hinge_1dof']} mm</td></tr>
<tr><td>Inhale density error, 10 cases: none / mass conservation / fit on others</td><td>{dm['median_rmse_HU']['M0']} / {dm['median_rmse_HU']['M1']} / {dm['median_rmse_HU']['M3']} HU</td></tr>
<tr><td>Lung slip against ribs, median</td><td>{pj['slip']['tangential_slip_vs_rib_mm']['median']} mm</td></tr>
<tr><td>Landmark error, 10 COPDgene cases: none / elastic per lobe / vessel matching / registration</td><td>{lm_none} / {lm_fem} / {lm_vm} / {lm_reg} mm</td></tr><tr><td>Landmark error, 10 4DCT cases: none / elastic per lobe</td><td>{d4_none} / {d4_fem} mm</td></tr></table>
<div class="k">Claim today</div><ul><li>A thoracic CT written as about 10<sup>5</sup> numbers (primitives, materials, joints) that draws back to the scan.</li><li>Rib motion as one angle per rib; density change consistent with mass conservation; measured slip at the pleura.</li></ul>
<div class="k">Not yet</div><ul><li>Prediction accurate enough (one number gives 13.4 and 3.2 mm), programs beyond case 1, hysteresis, a viscous coefficient.</li></ul></div>
<div><h2>Next six weeks (weeks beginning)</h2><div class="g"><div class="h"></div>{"".join(f'<div class="h">{w}</div>' for w in weeks)}{gantt}</div>
<div class="k">Decision gates</div><ul><li><b>Dec 23:</b> 4DCT data in hand, or dropped from the abstract.</li><li><b>Jan 5:</b> motion is now 3.7 mm (COPDgene, vessel matching) and 2.3 mm (4DCT) with observed inhale surfaces. The prediction version (exhale plus the volume change) gives 13.4 mm (COPDgene) and 3.2 mm (4DCT); report both, labeled.</li><li><b>Jan 12:</b> numbers frozen.</li></ul>
<div class="box"><b>Draft headline:</b> a patient-specific anatomy program with materials and a kinematic tree reproduces a thoracic CT and explains breath-hold motion with interpretable parameters. Full text: notes/aapm_abstract_draft.md</div></div>
<div><h2>Must have, and risks</h2><div class="k">Must have</div><ul><li>Programs and Dice for all 10 cases, not one.</li><li>Landmark error over 10 cases: parameter model, null model, registration.</li><li>Validation across motion amplitudes: DIR-Lab 4DCT (tidal) next to COPDgene (deep breath).</li><li>Figures from real data; every number from a run.</li></ul>
<div class="k">Risks</div><ul><li>The motion results register two scans through lobe surfaces and vessel trees (observed inhale surfaces); reviewers may call it registration, not a motion model.</li><li>Prior work narrows novelty: vessel-tree matching, SMPL-family fits to CT (BOSS; a 2026 digital twin), 5DCT. The tissue layer on a kinematic tree is the differentiator.</li><li>DIR-Lab images cannot be redistributed: abstract figures need permission or other data.</li><li>Not checked: AAPM length limit and figure rules, co-author availability, whether a second dataset is needed.</li></ul></div></div></div></body></html>"""
open(f"{R}/aapm_plan.html", "w", encoding="utf-8").write(html); print("wrote", f"{R}/aapm_plan.html", len(html) // 1024, "kB")
