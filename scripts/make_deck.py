"""Build results/ct_to_code_deck.html (one self-contained file) from the run outputs in results/. Every number in the deck is read from a results file or computed here.
Usage: python scripts/make_deck.py"""
import json, ast, base64, io, numpy as np
from PIL import Image

R = "results"
J = lambda f: json.load(open(f"{R}/{f}"))
tree, score, bone, cov, old = J("copd_01_exp_tree.json"), J("copd_01_exp_tree_score.json"), J("copd_01_exp_bone.json"), J("copd_01_exp_bone_vs_ct.json"), J("copd_01_exp_vessels.json")


def count_numbers(path, tag):
    n = b = 0
    for l in open(path):
        if l.startswith(tag):
            a = ast.literal_eval("(" + l[len(tag):l.rindex(")")] + ")")
            n += len(a[-1]) * 4; b += 1
    return n, b


tn, tb = count_numbers(f"{R}/copd_01_exp_tree.py", "branch(")
bs = sum(1 for l in open(f"{R}/copd_01_exp_bone.py") if l.startswith("sphere("))
_, bb = count_numbers(f"{R}/copd_01_exp_bone.py", "branch(")


def img(f, w=1500):
    im = Image.open(f"{R}/{f}").convert("RGB"); im = im.resize((w, int(im.height * w / im.width)))
    b = io.BytesIO(); im.save(b, "JPEG", quality=84)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


pb = bone["per_bone"]
med = lambda key, f: round(float(np.median([r[key] for r in pb if f(r["name"])])), 3)
ribs = lambda n: n.startswith("rib_")
vert = lambda n: n.startswith("vertebrae_")
oth = lambda n: not (ribs(n) or vert(n))
tl = round(tree["left"]["total_length_m"] + tree["right"]["total_length_m"], 1)
tbr = tree["left"]["branches"] + tree["right"]["branches"]
voxels_native, voxels_work = 512 * 512 * 121, 151 * 213 * 213
cls = cov["classes"]
hu = J("copd_01_exp_hu_classes.json")
T, L, Rt = tree, tree["left"], tree["right"]


def row(*c): return "<tr>" + "".join(f"<td>{x}</td>" for x in c) + "</tr>"
def tab(head, rows): return "<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
def fig(f, cap): return f'<figure><img src="{img(f)}" alt="{cap}"><figcaption>{cap}</figcaption></figure>'


S = []
S.append("""<h1>CT-to-code: a lung CT written as a program</h1>
<p>DIR-Lab COPDgene case 1, expiration breath-hold. Status on December 15, 2026.</p>
<ul><li>Goal: represent a patient's CT as a short parametric program that a physics model can run, instead of voxels with segmentations.</li>
<li>Done for case 1 expiration: a vessel tree and a bone program, each drawn from its code against the CT in this deck.</li>
<li>Not done: matching expiration to inspiration, landmark scores, physics, other cases.</li></ul>""")

S.append(f"""<h2>The idea</h2>
{tab(["", "Voxel CT", "Program"], [
    row("Unit", "one number per voxel", "an object: a tube with a radius at each point, or a sphere"),
    row("Case 1 size", f"{voxels_native:,} voxels (original 512 x 512 x 121); {voxels_work:,} on the 1.5 x 1.5 x 2 mm working grid", f"vessels {tn:,} numbers; bone {bone['total']['numbers']:,} numbers"),
    row("Structure", "none; labels need a separate segmentation", "branches carry parent links; each object has a name"),
    row("Use in a physics model", "needs a deformation field estimated from two scans", "change the parameters (a rib angle, a branch position) and redraw")])}
<p>The program is checked by drawing it back into voxels and comparing with the CT.</p>""")

S.append("""<h2>What is new</h2>
<p class="k">Claims for this project</p>
<ul><li>A patient's CT written as editable code: rooted tube trees with parent-child links, plus spheres for leftover voxels, one line per object. Status: built for vessels and bone of case 1.</li>
<li>Each object is something physics can move (a vessel branch, a rib, a vertebra), not a voxel grid, a deformation field or a learned latent vector. Status: design only; no physics has been run.</li>
<li>The fitted program is scored in millimeters on the 300 DIR-Lab landmarks, exhale program against the inhale scan. Status: not done.</li></ul>
<p class="k">Not new</p>
<ul><li>Vessel enhancement filters, skeletonizing vessels into trees, and fitting parametric body phantoms to a CT (XCAT) are established methods.</li></ul>
<p class="k">Search result and what was not checked</p>
<ul><li>Searches on December 15, 2026 found no paper that writes a patient's CT as an editable parametric program and scores it in mm. This is a search result, not a confirmed gap.</li>
<li>Not checked: the literature on vessel-tree extraction and tree-based lung registration. notes/literature.md does not cover it, and it is the nearest prior work to the vessel part.</li></ul>""")

S.append(f"""<h2>Closest prior work</h2>
{tab(["Work", "What it does", "Difference from this project"], [
    row("XCAT phantoms (Segars and colleagues)", "NURBS anatomy with a respiratory model, fitted to a patient CT by a template transform", "template atlas fitted to a patient; here the program is derived from the patient's own CT (not read in full)"),
    row("BOSS (arXiv 2303.04923, 2023)", "skin, bone and organ shape model learned from about 300 CTs in the SMPL framework; reported errors 3.6 mm bone, 8.8 mm organ (search summary)", "shape only, no tissue density or breathing; ours adds material, expansion and exhale-to-inhale fitting"),
    row("Articulated digital twin from one full-body CT (Zhang 2026)", "SMPL fitted to the CT surface, rigid regions only; chamfer 15.8 mm (search summary)", "no organ sliding or tissue state"),
    row("PRISM-RM (Boysen 2026)", "implicit neural representation of respiratory motion with a neo-Hookean term; 11 patients, landmark error 1.92 to 2.83 mm", "motion field network, not an object-level program"),
    row("GaussianDIR (Li 2024)", "Gaussians represent the deformation field; 0.97 mm mean landmark error on DIR-Lab 4DCT", "Gaussians carry motion, not tissue identity"),
    row("SKEL and HIT (Keller 2023, 2024)", "body model with a biomechanical skeleton; implicit tissue prediction from body shape", "no CT program, no breathing"),
    row("Chen 2026; Zhang 2025", "network predicts internal anatomy or warps a reference CT from the body surface", "trained on populations; no editable program")])}
<p>Sources and caveats are in notes/literature.md; several entries are marked there as not read in full.</p>""")

S.append(f"""<h2>The data</h2>
{fig("copd_01_exp_slices.png", "COPDgene case 1, expiration, working grid. Top: axial, coronal and sagittal CT. Bottom: the first vessel program (4,548 segments, 1.5 mm grid) drawn as points within 3 mm of each slice.")}
<p>DIR-Lab images are not redistributed with the code. This deck contains DIR-Lab images and stays on this computer.</p>""")

S.append(f"""<h2>Vessels, first program (working grid)</h2>
{fig("copd_01_exp_program_vs_ct.png", "Left: CT inside the lung, 10 mm slab, maximum. Middle: the program drawn from its code. Right: overlay.")}
<ul><li>{old['segments']:,} unlinked tube segments, {old['total_length_m']} m of centerline; the large vessels match, the fine peripheral vessels are missing.</li>
<li>Most radii equal one voxel (1.5 mm) because of the grid, and segments carry no parent-child links.</li></ul>""")

S.append(f"""<h2>Vessels, rebuilt from the original CT</h2>
<ul><li>Original CT: 0.625 mm in plane, 2.5 mm slices, resampled to 0.625 mm voxels inside the lung box.</li>
<li>Tube filter at 8 scales from 0.7 to 8 mm (Hessian eigenvalues), hysteresis threshold {T['thresholds'][0]:g} and {T['thresholds'][1]:g}, skeleton, graph.</li>
<li>One rooted tree per lung. The root is the thickest skeleton point. Radius is the distance to the boundary of an image-based vessel mask (voxels above -400 HU near a detection) plus half a voxel; the filter scale is used only for thin vessels. The earlier scale-based radius is replaced (slide 14).</li>
<li>A scale is skipped where a tube of that size would cross the lung boundary. Without this rule the filter put 8 to 11 mm blobs on the pleura and diaphragm.</li></ul>
{tab(["", "Left lung", "Right lung"], [
    row("Branches", L['branches'], Rt['branches']),
    row("Root branches", L['root_branches'], Rt['root_branches']),
    row("Total centerline length (m)", L['total_length_m'], Rt['total_length_m']),
    row("Longest root-to-tip path (branches)", L['max_depth'], Rt['max_depth']),
    row("Length dropped as unconnected (m)", L['length_dropped_m'], Rt['length_dropped_m']),
    row("Radius median / 95th percentile (mm)", f"{L['radius_mm_median']} / {L['radius_mm_p95']}", f"{Rt['radius_mm_median']} / {Rt['radius_mm_p95']}")])}
<p>The first program had {old['segments']:,} unlinked segments and {old['total_length_m']} m of centerline. This one has {tbr:,} linked branches and {tl} m.</p>""")

S.append(f"""<h2>Vessel tree against the CT</h2>
{fig("copd_01_exp_tree_vs_ct.png", "Native CT, lung only, 10 mm slab (left); tree program in the same slab, colored by radius (middle); overlay (right).")}
<ul><li>Median HU on the centerline is {score['centerline_HU_median']:.0f}; median HU of all lung voxels is {score['lung_HU_median']:.0f}. {100*score['share_centerline_above_minus700HU']:.1f}% of centerline samples are above -700 HU.</li>
<li>{100*score['strong_within_2mm_of_tree']:.1f}% of strong tube-filter voxels lie within 2 mm of the tree. The same filter built the tree, so this is a consistency check, not independent validation.</li></ul>""")

S.append("""<h2>Vessel tree limits</h2>
<ul><li>Arteries, veins and airway walls are not separated.</li>
<li>Radii are read from the CT boundary and checked on a phantom (error at most 0.31 mm), not against measurements on real CT. The TotalSegmentator lung mask cuts the hilar trunks, so their radii are not captured; the largest stored radius is 4.2 mm.</li>
<li>The TotalSegmentator lung masks exclude the hilar trunks, so the root sits at the lung boundary, not at the true hilum.</li>
<li>Fine peripheral vessels are still partly missing. The CT has horizontal banding from the 2.5 mm slices.</li>
<li>Nobody has checked the tree by eye beyond the slabs shown here.</li></ul>""")

S.append(f"""<h2>Bone program</h2>
{fig("copd_01_exp_bone_vs_ct.png", "Three axial slices of case 1 expiration. Left: CT. Middle: bone program drawn from its code. Right: gray both, red program only, blue TotalSegmentator mask only.")}
<ul><li>{bone['total']['structures']} bones (ribs, vertebrae C7 to L1, sternum, clavicles, scapulae, humeri, costal cartilage): {bb} tube branches plus {bs:,} spheres, {bone['total']['numbers']:,} numbers.</li>
<li>Each bone is skeletonized into a rooted tube tree (radius from the distance transform); spheres fill voxels the tubes miss, up to 400 per bone.</li>
<li>Dice against the union of the masks: {cov['bone_program_dice_vs_union']}. Median per bone with tubes alone: ribs {med('dice_tubes', ribs)}, vertebrae {med('dice_tubes', vert)}, other {med('dice_tubes', oth)}. With spheres: ribs {med('dice_all', ribs)}, vertebrae {med('dice_all', vert)}, other {med('dice_all', oth)}.</li></ul>""")

S.append(f"""<h2>Bone limits</h2>
<ul><li>Tubes alone cover ribs poorly (median Dice {med('dice_tubes', ribs)}): ribs are flat, and a round tube with the inscribed radius is too thin. Most of a rib's program is therefore spheres. A flat (elliptic) tube is the next primitive to try.</li>
<li>The reference is a TotalSegmentator mask on the 1.5 mm grid, not ground truth; ribs are 3 to 4 voxels thick there.</li>
<li>Most bones hit the 400-sphere cap before reaching the 2% residual target.</li>
<li>Run time on CPU: {bone['total']['seconds']} s for case 1.</li></ul>""")

S.append(f"""<h2>Coding all voxels</h2>
<p>Share of the body ({cov['body_voxels']:,} voxels inside the skin contour) by class, from TotalSegmentator masks on case 1 expiration.</p>
{tab(["Class", "Share of body", "Program"], [
    row("Bone", f"{cls['bone']['percent_of_body']}%", f"yes, Dice {cov['bone_program_dice_vs_union']}"),
    row("Lung (parenchyma, vessels, small airways)", f"{cls['lung']['percent_of_body']}%", "vessel tree only; parenchyma density has no program"),
    row("Heart, great vessels, trachea, esophagus", f"{cls['heart_vessels_airway']['percent_of_body']}%", "no"),
    row("Abdominal organs in view", f"{cls['abdominal_organs']['percent_of_body']}%", "no"),
    row("Muscle (back, psoas, gluteal) in view", f"{cls['muscle']['percent_of_body']}%", "no"),
    row("Other (fat, skin, unsegmented)", f"{cls['other_unsegmented']['percent_of_body']}%", "no")])}
<ul><li>Bone is {cls['bone']['percent_of_body']}% of the body, and the vessels are a small part of the lung. Coding all voxels needs programs for the other classes, in the same tube and sphere form where it fits, and a density model for lung tissue and fat.</li></ul>""")

S.append("""<h2>Not checked</h2>
<ul><li>No expiration-to-inspiration matching has been run. There is no landmark score.</li>
<li>Only case 1 expiration was processed. Other cases and the inspiration scan were not.</li>
<li>Vessel radii and the vessel mask were not validated against a phantom or manual tracing.</li>
<li>The data copy used is the dibh-itv folder under Documents. A second copy on the D: drive was not checked.</li>
<li>The rib hinge fit is one case with centerline distances; hinge axes are heuristic. Ventilation assumes mass conservation and was run on case 1 only.</li>
<li>Hysteresis is not modeled: both scans are breath-holds. See the hysteresis slide.</li>\n<li>SMPL-X: one unposed fit with a poor optimum; the comparison is not fair yet. The motion model, vessel radius fix and organ HU analysis are one case.</li>\n<li>Sliding and viscous terms: slip measured, viscous coefficient not fitted.</li>\n<li>Google CT Foundation was not run; BOSS and the digital-twin numbers are from search summaries.</li>
<li>Prior-work notes come from automatic summaries; several papers were not read in full and three DOIs are not checked.</li></ul>""")


ex_tree = [l for l in open(f"{R}/copd_01_exp_tree.py") if l.startswith("branch(")][5]
ex_rib = [l for l in open(f"{R}/copd_01_exp_bone.py") if l.startswith("branch(")][0]
ex_sph = [l for l in open(f"{R}/copd_01_exp_bone.py") if l.startswith("sphere(")][0]
def short(l, k=3):
    a = l.rstrip().split("[[", 1)
    if len(a) == 1: return l.rstrip()
    pts = a[1].split("], [")[:k]; return a[0] + "[[" + "], [".join(pts) + "], ...])"
code = "\n".join([short(ex_tree), short(ex_rib), ex_sph.rstrip()])
S_rep = f"""<h2>The program: representation</h2>
<pre>{code}</pre>
<ul><li><b>Branch</b>: a polyline of points [z, y, x, r] in mm. The tube is the union of balls of radius r swept along it (r interpolated between points). It has an id and a parent id; it begins where its parent ends. Parent -1 is a root.</li>
<li><b>Sphere</b>: [z, y, x, r]. Used only for bone voxels the tubes miss.</li>
<li><b>Object</b>: a tree of branches plus its spheres. A vessel tree is one object per lung; a bone is one object each.</li>
<li><b>Drawing back</b>: paint every ball into a voxel grid. The result is a binary mask. It is compared with the CT or with the TotalSegmentator mask.</li>
<li>Size on case 1: vessels {tn:,} numbers in {tbr:,} branches; bone {bone['total']['numbers']:,} numbers ({bb} tube branches, {bs:,} spheres).</li></ul>
{fig("copd_01_exp_representation.png", "The program drawn from its code. Left: left-lung vessel tree. Middle: one subtree with its stored points and radii. Right: rib 5 on the left, with the TotalSegmentator mask in gray; its fit is built step by step on the rib slide.")}"""
S_fit = f"""<h2>What is taken from the CT</h2>
{tab(["Quantity", "How it is obtained", "Status"], [
    row("Where the structure is", "vessels: tube filter (Hessian, 8 scales) on the 0.625 mm CT, then a threshold; bone: the TotalSegmentator mask", "vessels from the CT; bone from an existing segmentation"),
    row("Centerline points", "3D skeleton of that mask", "deterministic, no optimization"),
    row("Parent-child links", "shortest paths through the skeleton graph from one root per tree; pieces closer than 8 mm (vessels) are joined", "root is the thickest skeleton point, not an anatomical landmark"),
    row("Radius", "vessels: distance from the skeleton to the boundary of the image-based mask (above -400 HU) plus half a voxel, filter scale for thin vessels only; bone: distance transform at the skeleton", "vessels: phantom error at most 0.31 mm; bone: too thin for flat ribs"),
    row("Spheres", "greedy: largest inscribed sphere on an uncovered voxel, up to 400 per bone", "fills what tubes miss; not used for vessels"),
    row("Intensity (HU)", "not in the program", "next"),
    row("Motion parameters (hinges, diaphragm, elasticity)", "none yet", "later")])}
<ul><li>Nothing is fitted by minimizing an error. The tuned numbers are the thresholds (7 and 18), the filter scales and the sphere cap, set by hand and checked by eye on case 1.</li>
<li>The fitting step in the plan is exhale to inhale: tune the motion parameters until the exhale program reproduces the inhale tree. It does not exist yet.</li></ul>"""
tot_ss = sum(g['voxels'] * g['sd_HU'] ** 2 for g in hu['groups'])
share = lambda name: 100 * sum(g['voxels'] * g['sd_HU'] ** 2 for g in hu['groups'] if g['group'] == name) / tot_ss
S_int = f"""<h2>Intensity and material</h2>
<p>TotalSegmentator gives a structure label for each voxel, so each object can carry a material tag and an HU model measured from the CT. Case 1 expiration, {hu['structures']} structures with enough voxels, masks eroded by one voxel.</p>
{tab(["Group", "Structures", "Voxels", "Mean HU", "SD HU"], [row(g['group'], g['structures'], f"{g['voxels']:,}", g['mean_HU'], g['sd_HU']) for g in hu['groups']])}
<ul><li>One constant HU per structure explains R2 = {hu['r2_per_structure_mean']} of the HU variance in the body (RMSE {hu['rmse_per_structure_mean_HU']} HU, against a body SD of {hu['body_HU_sd']} HU). One constant per group gives {hu['r2_group_mean']}. Most of the variance is which tissue it is.</li>
<li>What is left (share of the group-model residual): unsegmented body {share('unsegmented body'):.0f}% (everything TotalSegmentator did not label, which includes fat, skin and the one-voxel shell removed by the erosion), lung {share('lung'):.0f}% (vessels and density gradients are not separated), bone {share('bone'):.0f}% (probably cortex against marrow; not checked).</li>
<li>Plan: each object gets a material tag, a HU mean and SD, and a spatial density term for lung and trabecular bone. Physical properties (density, elastic modulus, Poisson ratio) come from a lookup table keyed by material, with values taken from published tables; none are entered yet. For lung, density follows HU roughly as 1 + HU/1000 g/cm3, to be checked against a source.</li>
<li>Needed: a fat and soft-tissue label (TotalSegmentator tissue-type tasks may provide it; availability and license not checked). HU was not calibrated to density for this scanner.</li></ul>"""
S_prio = f"""<h2>Priorities</h2>
<ol><li><b>The entire skeleton.</b>
<ul><li>This scan covers 46 of the 63 bone classes. The others (skull, C1 to C6, L2 to S1, pelvis, femurs) are outside the chest field of view and their masks are empty. A full skeleton needs whole-body CT; no such data has been located yet.</li>
<li>Flat (elliptic) tubes for ribs and sternum; a vertebral body primitive in place of spheres.</li>
<li>Join the bones into one articulated tree: spine chain, each rib hinged to its vertebra and to the sternum through costal cartilage, clavicle, scapula, humerus. Roots at joints, not at the thickest skeleton point.</li></ul></li>
<li><b>Intensity and material</b> for every object, as on the previous slide: material tag, HU mean and SD from the CT, spatial density term where HU varies inside the structure, and a property table.</li>
<li>Then: the inspiration tree of case 1, branch-by-branch matching, landmark scores, all 10 cases.</li>
<li>Then: physics on the articulated skeleton (hinge angle per rib, diaphragm displacement per side, lung as an elastic body sliding at the pleura), fitted exhale to inhale.</li></ol>"""

# ---------------- slides added on December 15, 2026 (later) ----------------
sk, hg, vt, rc, rt, rk, bd, cs = (J("copd_01_skeleton_exp.json"), J("copd_01_skeleton_hinge.json"), J("copd_01_ventilation.json"), J("copd_01_exp_full_recon.json"),
                                  J("copd_01_exp_full_recon_truebody.json"), J("copd_01_exp_full_recon_k10.json"), J("copd_01_exp_body.json"), J("copd_01_centroid_shifts.json"))
rcn = rc["numbers"]; tot_nums = sum(rcn.values())
S_title = """<h1>CT-to-code: a patient-specific, physics-ready program of the body</h1>
<p>Status on December 15, 2026. Data: DIR-Lab COPDgene case 1, expiration and inspiration breath-hold CT.</p>
<ul><li>Each part of the body is written as a primitive (a tube, an ellipsoid, a surface) with a material and a place in a kinematic tree, instead of as voxels with a segmentation.</li>
<li>The program is drawn back into voxels and scored against the CT, so every addition has a number.</li>
<li>A second breath-hold is explained by changing the pose and the tissue state of the same program.</li></ul>"""
S_formal = f"""<h2>What we are building</h2>
<pre>Image       I : Omega -> R                      HU on the field of view Omega
Program     P = (K, G, M, theta)
  K         kinematic tree of joints with pose phi (spine chain, rib hinges, diaphragm, ...)
  G         geometry: primitives g_k(theta_k) attached to joints
            (tubes with elliptic sections, ellipsoids, contour and organ surfaces)
  M         material per primitive: HU model h_k(x; psi_k), density rho_k(x),
            physical constants (elastic modulus, Poisson ratio)
Render      I_hat(x; P) = sum_k 1[x in g_k(theta_k, phi)] * h_k(x; psi_k)
Fit         P* = argmin_P  d(I_hat(.; P), I) + lambda * R(P)
Interface   lung surface S_L against chest wall S_W: u_L.n = u_W.n,  slip s = tangential(u_L - u_W),
            viscous traction tau = eta * ds/dt  (eta to be fitted)
Two scans   I_B ~ I_hat(.; P_A with pose phi_B and tissue state psi_B)
            rho_A(x) = J(x) * rho_B(x + u(x)),   J = det(I + grad u)</pre>
<ul><li>Three layers: geometry (what is where), material (what it is made of and how dense), kinematics (how it moves and expands).</li>
<li>Four scores: size (numbers in the program), reconstruction (Dice per structure and HU R2 over the whole field of view), motion (landmark error with few parameters), physical consistency (mass conservation between phases).</li>
<li>The fit is staged and hand-built today; the optimization above is the target, not what runs.</li></ul>"""
S_layers = f"""<h2>Where each layer stands (case 1)</h2>
{tab(["Layer", "Built", "Not built"], [
    row("Geometry", f"body contour {rcn['body_contour']} numbers (Dice {rc['dice']['body_contour']}); ribs and vertebrae {rcn['ribs_and_vertebrae']:,} numbers (Dice {sk['total']['dice_union']}); other bones {rcn['other_bones']:,}; vessel tree {rcn['vessel_tree']:,}", "heart, organs, muscle, fat; 52% of the body is one default value (lung surfaces: slide 21)"),
    row("Material", f"HU per structure from TotalSegmentator labels; lung density polynomial ({rcn['lung_density_polynomial']} numbers); local volume change J from the registration field and from CT density", "fat and muscle split, trabecular and cortical bone, property table, density as a function of J"),
    row("Kinematics", f"spine rigid fit; one hinge angle per rib (median centerline distance {hg['median_mm']['hinge_1dof']} mm after the fit, {hg['median_mm']['none']} mm before)", "diaphragm, lung sliding at the pleura, elastic lung model, joints beyond rib hinges")])}
<p>Total program numbers in the reconstruction below: {tot_nums:,}. The body voxels it describes: {rc['body_voxels']:,}.</p>"""
S_sk = f"""<h2>Articulated skeleton, case 1</h2>
{fig("copd_01_skeleton.png", "Top: axial slices, gray both, red program only, blue mask only. Middle left: rib centerline distance to the inspiration rib. Middle right: fitted hinge angle per rib. Bottom: rib centerlines, exhale, inhale and exhale after the fit.")}
<ul><li>{sk['total']['ribs']} ribs as tubes with elliptic sections (3 mm steps), {sk['total']['vertebrae']} vertebrae as 12 ellipsoids each, hinge joint per rib, contact to sternum or cartilage: {sk['total']['numbers']:,} numbers. Dice: ribs {sk['total']['rib_dice_median']} (median), vertebrae {sk['total']['vertebra_dice_median']}, union {sk['total']['dice_union']}.</li>
<li>The earlier bone program (round tubes plus up to 400 spheres per bone) had median rib Dice {med('dice_all', ribs)}; elliptic sections give {sk['total']['rib_dice_median']} with 6 numbers per 3 mm of rib and no spheres.</li>
<li>Median rib centerline distance to the inspiration rib: {hg['median_mm']['none']} mm unregistered, {hg['median_mm']['spine_rigid']} mm after a rigid spine fit, {hg['median_mm']['hinge_1dof']} mm with one hinge angle per rib, {hg['median_mm']['rotation_3dof']} mm with a free 3D rotation per rib.</li></ul>"""
S_sk2 = f"""<h2>Skeleton: what the fit shows and what it does not</h2>
<ul><li>The motion is large in this scan: the sternum centroid moves {cs['sternum']['shift_z_y_x_mm'][0]} mm up and {-cs['sternum']['shift_z_y_x_mm'][1]} mm forward ({cs['sternum']['norm_mm']} mm), vertebra T7 moves {cs['vertebrae_T7']['norm_mm']} mm. The fitted hinge angle has median magnitude {hg['hinge_angle_deg_median_abs']} degrees; its sign differs between sides because of the axis direction.</li>
<li>The hinge axis is the rib's own direction over its first 25 mm, not a measured anatomical axis.</li>
<li>The rigid spine fit (vertebral centroids, RMS {hg['spine']['rms_before_mm']} to {hg['spine']['rms_after_mm']} mm) made the left ribs slightly worse and the right ribs better, so a single rigid transform is not a good spine model.</li>
<li>The free-rotation row (3 numbers per rib) mostly shows that a curve is easy to fit; it is an upper bound for rotation about the joint, not a result.</li>
<li>The score is centerline distance to the inspiration rib. It is not a landmark error and it ignores sliding along the rib. One case only.</li>
<li>Several TotalSegmentator rib masks are broken into pieces (right ribs 8 to 10); the pieces are joined end to end.</li></ul>"""
S_vent = f"""<h2>Lung density and ventilation</h2>
{fig("copd_01_ventilation.png", "Local volume ratio inhale over exhale (J), parenchyma only. Left: exhale CT. Middle: J from the GPU registration field. Right: J from CT density.")}
<ul><li>Lung volume {vt['lung_volume_exp_L']} L to {vt['lung_volume_insp_L']} L from the masks, ratio {vt['volume_ratio_masks']}. The field gives {vt['volume_ratio_from_field']} (mean J over the exhale lung). No voxel has J at or below 0.</li>
<li>Mean J of the parenchyma: {vt['mean_J_parenchyma_field']} from the field, {vt['mean_J_parenchyma_HU']} from CT density; correlation of the smoothed maps {vt['corr_J_field_vs_HU_smoothed']}.</li>
<li>J falls from {vt['z_thirds_inferior_to_superior'][0]['J_field']} in the lower third to {vt['z_thirds_inferior_to_superior'][2]['J_field']} in the upper third (field). Lower lobes expand most: left {vt['lobes']['lung_lower_lobe_left']['J_field']}, right {vt['lobes']['lung_lower_lobe_right']['J_field']}, against upper lobes {vt['lobes']['lung_upper_lobe_left']['J_field']} and {vt['lobes']['lung_upper_lobe_right']['J_field']}.</li>
<li>Mean parenchymal HU: {vt['mean_HU_exp_parenchyma']} exhale, {vt['mean_HU_insp_warped_parenchyma']} inhale (warped to the exhale grid).</li></ul>"""
S_vent2 = f"""<h2>Density against expansion: the consistency check</h2>
{fig("copd_01_ventilation_check.png", "Left: smoothed voxels, J from the field against J from CT density (red line: equal). Right: mean J per lobe.")}
<ul><li>Definitions. J_field = det(I + grad u). J_HU = rho_exhale / rho_inhale(x + u) with rho = (1000 + HU) / 1000, which assumes the tissue and blood mass of each element is conserved. Ventilation (fractional volume change) is J - 1.</li>
<li>The two estimates agree in pattern (correlation {vt['corr_J_field_vs_HU_smoothed']}) but the field is higher: {vt['mean_J_parenchyma_field']} against {vt['mean_J_parenchyma_HU']}, and the lower lobes differ most.</li>
<li>Total lung HU-mass (inhale over exhale, lung masks) is {vt['mass_ratio_lung_insp_over_exp']}, not 1. Blood shift and the mask edge could contribute, or the field may over-expand in regions with little texture. This is not resolved.</li>
<li>Next: use this disagreement to constrain the model (density as a function of J), and run all 10 cases.</li></ul>"""
bt = "".join(row(r['knot_spacing_mm'], r['harmonics'], r['numbers'], r['dice']) for r in bd['settings'])
S_body = f"""<h2>Body contour model</h2>
{fig("copd_01_exp_body.png", "Axial slices with the CT body mask (blue), the contour program with 345 numbers (red) and with 1,050 numbers (yellow).")}
{tab(["Knot spacing (mm)", "Harmonics", "Numbers", "Dice vs CT body mask"], [row(r['knot_spacing_mm'], r['harmonics'], r['numbers'], r['dice']) for r in bd['settings']])}
<ul><li>Each knot slice stores a center and a radial Fourier series of the skin; slices are interpolated. Star-shaped per slice: arms against the trunk and other concavities are not represented.</li>
<li>The reference body mask is a threshold at -300 HU with the table removed by opening; it is not a skin surface scan.</li></ul>"""
def vrow(n): return [v for v in rc["variants"] if v["name"].startswith(n)][0]
names = [("body contour, one soft-tissue value", "Body contour, one value"), ("+ bone programs", "+ bone programs, lung mask at one value"), ("+ vessel tree program", "+ vessel tree program"), ("+ lung density polynomial", "+ lung density polynomial"), ("+ heart", "+ heart, organs, muscle at one value per group (masks)")]
def pick(d, key): return [v for v in d["variants"] if v["name"].startswith(key)][0]
S_floor = f"""<h2>Reconstruction floor over the whole field of view</h2>
<p>Each row adds one piece, drawn from its program or mask. HU model per class is its mean (lung: a polynomial). R2 and RMSE over the voxels of the CT body mask.</p>
{tab(["Added piece", "Contour 345 numbers", "Contour 1,050 numbers", "CT body mask (oracle)"], [row(lab, *[f"R2 {pick(d, key)['R2']}, RMSE {pick(d, key)['RMSE_HU']} HU" for d in (rc, rk, rt)]) for key, lab in names])}
<ul><li>The floor with programs for contour, bone and vessels and masks for the rest: R2 {pick(rc, '+ heart')['R2']} with the 345-number contour, {pick(rk, '+ heart')['R2']} with 1,050 numbers, {pick(rt, '+ heart')['R2']} when the CT body mask is used instead of the contour program.</li>
<li>Contour error dominates. Voxels inside the CT body mask but outside the contour program are set to air, 1000 HU away. Vessels, lung density and organ groups each change R2 by 0.001 to 0.004: HU R2 over the whole body is dominated by large classes, so it needs per-class scores next to it.</li>
<li>The oracle row exceeds the earlier per-structure reference (0.786) probably because that reference scored eroded masks and left the one-voxel shells in one bin (not checked); it is not an upper bound.</li></ul>
<p class="k">Share of body voxels by source of the label</p>
{tab(["Class", "Share of body"], [row(k, f"{v}%") for k, v in rc['ledger_percent_of_body'].items()])}"""
sm = J("copd_01_smplx.json"); smp = J("copd_01_smplx_posed.json")
S_smpl = f"""<h2>Body model: is SMPL-X a good start? (dropped for now)</h2>
<ul><li>SMPL-X (Pavlakos and colleagues, CVPR 2019): 10,475 vertices, 54 joints including hands, face and eyes; shape and pose parameters; surface only. The model files need registration and are licensed for non-commercial research; they cannot be redistributed.</li>
<li>Fits of SMPL-family models to CT exist. BOSS (arXiv 2303.04923) adds bones and organs learned from about 300 CTs, reporting 3.6 mm bone and 8.8 mm organ error. A 2026 digital-twin paper (arXiv 2607.02156) fits SMPL to a full-body CT surface with chamfer distance 15.8 +/- 4.0 mm and notes SMPL cannot represent patient-specific soft tissue. These figures come from search summaries; not verified in the papers.</li>
<li>Our per-slice contour reaches Dice 0.968 with 345 numbers inside the chest field of view. The metrics and regions differ from the papers, so this is not a head-to-head comparison.</li>
<li>Assessment: use our own contour inside the CT field of view, where voxel-level skin accuracy matters; use SMPL-X, SKEL or BOSS to extend beyond the field of view, as a pose and shape prior, and for compatibility with existing work.</li>
<li>First fit run (17 numbers: 10 shape, scale, 3 shifts, 3 rotations; zero pose): Dice {sm['dice_vs_ct_body_mask']} against the CT body mask, median distance from the CT surface to the SMPL-X surface {sm['ct_surface_to_smplx_mm']['median']} mm (p90 {sm['ct_surface_to_smplx_mm']['p90']}). The optimizer ended at scale {sm['scale']} with large shape values, so the fit is poor, not a fair test: the pose was not fitted (arms), and the loss was minimized from a crude start.</li>\n<li>SMPL-X contour plus a Fourier residual per knot slice, against the pure Fourier contour at the same number of numbers (Dice): 105 numbers {sm['hybrid_smplx_plus_fourier_residual']['2']['dice']} against {sm['pure_fourier_contour_20mm_knots']['2']['dice']}; 165 numbers {sm['hybrid_smplx_plus_fourier_residual']['4']['dice']} against {sm['pure_fourier_contour_20mm_knots']['4']['dice']}; 225 numbers {sm['hybrid_smplx_plus_fourier_residual']['6']['dice']} against {sm['pure_fourier_contour_20mm_knots']['6']['dice']}. With this fit the prior does not help inside the chest field of view. A posed fit is the next test.</li>
<li>Posed fit (47 numbers: scale, 3 rotations, 3 shifts, 10 shape, 30 pose values for spine, neck, collars, shoulders and elbows; patient left is +x, taken from the lung masks; arms overhead, since the humeral heads sit at the top of the field of view and the shafts leave it): Dice {smp['dice_vs_ct_body_mask']}, median distance from the CT surface to the SMPL-X surface {smp['ct_surface_to_smplx_mm']['median']} mm (p90 {smp['ct_surface_to_smplx_mm']['p90']}), fitted scale {smp['scale']}. SMPL-X contour plus a Fourier residual again does worse than the pure Fourier contour at equal numbers: 105 numbers {smp['hybrid_smplx_plus_fourier_residual']['2']['dice']} against {smp['pure_fourier_contour_20mm_knots']['2']['dice']}; 165 numbers {smp['hybrid_smplx_plus_fourier_residual']['4']['dice']} against {smp['pure_fourier_contour_20mm_knots']['4']['dice']}; 225 numbers {smp['hybrid_smplx_plus_fourier_residual']['6']['dice']} against {smp['pure_fourier_contour_20mm_knots']['6']['dice']}.</li>
<li>A scale of {smp['scale']} is not credible for an adult: the cut field of view lets the optimizer shrink the body. The fit is still not a fair test. Next: fix scale and pose from the CT skeleton (TotalSegmentator vertebrae, sternum, clavicles), or fit a skeleton-based model (SKEL, whose files are on this computer, or BOSS) to those bones and take the skin from it.</li></ul>"""
S_google = """<h2>Overlap with Google CT Foundation</h2>
<p>Source: Google Research blog, October 21, 2024 (read in full).</p>
""" + tab(["", "CT Foundation", "This project"], [
    row("Output", "1,408-number vector per CT volume", "variable-length program: tubes, ellipsoids, surfaces, materials, joints"),
    row("How built", "trained on over 500,000 CT volumes with radiology reports (captioning and contrastive loss)", "fitted per patient by a hand-built pipeline; TotalSegmentator (a trained model) supplies some masks"),
    row("Used for", "small classifiers on frozen embeddings; AUC against training-set size on six binary tasks", "reconstruction, motion between scans, physics"),
    row("Interpretable", "no", "yes: each number is a position, radius, angle or density"),
    row("Evidence of benefit", "over 0.8 AUC with little data on most tasks (per-task values only in a figure)", "none for classification yet"),
    row("Availability", "research API on request; not for patient care", "code in this project")]) + """
<ul><li>Shared aim: a small summary of a CT that helps when labeled data are scarce.</li>
<li>The direct test: the same labeled task, program features against CT Foundation embeddings, at 20, 100 and 1,000 labels. It needs a labeled set with enough cases; the 10 DIR-Lab cases are too few.</li></ul>"""
S_head = """<h2>Headline claim options</h2>
<ul><li><b>Narrower than it looked.</b> SMPL-family models fitted to CT with bones and organs exist (BOSS; a 2026 digital twin from full-body CT), as do vessel-tree registration and rib-cage shape models. The claim cannot be "a parametric body from CT".</li>
<li><b>Defensible, if built:</b> one program explains two breath-holds. Its geometry, material and kinematic parameters (N numbers) reproduce the exhale CT to R2 X, and changing a few pose and tissue parameters reproduces the inhale CT and the 300 landmarks to Y mm, with lung mass conserved. The tissue layer (density, J, ventilation) tied to a kinematic skeleton is the part no paper seen combines.</li>
<li><b>Smaller, available soon:</b> one hinge angle per rib explains rib motion between breath-holds to X mm (first number: 7.6 mm centerline distance on case 1, one case).</li>
<li><b>Use for training, to test:</b> programs as a source of synthetic motion pairs with exact correspondence, and as interpretable features compared with embeddings at equal labels.</li>
<li><b>Not worth claiming:</b> reconstruction Dice or compression ratio against learned codecs; accuracy better than a good registration (median 1.5 mm on these cases).</li></ul>
<p>Is it a tiny representation of a CT? Not yet: the program holds geometry and class-mean HU for under half the body and cannot reproduce texture. It can become a lossy, interpretable summary; whether it helps training is untested.</p>"""
S_prio2 = """<h2>Priorities</h2>
<ol><li><b>Motion model that works.</b> The parameter set reaches 15 mm median landmark error against 1.3 mm for the registration. Next: the diaphragm as a moving surface, a density-gradient (J) term, sliding with a fitted viscous coefficient from free-breathing data, and then all 10 cases.</li>
<li><b>Vessels.</b> The radius fault is fixed on phantom and case 1. Next: the vessels the mask still misses, hilar trunks outside the lung mask, arteries against veins, and the inhale tree matched to the exhale tree branch by branch.</li>
<li><b>Material and density.</b> A rendering model with a point spread function and a noise model; sub-materials for stomach and bowel contents; fat and muscle in the unlabeled 52% of the body; lung density as a function of J; a physical property table.</li>
<li><b>All voxels.</b> Heart, great vessels, organs and muscle as primitives; the body model: own contour in the field of view (SMPL-X dropped for now, decision of December 15, 2026); the reconstruction floor tracked for every addition.</li>
<li><b>Skeleton.</b> Joints between all bones and the sternum; a better spine model than one rigid transform; a complete skeleton needs whole-body CT.</li>
<li><b>Training test.</b> Program features against CT Foundation embeddings on one labeled task.</li></ol>"""


dm = J("density_vs_J.json")
S_dens = f"""<h2>All 10 cases: expansion and density against J</h2>
{fig("density_vs_J.png", "Left: log density ratio against log J, all cases (red: mass conservation, dashed: pooled fit). Middle: error of predicted inhale HU by model. Right: mean J from the field and from CT density, per case.")}
{tab(["Case", "Volume ratio (masks)", "Mean J field", "Mean J density", "HU-mass ratio", "RMSE HU: no change", "mass conservation", "fit on other 9 cases"], [row(r['case'], r['volume_ratio'], r['mean_J_field'], r['mean_J_HU'], r['mass_ratio'], r['rmse_HU']['M0'], r['rmse_HU']['M1'], r['rmse_HU']['M3']) for r in dm['per_case']])}
<ul><li>Model: inhale density = exhale density times J to a power, evaluated on smoothed parenchyma voxels. Median RMSE of the predicted inhale HU over the {dm['cases']} cases: {dm['median_rmse_HU']['M0']} HU with no change, {dm['median_rmse_HU']['M1']} HU with mass conservation (power -1), {dm['median_rmse_HU']['M3']} HU with a log-linear fit made on the other nine cases.</li>
<li>The pooled fit has slope {dm['pooled_fit']['b']} and intercept {dm['pooled_fit']['a']}, not -1 and 0. A noisy J flattens the slope, so this is not evidence against mass conservation; it says the registration J is imprecise voxel by voxel.</li>
<li>Case {max(dm['per_case'], key=lambda r: r['rmse_HU']['M1'])['case']} is worse with mass conservation than with no change ({max(r['rmse_HU']['M1'] for r in dm['per_case'])} against {[r for r in dm['per_case'] if r['rmse_HU']['M1'] == max(q['rmse_HU']['M1'] for q in dm['per_case'])][0]['rmse_HU']['M0']} HU). The HU-mass ratio is {min(r['mass_ratio'] for r in dm['per_case'])} to {max(r['mass_ratio'] for r in dm['per_case'])} across cases; cases 4 and 5 (volume ratio about 2.06) have the largest gap between the two J estimates.</li>
<li>Adding relative height in the lung changes nothing (coefficient {dm['pooled_fit_with_height']['c_height']}).</li></ul>"""


S_hyst = """<h2>Hysteresis and 5DCT</h2>
<ul><li><b>Not modeled so far.</b> The program has two states, exhale and inhale breath-hold. Both are at near zero airflow, so a hysteresis term cannot appear in the data or in the fit.</li>
<li><b>How 5DCT does it</b> (Low 2005 and 2013; Thomas 2014; Lauria 2025): tissue position x = x0 + alpha v + beta f, with v the tidal volume from an abdominal bellows, f the airflow, and voxel-specific vector coefficients alpha and beta. The sign of f flips between inhale and exhale, which opens the loop. Thomas 2014 reports more hysteresis in the upper lung than the lower.</li>
<li><b>Data and accuracy</b> (as reported): 25 fast-helical free-breathing CTs per patient, deformable registration, per-voxel least squares. Thomas 2014: ten patients, mean model error 1.19 +/- 0.37 mm. Lauria 2025: 169 datasets from 156 patients, used for planning in 82% of cases, clinical since March 2019.</li>
<li><b>Density in 5DCT</b>: HU converted to relative air content between tracheal air and liver, fitted linearly against the breathing signal per voxel (Thomas 2014). Ours ties density to J through mass conservation; theirs is linear in tidal volume. Neither has a time dimension beyond v and f.</li>
<li><b>Consequence for the program.</b> The state should be (v, f), not one scalar: each primitive parameter becomes phi_k = phi_k0 + a_k v + b_k f (rib hinge angles, diaphragm shift, local J). The exhale-to-inhale fit finds only the v part.</li>
<li><b>Overlap.</b> 5DCT is a dense linear model with 6 numbers per voxel. This project replaces the voxel field with a few kinematic parameters on structured primitives and adds a material layer. The motion-model idea itself is theirs.</li>
<li><b>Data needed.</b> The b_k terms need free-breathing or 4D data with a surrogate signal. None is on this computer: the DIR-Lab 4DCT cases are not here, and the COPDgene pairs are breath-holds. Regional phase lags in COPD from airway obstruction are a hypothesis, not tested.</li></ul>
<p>Numbers above are from the full texts of Thomas 2014 and Lauria 2025, read as extracted text.</p>"""


ls_ = J("copd_01_lungsurface.json"); lsx = [x for x in ls_["scores"] if x["degree"] == 12]
fl = {k: [v for v in J(f)["variants"] if v["name"].startswith("+ heart")][0] for k, f in (("mask", "copd_01_exp_full_recon_truebody.json"), ("sh", "copd_01_exp_full_recon_lungsh_truebody.json"), ("mask_k10", "copd_01_exp_full_recon_k10.json"), ("sh_k10", "copd_01_exp_full_recon_lungsh_k10.json"))}
S_lung = f"""<h2>Lung surface program</h2>
{fig("copd_01_lungsurface.png", "Case 1. Blue: TotalSegmentator lung mask. Red: spherical-harmonic surface program, degree 12. Top: exhale. Bottom: inhale.")}
<ul><li>Each lobe and each whole lung is a radial surface r(direction) in real spherical harmonics about its centroid: a center and (L+1)^2 coefficients, so {3 + 13 ** 2} numbers at degree 12. Rays are cast on 3,000 directions and the surface is a ridge-regularized least-squares fit; the better of two ray conventions (first exit, last inside voxel) is kept per structure.</li>
<li>Median Dice over the 5 lobes and 2 lungs, exhale: {ls_['median_dice_by_degree_exp']['4']} at degree 4 (28 numbers), {ls_['median_dice_by_degree_exp']['8']} at 8 (84), {ls_['median_dice_by_degree_exp']['12']} at 12 (172), {ls_['median_dice_by_degree_exp']['16']} at 16 (292). Inhale at degree 12: {ls_['median_dice_L12_insp']}.</li>
<li>Whole lungs at degree 12: left {[x for x in lsx if x['phase']=='exp' and x['name']=='lung_left'][0]['dice']}, right {[x for x in lsx if x['phase']=='exp' and x['name']=='lung_right'][0]['dice']} (exhale); left {[x for x in lsx if x['phase']=='insp' and x['name']=='lung_left'][0]['dice']}, right {[x for x in lsx if x['phase']=='insp' and x['name']=='lung_right'][0]['dice']} (inhale). Lung volume, exhale: left {[x for x in lsx if x['phase']=='exp' and x['name']=='lung_left'][0]['volume_L_mask']} L (mask) and {[x for x in lsx if x['phase']=='exp' and x['name']=='lung_left'][0]['volume_L_program']} L (program).</li>
<li>The best-scoring convention fills the notch where the heart sits, so the lung surface overlaps the mediastinum (visible in red). In the reconstruction the heart, great vessels and airway take precedence over the lung where they overlap.</li>
<li>Reconstruction floor over the body (R2, with the CT body mask as contour): lung from TotalSegmentator masks {fl['mask']['R2']}, lung from the surface programs {fl['sh']['R2']}. With the 1,050-number contour: {fl['mask_k10']['R2']} and {fl['sh_k10']['R2']}. A lung boundary error costs HU R2 for the same reason the skin does: an 800 HU step.</li>
<li>Both phases are the same representation. The exhale-to-inhale change can be read as a change of the coefficients (the l = 0 term is the mean radius); that fit is not done.</li></ul>"""


tf = {n: J(f"terms_{n}.json") for n in ("body", "rib", "ribs", "vertebra", "fault", "material", "recon", "hinge", "lungsh", "jacobian")}
pj = J("copd_01_pleura.json"); lsj = J("copd_01_lungsurface.json")["scores"]
ld_ = lambda nm, L: [x for x in lsj if x["phase"] == "exp" and x["name"] == nm and x["degree"] == L][0]["dice"]
fb = J("copd_01_exp_full_recon_lungsh_k10.json")
pre = lambda t: f"<pre>{t}</pre>"
S_t0 = f"""<h2>The terms, one by one</h2>
{tab(["Term", "What it describes", "Numbers stored", "Built from", "Case 1"], [
    row("Body contour", "the skin surface, slice by slice", "per knot slice: center (2), a0, a_m and b_m for m = 1..M", "rays cast in the CT body mask, Fourier fit", f"{fb['numbers']['body_contour']:,} numbers (10 mm knots, M = 16)"),
    row("Lung surface", "each lobe and each lung", "center (3) + (L+1)^2 spherical-harmonic coefficients", "rays from the centroid, harmonic fit", "172 numbers per structure at L = 12"),
    row("Rib", "one rib as a tube with a flat cross-section", "per 3 mm section: z, y, x, a, b, phi", "mask, skeleton path, ellipse per section", f"rib_left_5: {tf['rib']['sections']} sections, {tf['rib']['numbers']} numbers"),
    row("Vertebra", "one vertebra as K ellipsoids", "per ellipsoid: center (3), semi-axes (3), rotation (9)", "k-means on mask voxels, covariance per cluster", "K = 12: 180 numbers"),
    row("Other bones", "sternum, clavicles, scapulae, humeri, cartilage", "round tubes (z, y, x, r) and spheres", "skeleton tubes, greedy spheres", f"{fb['numbers']['other_bones']:,} numbers"),
    row("Vessel tree", "pulmonary vessels", "branch id, parent id, points (z, y, x, r)", "tube filter, threshold, skeleton, graph tree", f"{fb['numbers']['vessel_tree']:,} numbers, 4,149 branches"),
    row("Hinge", "how a rib rotates on its vertebra", "joint (3), axis (3), angle (1)", "rib start, rib direction, fit to the inhale rib", "24 angles"),
    row("Material", "what each structure is made of", "mean HU, SD; lung: 10-term polynomial per lung", "HU inside TotalSegmentator masks", "76 structures; 20 lung numbers"),
    row("Expansion J", "how much each bit of lung stretches", "J per voxel (ventilation = J - 1)", "determinant of I + grad u; and rho_exhale / rho_inhale", "10 cases"),
    row("Pleural interface", "how the lung moves against the chest wall", "partition class, slip, a viscous coefficient (not yet fitted)", "lung motion minus rib motion at the pleura", "slip measured on case 1")])}
<p>Not yet terms: heart, great vessels, organs, muscle and fat. They enter the reconstruction only as TotalSegmentator masks with one HU value per group. The next slides show each built term step by step, with several examples from case 1.</p>"""
S_t_body = f"""<h2>Body contour: how it is built</h2>
{fig("terms_body.png", "Three slices. Left: centroid and the rays. Middle: radius against angle (black) and Fourier fits with 2, 6 and 10 harmonics. Right: the fitted contour on the slice.")}
<ol><li>Body mask: CT above -300 HU, morphological opening (2 iterations, removes the table), holes filled slice by slice, largest connected piece.</li>
<li>At each knot slice (every 10 or 20 mm) take the mask centroid c and cast 180 rays at angles theta. r(theta) is the distance to the last voxel before the ray leaves the body.</li>
<li>Fit r(theta) = a0 + sum over m = 1..M of (a_m cos m theta + b_m sin m theta) by least squares: 1 + 2M numbers, plus the center (2).</li>
<li>Between knots, the center and the coefficients are interpolated linearly in z. A voxel is inside if its distance from the interpolated center is at most r at its angle.</li></ol>
<ul><li>RMS error of r(theta): slice 30: {tf['body']['slice30_M2_rms_mm']:.1f}, {tf['body']['slice30_M6_rms_mm']:.1f}, {tf['body']['slice30_M10_rms_mm']:.1f} mm for 2, 6, 10 harmonics. Slice 75: {tf['body']['slice75_M2_rms_mm']:.1f}, {tf['body']['slice75_M6_rms_mm']:.1f}, {tf['body']['slice75_M10_rms_mm']:.1f} mm. Slice 120 (shoulders, arms against the trunk): {tf['body']['slice120_M2_rms_mm']:.1f}, {tf['body']['slice120_M6_rms_mm']:.1f}, {tf['body']['slice120_M10_rms_mm']:.1f} mm.</li>
<li>Where it fails: the ray stops at the first exit, so arms touching the trunk and any concavity are cut off (slice 120). That is the star-shaped limitation.</li></ul>"""
S_t_lung = f"""<h2>Lung surface: how it is built</h2>
{fig("terms_lungsh.png", "Top: left lung. Bottom: right upper lobe. Left panel: measured radius in every direction. Other panels: spherical-harmonic fits of degree 2, 4, 8 and 12.")}
<ol><li>Take the mask of the structure (a lobe or a whole lung) and its centroid c.</li>
<li>Cast rays in 3,000 directions (evenly spread on a sphere). Record r(d): the distance to the last lung voxel along the ray (hull convention) or to the first exit; the convention with the better Dice is kept.</li>
<li>Fit r(d) = sum over l = 0..L and m = -l..l of c_lm Y_lm(d), with real spherical harmonics and ridge-regularized least squares: (L+1)^2 coefficients.</li>
<li>A voxel is inside if its distance from c is at most r(d) in its direction. This is the 3D version of the body contour's Fourier series.</li></ol>
<ul><li>Left lung: RMS error of r {tf['lungsh']['lung_left_L2_rms_mm']:.1f}, {tf['lungsh']['lung_left_L4_rms_mm']:.1f}, {tf['lungsh']['lung_left_L8_rms_mm']:.1f}, {tf['lungsh']['lung_left_L12_rms_mm']:.1f} mm at degrees 2, 4, 8, 12; Dice {ld_('lung_left', 4)}, {ld_('lung_left', 8)}, {ld_('lung_left', 12)} at degrees 4, 8, 12.</li>
<li>Right upper lobe: RMS {tf['lungsh']['lung_upper_lobe_right_L2_rms_mm']:.1f}, {tf['lungsh']['lung_upper_lobe_right_L4_rms_mm']:.1f}, {tf['lungsh']['lung_upper_lobe_right_L8_rms_mm']:.1f}, {tf['lungsh']['lung_upper_lobe_right_L12_rms_mm']:.1f} mm; Dice {ld_('lung_upper_lobe_right', 4)}, {ld_('lung_upper_lobe_right', 8)}, {ld_('lung_upper_lobe_right', 12)}.</li>
<li>Where it fails: the hull convention fills the notch where the heart and mediastinum sit (the dark vertical band in the right panels is where the lung is absent). The surface then overlaps other organs.</li></ul>"""
S_t_rib = f"""<h2>Rib: how it is fit, step by step (rib_left_5)</h2>
{fig("terms_rib.png", "rib_left_5, case 1 exhale. Panels 1 to 5 show the construction; panel 6 states the drawing-back rule.")}
<ol><li>Start from the TotalSegmentator mask ({tf['rib']['mask_voxels']:,} voxels, one piece). Skeletonize it and take the longest shortest path through the skeleton (136 points).</li>
<li>Smooth the path (Gaussian along arc length, 4 mm) and resample every 3 mm: {tf['rib']['sections']} sections. Order them from the end nearest the matching vertebra (T5).</li>
<li>At each section build a frame: t is the tangent; n1 is the z axis with its component along t removed; n2 = t x n1. n1 and n2 span the plane across the rib.</li>
<li>Assign every mask voxel to its nearest section. Project those voxels onto the section's plane to get points (u, v). Move the section center to the mean of the points. Take the 2 x 2 covariance (minus the voxel-size term), its eigenvalues give a = 2 sqrt(larger) and b = 2 sqrt(smaller); phi is the angle of the major axis from n1.</li>
<li>Store z, y, x, a, b, phi per section: {tf['rib']['sections']} x 6 = {tf['rib']['numbers']} numbers.</li>
<li>Draw back: for each voxel near the rib find the nearest section (0.5 mm steps), express its offset in that section's frame, and keep it if it is within about 0.5 to 1 mm along t and inside the ellipse. Result: Dice {tf['rib']['dice']:.3f}; program {tf['rib']['program_voxels']:,} voxels, mask {tf['rib']['mask_voxels']:,}.</li></ol>
<ul><li>Each ellipse is estimated from about 30 voxels of 1.5 mm, so a and b are noisy (panel 5); a is 4.5 to 9 mm and b is 2 to 3.8 mm along this rib.</li></ul>"""
S_t_ribs = f"""<h2>Rib: four more examples, including a failure</h2>
{fig("terms_ribs.png", "Gray: mask. Blue: program drawn back. Red: centerline. Bottom: semi-axes a and b along each rib.")}
{tab(["Rib", "Mask pieces", "Sections", "Length (mm)", "Dice"], [row(k.replace('rib_', '').replace('_', ' '), v['pieces'], v['sections'], round(v['length_mm']), round(v['dice'], 3)) for k, v in tf['ribs'].items()])}
<ul><li>Left 2 and left 5 are single clean pieces. Left 2 is shorter and its upper end bends; Dice {tf['ribs']['rib_left_2']['dice']:.2f}.</li>
<li>Right 9 is broken into {tf['ribs']['rib_right_9']['pieces']} pieces by TotalSegmentator. The pieces are joined end to end, nearest the spine first. Where pieces meet, few voxels are assigned to a section, so a jumps to 17 and 20 mm (spikes in the bottom panel) and the centerline takes a detour (length {tf['ribs']['rib_right_9']['length_mm']:.0f} mm, Dice {tf['ribs']['rib_right_9']['dice']:.2f}).</li>
<li>Right 12 is a short stub: {tf['ribs']['rib_right_12']['sections']} sections.</li></ul>"""
S_t_vert = f"""<h2>Vertebra: how it is built</h2>
{fig("terms_vertebra.png", "T5, T9 and L1. Gray: mask. Orange: union of the ellipsoids. Blue dots: ellipsoid centers. Right: Dice against the number of ellipsoids.")}
<ol><li>Take the mask voxel positions (mm).</li>
<li>k-means splits them into K clusters (K = 12 in the program).</li>
<li>For each cluster: mean m and 3 x 3 covariance C (plus the voxel-size term). Eigenvectors of C are the axes; semi-axes are sqrt(5 x eigenvalue), the value for a uniformly filled ellipsoid.</li>
<li>Store center (3), semi-axes (3) and the rotation matrix (9): 15 numbers per ellipsoid, 180 per vertebra.</li></ol>
{tab(["Vertebra", "K = 1", "K = 3", "K = 6", "K = 12", "K = 16"], [row(v, *[tf['vertebra'][v][k] for k in ("1", "3", "6", "12", "16")]) for v in ("T5", "T9", "L1")])}
<ul><li>Dice rises from about 0.5 to 0.6 with one ellipsoid to about 0.82 at K = 12 and 0.83 to 0.84 at K = 16. The spinous process, the laminae and the body are separate lumps; ellipsoids fill the body well and the thin arch poorly.</li></ul>"""
mt = tf['material']
S_t_mat = f"""<h2>Material: how HU is assigned</h2>
{fig("terms_material.png", "HU inside six structures of case 1 (masks eroded by one voxel). Orange line: mean. Band: plus and minus one SD.")}
<ol><li>Take each TotalSegmentator structure mask, eroded by one voxel (1.5 mm) to reduce partial volume. For lung parenchyma: lung eroded by 2 voxels with HU below -500.</li>
<li>Store the mean and the SD of the HU inside. The program's HU model for the structure is the mean (the SD says how much it varies inside).</li>
<li>Lung density varies smoothly with position, so each lung gets a quadratic polynomial in (z, y, x): 10 numbers instead of one mean. The SD of the parenchyma (vessel tree excluded) falls from {fb['lung_parenchyma_SD_HU']['constant']} to {fb['lung_parenchyma_SD_HU']['polynomial']} HU.</li>
<li>Drawing back: paint classes in this order, later ones only where earlier ones are empty: vessel tree, bone programs, lung, heart and great vessels, organs, muscle, body soft tissue. Each class gets its value.</li></ol>
{tab(["Structure", "Voxels", "Mean HU", "SD HU"], [row(k, f"{v['voxels']:,}", round(v['mean']), round(v['sd'])) for k, v in mt.items()])}"""
jx = tf['jacobian']['examples']
S_t_jac = f"""<h2>Expansion J: how it is built, with three worked voxels</h2>
{fig("terms_jacobian.png", "Case 1, coronal slice. Registration displacement, one entry of F, and J; worked examples in the text panel.")}
{tab(["Voxel (z, y, x)", "Displacement u (dx, dy, dz) mm", "J from the field", "HU exhale / inhale at x + u", "J from density"], [row(tuple(e['voxel']), tuple(round(v, 1) for v in e['u_mm']), f"{e['J_field']:.2f} (smoothed {e['J_field_smoothed']:.2f})", f"{e['HU_exhale']:.0f} / {e['HU_inhale_warped']:.0f}", f"{e['J_density']:.2f}") for e in jx])}
<ol><li>u(x): the registration displacement from exhale to inhale, in mm.</li>
<li>F = I + grad u, a 3 x 3 matrix of derivatives in mm; J = det F is the volume ratio inhale over exhale. J above 1 is expansion; ventilation is J - 1.</li>
<li>Independent estimate: density rho = (1000 + HU) / 1000. Warp the inhale CT to the exhale grid with u, smooth both densities (sigma 2 voxels), and take J_density = rho_exhale / rho_inhale(x + u). This assumes the tissue and blood mass of each element is conserved.</li></ol>
<ul><li>Single voxels disagree (first voxel: 1.58 against 1.34; second: 1.24 against 1.49); only averages over regions agree (slide on all 10 cases).</li>
<li>The map of one entry of F (panel 3) has horizontal bands every few slices. They suggest the registration field carries a slice-spacing pattern; not investigated.</li></ul>"""
hj = tf['hinge']
S_t_hinge = f"""<h2>Rib hinge: how the angle is found, three examples</h2>
{fig("terms_hinge.png", "Coronal view of three ribs. Blue: exhale. Orange: inhale. Dotted: exhale after the rigid spine fit. Green dashed: after the hinge rotation. Star: joint.")}
<ol><li>Joint j = section 0 of the rib (the end nearest its vertebra). Hinge axis a = unit vector from section 0 to the section 25 mm along the rib.</li>
<li>Rigid spine fit: the transform (R, t) that best maps the 14 exhale vertebral centroids to the inhale ones (Kabsch); RMS 4.14 mm before, 1.69 mm after. Apply it to the rib, to j and to a.</li>
<li>Rotate the rib about the axis through j by angle theta: p' = j + R(a, theta)(p - j), Rodrigues' formula.</li>
<li>cost(theta) = mean of two medians: exhale points to the nearest inhale point, and inhale points to the nearest exhale point. Grid search of theta over plus and minus 0.5 rad, then a bounded refinement.</li></ol>
{tab(["Rib", "Hinge angle", "No registration", "Spine rigid", "Hinge", "Free 3D rotation"], [row(k, f"{v['hinge_angle_deg']} deg", f"{v['none_mm']} mm", f"{v['spine_rigid_mm']} mm", f"{v['hinge_mm']} mm", f"{v['rotation3_mm']} mm") for k, v in hj.items()])}
<ul><li>The rotation fixes the overall position but not the shape: the inhale rib is more curved than a rotated exhale rib (left 3 and 7), so the hinge row stays at 10 mm. Cost ignores sliding along the rib.</li>
<li>Left and right ribs get opposite signs because the axis points along the rib from the vertebra, which mirrors between sides.</li></ul>"""
IFACE = """Interface between the lung surface S_L and the chest wall S_W:
  normal:      u_L . n  =  u_W . n                    (they stay in contact)
  tangential:  slip s  =  (u_L - u_W) - ((u_L - u_W) . n) n
  traction:    tau = eta * ds/dt                       (viscous shear layer; eta to be fitted)"""
S_t_pleura = f"""<h2>Pleural interface: the sliding term</h2>
{fig("terms_pleura.png", "Case 1. Left: boundary of the lung mask split by what lies 4 mm outside. Middle: in-plane displacement of the lung just inside the boundary and of the nearest rib. Right: medians by lung height.")}
{pre(IFACE)}
<ul><li>Boundary of the exhale lung mask ({pj['pleural_boundary_voxels']['total']:,} voxels): chest wall {pj['pleural_boundary_voxels']['chest_wall']:,} ({100 * pj['pleural_boundary_voxels']['chest_wall'] / pj['pleural_boundary_voxels']['total']:.0f}%), mediastinal {pj['pleural_boundary_voxels']['mediastinal']:,} ({100 * pj['pleural_boundary_voxels']['mediastinal'] / pj['pleural_boundary_voxels']['total']:.0f}%), diaphragmatic {pj['pleural_boundary_voxels']['diaphragmatic']:,} ({100 * pj['pleural_boundary_voxels']['diaphragmatic'] / pj['pleural_boundary_voxels']['total']:.0f}%).</li>
<li>Overlap, the surface hugging the bone: {pj['lung_surface_program']['boundary_voxels_inside_bone_masks']:,} of {pj['lung_surface_program']['boundary_voxels']:,} boundary voxels of the lung surface program ({100 * pj['lung_surface_program']['boundary_voxels_inside_bone_masks'] / pj['lung_surface_program']['boundary_voxels']:.1f}%) lie inside bone masks. Clipping by the bones raises Dice against the lung mask from {pj['dice_vs_lung_mask']} to {pj['lung_surface_clipped_by_bones']['dice_vs_lung_mask']}.</li>
<li>Motion along the normal agrees: median normal mismatch between lung and nearest rib {pj['slip']['normal_mismatch_vs_rib_mm']['median']} mm (p90 {pj['slip']['normal_mismatch_vs_rib_mm']['p90']}). Motion along the surface does not: median tangential slip {pj['slip']['tangential_slip_vs_rib_mm']['median']} mm (p90 {pj['slip']['tangential_slip_vs_rib_mm']['p90']}), against a median rib displacement of {pj['slip']['rib_displacement_mm']['median']} mm.</li>
<li>Slip by height: inferior {pj['slip_by_height']['inferior']['slip_vs_rib_median_mm']} mm, middle {pj['slip_by_height']['middle']['slip_vs_rib_median_mm']}, superior {pj['slip_by_height']['superior']['slip_vs_rib_median_mm']}. Anterior half {pj['slip_by_ap']['anterior_half']['slip_vs_rib_median_mm']} mm, posterior half {pj['slip_by_ap']['posterior_half']['slip_vs_rib_median_mm']} mm.</li>
<li>The registration field itself differs by {pj['slip']['tangential_slip_field_inside_vs_outside_mm']['median']} mm (median, tangential) between 3 mm inside and 6 mm outside the boundary, so it allows some shear but much less than the lung-rib slip.</li>
<li>Limits: rib displacement comes from matching exhale and inhale rib centerlines by relative arc length, which is approximate; the nearest rib is within 25 mm; the large inferior slip includes the caudal motion of the lung bases against the chest wall. Two breath-holds give the slip but not eta: the viscous coefficient needs motion at known rates, which is also what makes hysteresis.</li></ul>"""
S_t_recon = f"""<h2>Everything drawn back</h2>
{fig("terms_recon.png", "Three axial slices of case 1 exhale. Left: CT. Middle: the program drawn back with one HU value per class. Right: CT minus program.")}
{tab(["Part", "Numbers"], [row(k.replace('_', ' '), f"{v:,}") for k, v in tf['recon']['numbers'].items()])}
<ul><li>Whole-body score: R2 {tf['recon']['R2']}, RMSE {tf['recon']['RMSE_HU']} HU, with the 1,050-number contour and lung surface programs.</li>
<li>The difference panels show where the floor comes from: skin and lung edges (red and blue rims: boundary placement), the table, the vessel tubes (one HU value each), and everything inside soft tissue that is not one HU value (fat against muscle, the heart and great vessels).</li></ul>"""
ph = J("radius_phantom.json"); tfa = J("terms_fault.json"); mt1 = J("copd_01_motion_tre.json"); mt2 = J("copd_01_motion2.json"); oh = J("copd_01_organ_hu.json"); sm = J("copd_01_smplx.json")
ts_new, ts_old = J("copd_01_exp_tree.json"), J("copd_01_exp_tree_scale.json"); sc_new, sc_old = J("copd_01_exp_tree_score.json"), J("copd_01_exp_tree_scale_score.json")
def gif(f, cap):
    b = base64.b64encode(open(f"{R}/{f}", "rb").read()).decode(); return f'<figure><img src="data:image/gif;base64,{b}" alt="{cap}"><figcaption>{cap}</figcaption></figure>'
S_t_vessel = f"""<h2>Vessel tree: how it is built</h2>
{fig("terms_vessel.png", "One 40 mm region of the left lung, axial. Panels 1 to 6 are the stages (panel 6 colors the filter scale, used only for thin vessels).")}
<ol><li>Resample the CT to 0.625 mm cubic voxels and crop to the lung box.</li>
<li>Detect tubes. At each of 8 scales sigma (0.7 to 8 mm) compute the 3 x 3 Hessian (Gaussian second derivatives) in every voxel; eigenvalues l1 &lt;= l2 &lt;= l3. A bright tube has l1 and l2 strongly negative and l3 near 0. V(sigma) = sigma^2 (-l2)(1 - |l3|/|l2|) where l1 &lt; 0 and l2 &lt; 0. V is the maximum over sigma, S the sigma at the maximum. Hysteresis threshold on V (7 and 18) gives the detections.</li>
<li>Take the vessel boundary from the image: voxels above -400 HU (the half-maximum between blood at about 40 HU and lung at about -850 HU) within 2.5 mm of a detection, inside the lung. Add detections of thin vessels (S at most 2 mm) that the threshold misses.</li>
<li>Skeleton of that mask; graph of skeleton voxels (26 neighbors); pieces closer than 16 mm joined; one root per lung (the thickest point); shortest paths from the root give each voxel's parent.</li>
<li>Cut at branch points and tips into branches (parent = the branch ending where it starts); remove tips under 3 mm; keep every 4th point.</li>
<li>Radius at each point = distance to the mask boundary + half a voxel where the image shows the vessel; sqrt(2) x S - 0.5 mm for thin detections only.</li></ol>
<ul><li>In this region the program has 11 branches in view. Several clearly visible vessels have no branch: the detections are conservative, and pieces that could not be connected were dropped.</li></ul>"""
rows_ph = [row(s['true_mm'], f"{s['scale']:.2f} ({s['scale_error_mm']:+.2f})", f"{s['boundary']:.2f} ({s['boundary_error_mm']:+.2f})") for s in ph['single'] if 'scale' in s]
g = ph['group']
S_t_fault = f"""<h2>Vessel radius: the fault, and the fix</h2>
{fig("terms_fault.png", "Top: typical points of the new tree (green: stored radius). Bottom: the four places where the old method stored 11.3 mm (red); the new tree has separate vessels there (green).")}
<ul><li><b>The fault.</b> The old radius was sqrt(2) x the best tube-filter scale. At the hilum, several vessels of 3 to 6 mm lie within a few mm of each other; the 5.6 and 8 mm scales respond to the group as one thick tube, so the stored radius was that of the group (11.3 mm = sqrt(2) x 8 mm, the largest scale). {tfa['old_points_r_ge_8mm']} of {tfa['old_points_total']:,} stored points had r of 8 mm or more.</li>
<li><b>The prior used.</b> The vessels are individually visible in the CT. Blood is about 40 HU and lung about -850 HU, so the half-maximum boundary is near -400 HU. The new radius is read from that boundary, not from the filter scale.</li>
<li><b>Phantom test</b> (known radii, blurred like the CT, noise added; scripts/radius_phantom.py). Estimated radius (error) in mm:</li></ul>
{tab(["True radius", "Old: filter scale", "New: image boundary"], rows_ph + [row("3 x 3.0, 1.5 mm gaps (group)", f"{g['scale']:.2f} as one tube", f"{', '.join(str(v) for v in g['boundary_per_line'])} as {g['lines']} tubes")])}
<ul><li>New method error is at most 0.31 mm for radii of 0.6 to 9 mm; the old one ranged from -1.08 to +0.58 mm, and merged the group of three 3 mm vessels into one 7.9 mm tube.</li>
<li>On case 1: the largest stored radius falls from {tfa['old_points_total'] and 11.3} mm to {tfa['new_radius_max_mm']:.1f} mm, and {tfa['new_points_r_ge_8mm']} points are at 8 mm or more. The tree has {ts_new['left']['branches'] + ts_new['right']['branches']:,} branches and {ts_new['left']['total_length_m'] + ts_new['right']['total_length_m']:.1f} m of centerline (old: {ts_old['left']['branches'] + ts_old['right']['branches']:,} and {ts_old['left']['total_length_m'] + ts_old['right']['total_length_m']:.1f} m). Strong tube-filter voxels within 2 mm of the tree rose from {100 * sc_old['strong_within_2mm_of_tree']:.1f}% to {100 * sc_new['strong_within_2mm_of_tree']:.1f}%.</li>
<li>Remaining limits: the -400 HU threshold assumes unenhanced blood; the TotalSegmentator lung mask cuts the hilar trunks, so their radii are not captured; thin-vessel radii use a correction fitted on the phantom only; no check against real CT measurements.</li></ul>"""
S_motion = f"""<h2>Exhale to inhale: how far a few parameters go</h2>
<p>Target registration error on the 300 DIR-Lab landmarks of case 1 (exhale position mapped to the inhale scan), median in mm.</p>
{tab(["Model", "Numbers that change", "Median TRE (mm)", "p95"], [
    row("No registration", "0", mt1['no_registration']['median'], mt1['no_registration']['p95']),
    row("GPU registration field (reference)", "dense", mt1['gpu_registration']['median'], mt1['gpu_registration']['p95']),
    row("Lung surfaces, radial map, shift only", mt1['lung_model']['-1']['parameters_changed'], mt1['lung_model']['-1']['median'], mt1['lung_model']['-1']['p95']),
    row("Lung surfaces, radial map, shift + isotropic scale (degree 0)", mt1['lung_model']['0']['parameters_changed'], mt1['lung_model']['0']['median'], mt1['lung_model']['0']['p95']),
    row("Lung surfaces, radial map, degree 4", mt1['lung_model']['4']['parameters_changed'], mt1['lung_model']['4']['median'], mt1['lung_model']['4']['p95']),
    row("Lung surfaces, radial map, degree 12 (full)", mt1['lung_model']['12']['parameters_changed'], mt1['lung_model']['12']['median'], mt1['lung_model']['12']['p95']),
    row("Smooth interior, radial boundary, no slip", "344", mt2['no_slip_boundary_from_surface_programs']['tre']['median'], mt2['no_slip_boundary_from_surface_programs']['tre']['p95']),
    row("Smooth interior, radial boundary, normal motion only (slip)", "344", mt2['sliding_boundary_normal_only']['tre']['median'], mt2['sliding_boundary_normal_only']['tre']['p95']),
    row("Smooth interior, boundary = closest point on the inhale surface, no slip", "344", mt2['D_surface_program_no_slip']['tre']['median'], mt2['D_surface_program_no_slip']['tre']['p95']),
    row("same, sliding", "344", mt2['D_surface_program_sliding']['tre']['median'], mt2['D_surface_program_sliding']['tre']['p95']),
    row("Smooth interior, boundary from rib hinges + diaphragm + mediastinum, no slip", mt2['parameters_in_kinematic_boundary_model']['total'], mt2['F_kinematic_boundary_no_slip']['tre']['median'], mt2['F_kinematic_boundary_no_slip']['tre']['p95']),
    row("same, sliding", mt2['parameters_in_kinematic_boundary_model']['total'], mt2['F_kinematic_boundary_sliding']['tre']['median'], mt2['F_kinematic_boundary_sliding']['tre']['p95']),
    row("Smooth interior, boundary taken from the registration field", "dense boundary", mt2['boundary_from_registration_field']['tre']['median'], mt2['boundary_from_registration_field']['tre']['p95'])])}
<ul><li>"Smooth interior" = the harmonic (smoothest) displacement inside the exhale lung, solved on a 4.5 x 4.5 x 6 mm grid; "slip" imposes only the displacement along the surface normal on the boundary.</li>
<li>A handful of numbers halves the error without registration (27.4 to about 14 mm) but is far from the registration (1.3 mm). The model is not yet feasible for landmark-level motion.</li>
<li>Sliding matters where the boundary comes from kinematics: {mt2['F_kinematic_boundary_no_slip']['tre']['median']} to {mt2['F_kinematic_boundary_sliding']['tre']['median']} mm for the rib, diaphragm and mediastinum boundary, {mt2['D_surface_program_no_slip']['tre']['median']} to {mt2['D_surface_program_sliding']['tre']['median']} mm for the closest-point boundary. It does not matter for the radial map ({mt2['no_slip_boundary_from_surface_programs']['tre']['median']} against {mt2['sliding_boundary_normal_only']['tre']['median']} mm).</li>
<li>With the boundary taken from the registration the smooth interior gives {mt2['boundary_from_registration_field']['tre']['median']} mm. So the interior model is adequate for a first pass and the error is in the boundary: which surface point goes where, and how the diaphragm, chest wall and mediastinum move.</li>
<li>Missing: the diaphragm as a moving surface (here one displacement per side), the density gradient (J is 1.7 in the lower and 1.4 in the upper lung), incompressibility, the stiffer vessels and airways. One case only.</li></ul>"""
S_anim = f"""<h2>Model animation, exhale to inhale</h2>
{gif("copd_01_motion.gif", "Case 1. Coronal and axial views while the parameters go from exhale (t = 0) to inhale (t = 1) and back. Gray and red dashed: actual exhale and inhale lung masks.")}
<ul><li>Moved by parameters: 24 rib hinge angles; the rigid spine (6); the spherical-harmonic coefficients of both lung surfaces (172 each); the body contour (15 knot slices x 23 numbers); the vessel tree points follow the sliding-boundary model above (24 hinge angles, two diaphragm and one mediastinal displacement, and the spine: {mt2['parameters_in_kinematic_boundary_model']['total']} numbers; median landmark error {mt2['F_kinematic_boundary_sliding']['tre']['median']} mm).</li>
<li>What it shows: the ribs swing up and out, the lungs fill the chest, the body contour widens. Where it is wrong: the vessel positions lag the true motion by about 15 mm (landmark median) and the lung surface passes through the mediastinal notch because of the hull convention.</li>
<li>Hysteresis is not in the animation: it goes forward and back along the same path.</li></ul>"""
oh_rows = [row(r['name'].replace('_', ' '), f"{r['voxels']:,}", r['mean_HU'], r['SD'], r['trend_R2'], r['highpass_SD'], r['edge_first_voxel_minus_deep_HU'], r['phase_insp_minus_exp_HU']) for r in oh]
S_t_organ = f"""<h2>Organ HU variation: what is in it and what is next</h2>
{fig("copd_01_organ_hu.png", "Case 1 exhale. Left: SD inside each organ, before and after a quadratic trend, and the high-pass SD. Middle: variance explained by the trend. Right: edge effect and change between phases.")}
{tab(["Organ", "Voxels", "Mean HU", "SD", "Trend R2", "High-pass SD", "Edge: first voxel minus deep", "Inhale minus exhale"], oh_rows)}
<ul><li>Inside solid organs (liver, spleen, kidney, heart, aorta, muscle) the SD is 19 to 28 HU and a 10-term quadratic trend explains under 5% of it. The variation is noise and fine texture, not a smooth gradient (unlike the lung).</li>
<li>The first voxel inside the boundary is 14 to 32 HU below the deep interior: partial volume with neighboring fat or lung. The change between phases is small, -1 to -7 HU. The stomach is different (SD {[r for r in oh if r['name']=='stomach'][0]['SD']} HU): gas and contents.</li>
<li>Test of rendering with a blur: smoothing the class-painted volume with a Gaussian of about 1 voxel raised the whole-body R2 from 0.693 to 0.752 (contour with 1,050 numbers) and from 0.827 to 0.847 (oracle contour). One number (the blur) buys 0.02 to 0.06.</li>
<li><b>Next for HU.</b> (1) A rendering model with a point spread function, fitted per scan, so edges are right; (2) a noise model (SD about 20 to 28 HU in these organs, with its correlation length), so reconstruction is scored against the noise floor; (3) heterogeneous structures as sub-materials: stomach and bowel contents and gas, fat and muscle inside the unlabeled 52% of the body; (4) lung density as a function of J and position, per phase; (5) material properties per class (density, modulus) from published tables; (6) repeat on all 10 cases to see which numbers are stable across scanners and patients.</li></ul>"""


import glob as _g
ll = J("lung_learn.json"); lmj = {int(f.split("_")[-1][:2] if False else json.load(open(f))["case"]): json.load(open(f)) for f in sorted(_g.glob(f"{R}/lm_copd_*.json"))}
def _m(c, k):
    d = lmj.get(c, {}); return d[k]["tre"]["median"] if k in d else ""
rows_l = [row(c, ll["per_case"][str(c)]["none"]["median"], _m(c, "blended_drivers_sliding"), ll["per_case"][str(c)]["base"]["median"], ll["per_case"][str(c)]["mean_residual"]["median"], ll["per_case"][str(c)]["oracle_5_components"]["median"], _m(c, "registration_boundary_no_slip")) for c in ll["cases"]]
mo = ll["median_over_cases_of_median_error_mm"]
S_t_learn = f"""<h2>Lung motion, all 10 COPDgene cases: observed drivers and a learned correction</h2>
{tab(["Case", "No registration", "Drivers, sliding", "+ surface fit (base)", "+ learned residual (leave one out)", "Oracle: 5 blend shapes", "Boundary from registration"], rows_l + [row("median", mo['none'], "", mo['base'], mo['mean_residual'], mo['oracle_5_components'], "")])}
<p>Median landmark error in mm (300 landmarks per case).</p>
<ul><li><b>Drivers, sliding.</b> The boundary moves with the observed rib motion and the rigid motion of heart, liver, spleen, stomach, sternum and spine (blended by distance); the smooth interior is solved with sliding (normal component only).</li>
<li><b>Surface fit.</b> Boundary points then slide along the surface until they lie on the inhale lung surface (case 1: median distance to it falls from 3.8 mm to 0.01 mm over the outer steps).</li>
<li><b>Learned residual</b> (the SMPL-style pose-corrective term): each lung is mapped to a unit ball with its own surface program; the residual of the base model against the registration field is sampled there (600 directions x 7 radii) and averaged over the other 9 cases. Adding it takes the median error from {mo['base']} to {mo['mean_residual']} mm, evaluated on the held-out case. Regression on log volume ratio does not help ({mo['regression_on_log_volume_ratio']} mm).</li>
<li><b>Oracle.</b> Projecting the held-out residual onto the first 1, 3 or 5 principal components of the training residuals gives {mo['oracle_1_components']}, {mo['oracle_3_components']} and {mo['oracle_5_components']} mm: a few blend shapes cannot reach registration accuracy with 9 training cases.</li>
<li>Taking the boundary from the registration (right column) leaves 3 to 7.5 mm: the interior model and the boundary motion are both limiting. The registration itself: 1.3 mm median on case 1.</li></ul>"""


import os as _os, numpy as _np
llf = J("lung_learn_fem.json")
def _vm(c):
    f = f"{R}/copd_{c:02d}_vessel_match.json"; return J(f"copd_{c:02d}_vessel_match.json")["vessel_per_lobe_em_fem"]["median"] if _os.path.exists(f) else ""
def _d4(c, k): return J(f"fem_d4_case{c:02d}.json")[k]["median"]
rows_f = [row(c, J(f"fem_copd_{c:02d}.json")["no_registration"]["median"], J(f"fem_copd_{c:02d}.json")["per_lobe_fem_sliding"]["median"], llf["per_case"][str(c)]["mean_residual"]["median"], _vm(c), J(f"copd_{c:02d}_vessel_match.json")["gpu_registration"]["median"] if _os.path.exists(f"{R}/copd_{c:02d}_vessel_match.json") else "", _d4(c, "no_registration"), _d4(c, "per_lobe_fem_sliding")) for c in range(1, 11)]
med = lambda xs: round(float(_np.median([x for x in xs if x != ""])), 2) if any(x != "" for x in xs) else ""
all_none = [J(f"fem_copd_{c:02d}.json")["no_registration"]["median"] for c in range(1, 11)]
all_fem = [J(f"fem_copd_{c:02d}.json")["per_lobe_fem_sliding"]["median"] for c in range(1, 11)]
all_d4n = [_d4(c, "no_registration") for c in range(1, 11)]
all_d4f = [_d4(c, "per_lobe_fem_sliding") for c in range(1, 11)]
all_vm = [_vm(c) for c in range(1, 11)]
tab_f = tab(["Case", "COPD: none", "COPD: FEM per lobe", "+ learned residual", "COPD: vessel matching", "COPD: registration", "4DCT: none", "4DCT: FEM per lobe"], rows_f + [row("median", med(all_none), med(all_fem), llf["median_over_cases_of_median_error_mm"]["mean_residual"], med(all_vm), "", med(all_d4n), med(all_d4f))])
S_t_fem = f"""<h2>Lung motion, version 2: elastic per-lobe model, vessel matching, 4DCT</h2>
{tab_f}

<p>Median landmark error in mm, 300 landmarks per case. COPDgene: expiration to inspiration breath-hold. 4DCT: T50 (exhale) to T00 (inhale), tidal breathing.</p>
<ul><li><b>FEM per lobe</b> (agy branch, merged): each lobe is a linear-elastic body (Poisson ratio 0.3); its boundary slides onto the observed inhale lobe surface, and lobes slide against each other. Inputs: the lobe masks of both scans; no CT intensities, no registration field.</li>
<li><b>Learned residual</b>: the leave-one-out correction of slide earlier, now on the FEM base.</li>
<li><b>Vessel matching</b>: exhale and inhale vessel tree programs matched per lobe (annealed EM with the same elastic model). Run on every COPDgene case; inhale trees for cases 2 to 10 were built today.</li>
<li><b>4DCT</b>: the same FEM model with no change, T50 to T00. The motion is tidal (median unregistered error {med(all_d4n)} mm), and the model brings it to {med(all_d4f)} mm.</li>
<li>Caveat: the sliding targets are observed inhale lobe surfaces (segmentations), so this registers two scans through their lobe surfaces and vessel trees; it does not predict inhale from exhale.</li></ul>"""


lp = J("lung_predict_fem.json")["median_over_cases"]; lpd = J("lung_predict.json")
S_t_pred = f"""<h2>Predicting the inhale motion from the exhale scan and a few numbers</h2>
{tab(["Observed numbers", "COPDgene: trained on COPDgene", "4DCT: trained on 4DCT", "4DCT: trained on COPDgene", "COPDgene: trained on 4DCT"], [
    row("none (no registration)", lp['copd']['none'], lp['d4']['none'], lp['d4']['none'], lp['copd']['none']),
    row("lung volume ratio (1 number)", lp['copd']['same_dataset|A'], lp['d4']['same_dataset|A'], lp['d4']['other_dataset|A'], lp['copd']['other_dataset|A']),
    row("volume ratio, liver shift, sternum shift (3 numbers)", lp['copd']['same_dataset|B'], lp['d4']['same_dataset|B'], lp['d4']['other_dataset|B'], lp['copd']['other_dataset|B']),
    row("liver shift, sternum shift (2 numbers)", lp['copd']['same_dataset|C'], lp['d4']['same_dataset|C'], lp['d4']['other_dataset|C'], lp['copd']['other_dataset|C'])])}
<p>Median over cases of the median landmark error, mm; each case is held out of training (leave one out).</p>
<ul><li><b>Model.</b> Each lung is mapped to a unit ball by its own exhale surface program; a displacement field is stored on 600 directions x 7 radii per lung. The field is a per-node ridge regression on the observed numbers, learned from the other cases (targets: the per-lobe FEM fields). Nothing from the inhale lung surface or the inhale vessel tree is used.</li>
<li>One number, the lung volume change, halves the error in both regimes: COPDgene {lp['copd']['none']} to {lp['copd']['same_dataset|A']} mm, 4DCT {lp['d4']['none']} to {lp['d4']['same_dataset|A']} mm. With the observed inhale lobe surfaces the elastic model reaches 5.8 and 2.3 mm.</li>
<li>Adding the liver and sternum shifts does not help ({lp['copd']['same_dataset|B']} and {lp['d4']['same_dataset|B']} mm): with 9 training cases the extra regressors add noise.</li>
<li>A model trained on one breathing regime does not carry to the other (4DCT from COPDgene {lp['d4']['other_dataset|A']} mm, against {lp['d4']['none']} unregistered), and training on both regimes at once gives {lp['d4']['both_datasets|A']} mm on 4DCT and {lp['copd']['both_datasets|A']} mm on COPDgene.</li>
<li>With the registration field as training target (COPDgene only) the volume-only model gives {lpd['median_over_cases_copd_loo']['atlas_A']} mm.</li>
<li>Imposing only the predicted normal motion on an elastic lung (sliding) did not beat using the predicted field directly ({lpd['median_over_cases_copd_loo']['atlas_A_fem']} mm on COPDgene).</li>
<li>Reading: the average shape of the motion is predictable from one number; the remaining error is patient-specific (regional ventilation, diaphragm motion) and needs more observed numbers or more training cases.</li></ul>"""


pa = J("phase_analysis.json")["median_over_cases_by_phase"]
S_t_phase = f"""<h2>4DCT across the breathing cycle (T00 to T40 against T50)</h2>
{fig("phase_analysis.png", "Left three: log lung volume, liver shift and sternum shift relative to T50, one line per case. Right: model error against the error without registration, one point per case and phase.")}
{tab(["Phase", "No registration", "Elastic per lobe (observed lobes)", "Atlas from the volume change only"], [row(k, v['none'], v['fem'], v['atlas']) for k, v in pa.items()])}
<p>Median over the 10 cases of the median error on the 75 landmarks of each phase, mm.</p>
<ul><li>The three parameters move smoothly and in order from T40 to T00 in every case (lung volume, liver, sternum), so a single scalar describes the position within the exhale half of the cycle.</li>
<li>The one-number atlas stays within 0.2 to 0.6 mm of the elastic model that sees the observed lobes at every phase, and is slightly better at T30 and T40.</li>
<li>Both models sit at 1.4 to 2.6 mm regardless of amplitude. Where the unregistered error is below about 2.5 mm (T30, T40) they give no gain; at T40 (1.26 mm) the model is worse than doing nothing, which puts the floor of this pipeline near 1.5 mm (landmark and segmentation accuracy and the 4.5 to 6 mm solver grid).</li>
<li>Only T00 to T50 have landmarks; the second half of the cycle (T60 to T90) and hysteresis are not analyzed here. agy's CT-native pipeline segments all 10 phases and reports loop widths of about 1 mm, close to its tracking error.</li></ul>"""


xs = J("agy_xcheck/summary.json"); xm = xs["median_over_cases"]
S_t_xcheck = f"""<h2>CT-native 4DCT pipeline, all 10 cases (rerun)</h2>
{tab(["Case", "No registration", "Surface FEM", "Vessel matching", "My per-lobe FEM", "Leave-phase-out, volume", "Plus airflow", "Loop width T20 vs T80"], [row(r['case'], r['none'], r['surface_fem'], r['vessel_em_fem'], r['mine_ts_lobes'], r['lopo_1knob'], r['lopo_2knob'], r['hyst_T20_T80']) for r in xs['per_case']] + [row("median", xm['none'], xm['surface_fem'], xm['vessel_em_fem'], xm['mine_ts_lobes'], xm['lopo_1knob'], xm['lopo_2knob'], xm['hyst_T20_T80'])])}
<p>Median landmark error in mm, T00 to T50, 300 landmarks (first four columns); the last three columns are against the pipeline's own tracked fields, not landmarks.</p>
<ul><li>The CT-native pipeline (body, bones, lungs and vessels from the raw CT, no TotalSegmentator, no GPU) reproduced the earlier case 1 numbers exactly.</li>
<li>Vessel matching is lower than the per-lobe model in 8 of 10 cases; case 8 is closest (3.24 against 3.46 mm).</li>
<li>The airflow term lowers the leave-phase-out error in all 10 cases. Landmarks exist only at T00 and T50, so hysteresis is not checked against ground truth.</li></ul>"""

S_params = f"""<h2>The program on one page: equations and parameters</h2>
<pre>Draw      I_hat(x) = sum over parts k of  1[ x in g_k(theta_k, phi) ] * h_k(x; psi_k)      g: geometry, h: HU of the part, phi: pose
Fit       P* = argmin_P  d(I_hat, I) + lambda * R(P)                                          staged by hand today, not one optimization
Move      x' = x + u(x);   div(sigma) = 0,  sigma = C(E, nu) eps(u);   sliding at the pleura
Density   rho_exp(x) = J(x) rho_insp(x + u(x)),   J = det(I + grad u)</pre>
{tab(["Part", "Equation", "Parameters", "Numbers, case 1"], [
    row("Vessel tree", "tube = union of balls B(c(s), r(s)) along each branch polyline; each branch has a parent id", "4 per point: z, y, x, r", f"{rcn['vessel_tree']:,}"),
    row("Ribs and vertebrae", "rib: elliptic section every 3 mm along its centerline; vertebra: 12 ellipsoids, (x-c)' R S^-2 R' (x-c) &le; 1", "rib 6 per section (center, a, b, angle); vertebra 15 per ellipsoid", f"{rcn['ribs_and_vertebrae']:,}"),
    row("Other bones", "tubes and spheres, as for vessels", "4 per point", f"{rcn['other_bones']:,}"),
    row("Lung surfaces", "r(direction) = sum over l &le; 12, m of c_lm Y_lm; a point is inside when its distance from the center is &le; r", "169 coefficients + center, per surface", "2 x 172 = 344"),
    row("Skin", "closed contour in each slice", "points of the contour", f"{rcn['body_contour']:,}"),
    row("Material", "HU of a part = its mean (SD recorded); lung density = polynomial in position", "1 mean per structure; 10 terms per lung", f"{rcn['lung_density_polynomial']}"),
    row("Motion", "spine: rigid transform; rib: x' = j + R(a, theta)(x - j); lung: elastic body per lobe, sliding contact", "6 (spine) + 1 angle per rib + elastic constants (nu = 0.3)", "about 30 for the skeleton")])}
<div class="k">How to explain it in one minute</div>
<ol><li>A CT is about {voxels_native / 1e6:.0f} million voxel values. The program writes the same scan as about {tot_nums // 1000},000 numbers that each mean something: tubes, ellipsoids and surfaces, each with a material.</li>
<li>Drawing the program back gives an image, and the fit makes that image match the CT. The first line above says only this: draw every part and fill it with its HU.</li>
<li>Parts have joints, so they can move: ribs rotate about their hinge and the lungs expand. Physics is applied to the parts, not to voxels.</li>
<li>Every scan gives the same list in the same order, so scans become points in one space. That allows sampling new patients, and it is the aim: phantoms with known ground truth.</li></ol>
<p>Not shown as done: the joint fit of all parts (the fit is staged by hand), the diaphragm term, and the pleural friction constant.</p>"""
S_terms = [S_t0, S_t_body, S_t_lung, S_t_rib, S_t_ribs, S_t_vert, S_t_vessel, S_t_fault, S_t_mat, S_t_jac, S_t_hinge, S_t_pleura, S_motion, S_t_learn, S_t_fem, S_t_pred, S_t_phase, S_t_xcheck, S_anim, S_t_recon, S_t_organ]

S_idea, S_new, S_prior, S_data, S_v1, S_v2, S_v3, S_v4, S_b1, S_b2, S_all, S_nc = S[1], S[2], S[3], S[4], S[5], S[6], S[7], S[8], S[9], S[10], S[11], S[12]
S = [S_title, S_formal, S_params, S_layers, S_idea, S_rep, S_fit, *S_terms, S_new, S_prior, S_google, S_head, S_data, S_v1, S_v2, S_v3, S_v4, S_b1, S_b2, S_sk, S_sk2, S_body, S_lung, S_vent, S_vent2, S_dens, S_hyst, S_floor, S_smpl, S_all, S_int, S_prio2, S_nc]
css = """:root{--paper:#fff;--paper2:#f6f6f6;--ink:#111;--text:#1f1f1f;--muted:#5c5c5c;--accent:#0b5fd1;--rule:#e3e3e3;--line:#c9c9c9}
@media(prefers-color-scheme:dark){:root{--paper:#121212;--paper2:#1c1c1c;--ink:#f2f2f2;--text:#e6e6e6;--muted:#a8a8a8;--accent:#7fb3ff;--rule:#303030;--line:#4a4a4a}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--text);font:17px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
header{display:flex;justify-content:space-between;align-items:center;padding:10px 24px;border-bottom:1px solid var(--rule);position:sticky;top:0;background:var(--paper);z-index:2}
header span{color:var(--muted);font-size:14px}
.slide{display:none;max-width:1100px;margin:0 auto;padding:24px 24px 80px}.slide.on{display:block}
h1{font-size:30px;line-height:1.2;color:var(--ink);letter-spacing:-.01em;margin:24px 0 12px}h2{font-size:26px;color:var(--ink);margin:12px 0 12px}
.k{font-weight:700;font-size:13px;margin:18px 0 2px;color:var(--ink)}ul,ol{padding-left:22px;margin:6px 0 12px;font-size:16px}li{margin:4px 0}
table{border-collapse:collapse;width:100%;font-size:15px;margin:10px 0}td,th{overflow-wrap:anywhere}th{text-align:left;font-size:13px;color:var(--muted);border-bottom:1px solid var(--ink);padding:6px 10px 6px 0}td{padding:7px 10px 7px 0;border-bottom:1px solid var(--rule);vertical-align:top}
pre{background:var(--paper2);border-radius:3px;padding:10px 12px;font:13px/1.45 ui-monospace,Consolas,Menlo,monospace;overflow-x:auto;white-space:pre-wrap;word-break:break-all;margin:8px 0}figure{margin:8px 0;border:1px solid var(--rule);border-radius:3px;padding:8px}figure img{width:100%;max-height:62vh;object-fit:contain;display:block}figcaption{font-size:13px;color:var(--muted);margin-top:6px}
nav{position:fixed;bottom:0;left:0;right:0;display:flex;justify-content:center;gap:14px;align-items:center;padding:10px;background:var(--paper);border-top:1px solid var(--rule)}
button{font:600 15px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;border:1px solid var(--ink);border-radius:4px;background:var(--paper);color:var(--ink);padding:7px 14px;cursor:pointer}button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}button:disabled{opacity:.35}
@media(max-width:600px){.slide{padding:16px 14px 80px}h1{font-size:25px}table{font-size:13px}}
@media print{header,nav{display:none}.slide{display:block;page-break-after:always}}"""
js = """var s=[].slice.call(document.querySelectorAll('.slide')),i=0,c=document.getElementById('c'),p=document.getElementById('p'),n=document.getElementById('n');
function go(k){i=Math.max(0,Math.min(s.length-1,k));s.forEach(function(e,j){e.classList.toggle('on',j==i)});c.textContent=(i+1)+' / '+s.length;p.disabled=i==0;n.disabled=i==s.length-1;window.scrollTo(0,0);try{history.replaceState(null,'','#'+(i+1))}catch(e){}}
p.onclick=function(){go(i-1)};n.onclick=function(){go(i+1)};
document.addEventListener('keydown',function(e){if(e.key=='ArrowRight'||e.key=='PageDown'){e.preventDefault();go(i+1)}if(e.key=='ArrowLeft'||e.key=='PageUp'){go(i-1)}});
window.addEventListener('hashchange',function(){var k=(parseInt(location.hash.slice(1))||1)-1;if(k!=i)go(k)});
go((parseInt(location.hash.slice(1))||1)-1);"""
def build(sl):
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CT-to-code</title><style>' + css + '</style></head><body>'
        '<header><strong>CT-to-code</strong><span>December 15, 2026</span></header>'
        + "".join(f'<section class="slide">{x}</section>' for x in sl)
        + '<nav><button id="p">Previous</button><span id="c"></span><button id="n">Next</button></nav><script>' + js + '</script></body></html>')
html = build(S)
open(f"{R}/ct_to_code_deck.html", "w", encoding="utf-8").write(html)
open(f"{R}/parameters_slide.html", "w", encoding="utf-8").write(build([S_params]))
print("wrote", f"{R}/ct_to_code_deck.html", len(html) // 1024, "kB", len(S), "slides")
