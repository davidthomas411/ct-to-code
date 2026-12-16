"""Summarize fem_base.py + physical_check.py runs with different tags: python scripts/summ_sweep.py TAG:label [TAG:label ...]   ('' is the baseline tag)"""
import sys, json, numpy as np
print(f"{'run':16s} {'landmark mm':>11s} {'%J<=0 med':>9s} {'|J-VR|':>7s} {'dens elastic':>12s} {'uniform':>8s} {'registr':>8s} {'corr J':>7s} {'beats uniform':>13s}")
for a in sys.argv[1:]:
    tag, label = a.split(":", 1); lm = [json.load(open(f"results/fem_copd_{c:02d}{tag}.json"))["per_lobe_fem_sliding"]["median"] for c in range(1, 11)]
    pc = json.load(open(f"results/physical_check{tag}.json")); m = pc["median_over_cases"]; per = pc["per_case"]; ed = m["density_median_abs_error_HU"]
    beat = sum(per[str(c)]["density_median_abs_error_HU"]["mass_conservation_J_elastic"] < per[str(c)]["density_median_abs_error_HU"]["mass_conservation_uniform_J_volume_ratio"] for c in range(1, 11))
    print(f"{label:16s} {np.median(lm):11.2f} {m['elastic']['percent_J_le_0']:9.3f} {m['elastic']['abs_error_mean_J_minus_volume_ratio']:7.3f} {ed['mass_conservation_J_elastic']:12.1f} {ed['mass_conservation_uniform_J_volume_ratio']:8.1f} {ed['mass_conservation_J_registration']:8.1f} {m['corr_of_ventilation_J']:7.2f} {beat:>10d}/10")
