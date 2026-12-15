"""Density against local expansion J, all cases, with leave-one-case-out tests.

Usage: python scripts/density_model.py out_prefix        (reads results/copd_NN_ventilation_samples.npz and .json)
Samples are smoothed parenchyma densities rho = (1000 + HU) / 1000 at exhale (rho_e) and at the corresponding inhale point (rho_w), and J from the registration field.
y = log(rho_w / rho_e). Mass conservation predicts y = -log J.
  M0: no change (y = 0)        M1: mass conservation (y = -log J)
  M2: y = a + b log J, fitted on the case itself
  M3: M2 with (a, b) fitted on the other nine cases (leave one case out)
  M4: y = a + b log J + c z', z' = relative height in the lung (0 inferior, 1 superior), fitted on the other nine cases
Errors are RMSE of predicted inhale HU against the smoothed inhale HU, over sampled parenchyma voxels.
"""
import sys, json, glob, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = sys.argv[1]; R = "results"; cases = []
for i in range(1, 11):
    f = f"{R}/copd_{i:02d}_ventilation_samples.npz"
    try: d = np.load(f); j = json.load(open(f"{R}/copd_{i:02d}_ventilation.json"))
    except Exception: continue
    z = d["z"].astype(float); zr = (z - z.min()) / max(z.max() - z.min(), 1)
    cases.append(dict(case=i, re=d["rho_e"], rw=d["rho_w"], J=d["J"], z=zr, info=j))
X = lambda c: np.log(c["J"]); Y = lambda c: np.log(c["rw"] / c["re"])
hu = lambda rho: 1000 * rho - 1000
rmse = lambda c, ypred: float(np.sqrt(((hu(c["re"] * np.exp(ypred)) - hu(c["rw"])) ** 2).mean()))
def lstsq(cs, cols):
    A = np.concatenate([np.stack([f(c) for f in cols], 1) for c in cs]); y = np.concatenate([Y(c) for c in cs]); return np.linalg.lstsq(A, y, rcond=None)[0]
c1 = [lambda c: np.ones(len(c["J"])), X]; c2 = c1 + [lambda c: c["z"]]
rows = []
for c in cases:
    oth = [o for o in cases if o is not c]; own = lstsq([c], c1); g = lstsq(oth, c1); g4 = lstsq(oth, c2)
    y_true = Y(c); r2 = 1 - ((y_true - (own[0] + own[1] * X(c))) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()
    rows.append(dict(case=c["case"], voxels=int(len(c["J"])), volume_ratio=round(c["info"]["volume_ratio_masks"], 3), mean_J_field=c["info"]["mean_J_parenchyma_field"], mean_J_HU=c["info"]["mean_J_parenchyma_HU"],
                     corr_J_field_vs_HU=c["info"]["corr_J_field_vs_HU_smoothed"], mass_ratio=c["info"]["mass_ratio_lung_insp_over_exp"],
                     slope_b_own=round(float(own[1]), 3), intercept_a_own=round(float(own[0]), 3), R2_log_own=round(float(r2), 3),
                     rmse_HU=dict(M0=round(rmse(c, 0 * y_true), 1), M1=round(rmse(c, -X(c)), 1), M2=round(rmse(c, own[0] + own[1] * X(c)), 1), M3=round(rmse(c, g[0] + g[1] * X(c)), 1),
                                  M4=round(rmse(c, g4[0] + g4[1] * X(c) + g4[2] * c["z"]), 1))))
allfit = lstsq(cases, c1); allfit4 = lstsq(cases, c2)
res = dict(cases=len(cases), pooled_fit=dict(a=round(float(allfit[0]), 3), b=round(float(allfit[1]), 3)), pooled_fit_with_height=dict(a=round(float(allfit4[0]), 3), b=round(float(allfit4[1]), 3), c_height=round(float(allfit4[2]), 3)),
           median_rmse_HU={k: round(float(np.median([r["rmse_HU"][k] for r in rows])), 1) for k in ("M0", "M1", "M2", "M3", "M4")}, per_case=rows)
print(json.dumps({k: v for k, v in res.items() if k != "per_case"}, indent=1))
for r in rows: print(r["case"], "vol", r["volume_ratio"], "J field/HU", r["mean_J_field"], r["mean_J_HU"], "mass", r["mass_ratio"], "b", r["slope_b_own"], "a", r["intercept_a_own"], "R2", r["R2_log_own"], r["rmse_HU"])
json.dump(res, open(out + ".json", "w"), indent=1)
fig, ax = plt.subplots(1, 3, figsize=(17, 5)); rs = np.random.RandomState(0)
xs = np.concatenate([X(c)[rs.choice(len(c["J"]), min(4000, len(c["J"])), replace=False)] for c in cases]); ys = np.concatenate([Y(c)[rs.choice(len(c["J"]), min(4000, len(c["J"])), replace=False)] for c in cases])
ax[0].hexbin(xs, ys, gridsize=70, bins="log", cmap="gray_r", extent=(-0.3, 1.2, -1.2, 0.3)); t = np.linspace(-0.3, 1.2, 10); ax[0].plot(t, -t, "r-", label="mass conservation (slope -1)"); ax[0].plot(t, allfit[0] + allfit[1] * t, "b--", label=f"pooled fit, slope {allfit[1]:.2f}")
ax[0].set_xlabel("log J (registration field)"); ax[0].set_ylabel("log(rho inhale / rho exhale)"); ax[0].legend(fontsize=8); ax[0].set_title("All cases, sampled parenchyma voxels")
w = 0.2; x = np.arange(len(rows)); lab = [str(r["case"]) for r in rows]
for k, key in enumerate(("M0", "M1", "M3", "M4")): ax[1].bar(x + (k - 1.5) * w, [r["rmse_HU"][key] for r in rows], w, label={"M0": "no change", "M1": "mass conservation", "M3": "fit on other cases", "M4": "+ height"}[key])
ax[1].set_xticks(x); ax[1].set_xticklabels(lab); ax[1].set_xlabel("case"); ax[1].set_ylabel("RMSE of predicted inhale HU (smoothed)"); ax[1].legend(fontsize=8); ax[1].set_title("Predicting inhale density from exhale density and J")
ax[2].bar(x - 0.2, [r["mean_J_field"] for r in rows], 0.4, label="field"); ax[2].bar(x + 0.2, [r["mean_J_HU"] for r in rows], 0.4, label="CT density"); ax[2].set_ylim(1, None)
ax[2].set_xticks(x); ax[2].set_xticklabels(lab); ax[2].set_xlabel("case"); ax[2].set_ylabel("mean J, parenchyma"); ax[2].legend(); ax[2].set_title("Mean J by two estimates")
fig.tight_layout(); fig.savefig(out + ".png", dpi=75); print("wrote", out)
