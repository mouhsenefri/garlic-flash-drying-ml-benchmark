# ============================================================================
# 05_paper_figures.py
#
# Draws the machine-learning figures of the paper from the result tables
# written by 01_ml_benchmark.py and from the deposited models, with the file
# names used in the manuscript:
#   Figure5_holdout_errors.png, Figure6_train_test_consistency.png,
#   Figure7a_R2_train_test.png, Figure7b_R2_gap.png, Figure8_radar_5models.png,
#   FigureR2_cv_mse_errorbars.png, FigureR3_loto_r2_heatmap_8T.png,
#   FigureR4_training_time.png, Figure13_energy_requirement.png,
#   graph3_<model>_R3.png and graph7_histogram_<model>_R3.png (appendix)
# Output folder: results/figures/paper/
# Also writes results/tables/residence_time_95C.csv (Section 3.6).
#
# Run from any folder:  python code/05_paper_figures.py
# ============================================================================
import os, csv
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
MOD = ROOT / "results" / "models"
OUT = ROOT / "results" / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)
DPI = 600

ho = pd.read_csv(TAB / "holdout_metrics.csv").set_index("Model")
cv = pd.read_csv(TAB / "cv_results_5fold.csv").set_index("Model")
lo = pd.read_csv(TAB / "loto_validation_results.csv")
ls = pd.read_csv(TAB / "loto_validation_summary.csv").set_index("Model")
ct = pd.read_csv(TAB / "computational_cost.csv").set_index("Model")
pr = pd.read_csv(TAB / "holdout_predictions_MR.csv")

FIVE = ["Random Forest", "Residual Network", "Gradient Boosting", "Stacking Ensemble", "Deep MLP"]
lab = {m: m.replace(" ", "\n", 1) for m in FIVE}
C_TR, C_TE = "#4ba3c3", "#b05a8a"

def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)

# ---------------------------------------------------------------- Figure 5
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(len(FIVE)); w = 0.38
for a, (met, sc, unit) in zip(ax, [("MSE", 1e-6, r"$\times10^{-6}$"), ("MAE", 1e-3, r"$\times10^{-3}$")]):
    tr = ho.loc[FIVE, f"Train_{met}"].values / sc
    te = ho.loc[FIVE, f"Test_{met}"].values / sc
    b1 = a.bar(x - w/2, tr, w, color=C_TR, edgecolor="#333", lw=0.5, label=f"Train {met}")
    b2 = a.bar(x + w/2, te, w, color=C_TE, edgecolor="#333", lw=0.5, label=f"Test {met}")
    for bars in (b1, b2):
        for b in bars:
            a.text(b.get_x() + b.get_width()/2, b.get_height()*1.04, f"{b.get_height():.2f}",
                   ha="center", va="bottom", fontsize=6)
    a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels([lab[m] for m in FIVE], fontsize=8)
    a.set_ylabel(f"{met} ({unit}) (log scale)", fontsize=8)
    a.set_title(f"{met} comparison (hold-out)", fontsize=9, fontweight="bold")
    a.legend(fontsize=7, loc="upper left"); a.grid(axis="y", alpha=0.3)
fig.tight_layout(); save(fig, "Figure5_holdout_errors.png")

# ---------------------------------------------------------------- Figure 6
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, met in zip(ax, ["MSE", "MAE"]):
    tr, te = ho.loc[FIVE, f"Train_{met}"], ho.loc[FIVE, f"Test_{met}"]
    a.scatter(tr, te, s=30, color="#2a6fbb", edgecolor="#111", zorder=3)
    for m in FIVE:
        a.annotate(m, (tr[m], te[m]), xytext=(5, 4), textcoords="offset points", fontsize=7)
    lo_, hi_ = min(tr.min(), te.min()) / 2, max(tr.max(), te.max()) * 2
    a.plot([lo_, hi_], [lo_, hi_], ls="--", color="#e07050", lw=0.8, label="Train = test")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lo_, hi_); a.set_ylim(lo_, hi_)
    from matplotlib.ticker import LogLocator, LogFormatterSciNotation, NullFormatter
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        axis.set_major_formatter(LogFormatterSciNotation(labelOnlyBase=False))
        axis.set_minor_formatter(NullFormatter())
    a.tick_params(labelsize=7)
    a.set_xlabel(f"Training {met}", fontsize=8); a.set_ylabel(f"Testing {met}", fontsize=8)
    a.set_title(f"Training vs testing {met}", fontsize=9, fontweight="bold")
    a.legend(fontsize=7, loc="lower right"); a.grid(alpha=0.3)
fig.tight_layout(); save(fig, "Figure6_train_test_consistency.png")

# ---------------------------------------------------------------- Figure 7a / 7b
fig, a = plt.subplots(figsize=(5.5, 4))
tr, te = ho.loc[FIVE, "Train_R2"].values, ho.loc[FIVE, "Test_R2"].values
b1 = a.bar(x - w/2, tr, w, color="#b05a8a", edgecolor="#333", lw=0.6, label="Train R²")
b2 = a.bar(x + w/2, te, w, color="#f0a030", edgecolor="#333", lw=0.6, label="Test R²")
for bars in (b1, b2):
    for b in bars:
        a.text(b.get_x() + b.get_width()/2, b.get_height(), f"{b.get_height():.6f}",
               ha="center", va="bottom", rotation=90, fontsize=7)
ymin = min(te.min(), tr.min()) - 0.4 * (1 - min(te.min(), tr.min()))
a.set_ylim(ymin, 1 + 0.25 * (1 - ymin)); a.ticklabel_format(axis="y", useOffset=False, style="plain"); a.set_xticks(x); a.set_xticklabels([lab[m] for m in FIVE])
a.set_ylabel("R²"); a.legend(loc="lower right"); a.grid(axis="y", alpha=0.3)
fig.tight_layout(); save(fig, "Figure7a_R2_train_test.png")

fig, a = plt.subplots(figsize=(5.5, 4))
gap = (tr - te) * 100
cols = ["#4ba3c3", "#b05a8a", "#f0a030", "#d0604a", "#80a850"]
bars = a.bar(x, gap, 0.6, color=cols, edgecolor="#333", lw=0.6)
for b in bars:
    a.text(b.get_x() + b.get_width()/2, b.get_height(), f"{b.get_height():.4f} %",
           ha="center", va="bottom", fontsize=8)
a.axhline(0, color="#333", lw=0.6)
a.set_xticks(x); a.set_xticklabels([lab[m] for m in FIVE]); a.set_ylabel("R² gap (train − test) (%)")
a.grid(axis="y", alpha=0.3)
fig.tight_layout(); save(fig, "Figure7b_R2_gap.png")

# ---------------------------------------------------------------- Figure 8 (radar)
axes_ = [("Hold-out MSE", ho.loc[FIVE, "Test_MSE"], False), ("Hold-out RMSE", ho.loc[FIVE, "Test_RMSE"], False),
         ("Hold-out MAE", ho.loc[FIVE, "Test_MAE"], False), ("Hold-out R²", ho.loc[FIVE, "Test_R2"], True),
         ("Mean LOTO R²", ls.loc[FIVE, "LOTO_R2_mean"], True)]
norm = {}
for name, v, higher in axes_:
    v = v.astype(float); r = v.max() - v.min()
    norm[name] = (v - v.min()) / r if higher else (v.max() - v) / r
ang = np.linspace(0, 2*np.pi, len(axes_), endpoint=False).tolist(); ang += ang[:1]
fig = plt.figure(figsize=(6, 6)); a = plt.subplot(111, polar=True)
a.set_theta_offset(np.pi/2); a.set_theta_direction(-1)
styles = {"Residual Network": ("#0072bd", "-"), "Stacking Ensemble": ("#d95319", "--"),
          "Gradient Boosting": ("#edb120", "-."), "Random Forest": ("#7e2f8e", ":"), "Deep MLP": ("#77ac30", "-")}
for m in FIVE:
    vals = [norm[n][m] for n, _, _ in axes_]; vals += vals[:1]
    c, s = styles[m]
    a.plot(ang, vals, ls=s, color=c, lw=2.2, marker="o", label=m); a.fill(ang, vals, color=c, alpha=0.06)
a.set_xticks(ang[:-1]); a.set_xticklabels([n for n, _, _ in axes_], fontsize=11)
a.set_ylim(0, 1.05); a.set_yticks([0.25, 0.5, 0.75, 1]); a.set_yticklabels(["0.25", "0.5", "0.75", "1"], fontsize=8)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, fontsize=10)
save(fig, "Figure8_radar_5models.png")

# ---------------------------------------------------------------- Figure R2
c2 = cv.sort_values("CV_MSE_mean")
fig, a = plt.subplots(figsize=(8, 4.2))
a.bar(range(len(c2)), c2.CV_MSE_mean, yerr=c2.CV_MSE_std, color=C_TR, edgecolor="#333", lw=0.5, capsize=3)
a.set_yscale("log"); a.set_xticks(range(len(c2))); a.set_xticklabels(c2.index, rotation=45, ha="right", fontsize=8)
a.set_ylabel("CV MSE (mean ± SD, MR units)", fontsize=8); a.grid(axis="y", alpha=0.3)
fig.tight_layout(); save(fig, "FigureR2_cv_mse_errorbars.png")

# ---------------------------------------------------------------- Figure R3 (heatmap)
H = lo.pivot(index="Model", columns="Held_out_T", values="R2")
H = H.loc[H.mean(axis=1).sort_values(ascending=False).index]
fig, a = plt.subplots(figsize=(8, 6))
im = a.imshow(H.values, cmap="RdYlGn", vmin=min(0.92, np.floor(H.values.min()*100)/100), vmax=1.0, aspect="auto")
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        a.text(j, i, f"{H.values[i, j]:.4f}", ha="center", va="center", fontsize=6)
a.set_xticks(range(H.shape[1])); a.set_xticklabels([f"{int(t)} °C" for t in H.columns], fontsize=8)
a.set_yticks(range(H.shape[0])); a.set_yticklabels(H.index, fontsize=8)
a.set_xlabel("Withheld inlet-air temperature", fontsize=8)
fig.colorbar(im, ax=a, label="Test R²"); fig.tight_layout(); save(fig, "FigureR3_loto_r2_heatmap_8T.png")

# ---------------------------------------------------------------- Figure R4
c4 = ct.sort_values("Training_time_s")
fig, a = plt.subplots(figsize=(7, 4.5))
a.barh(range(len(c4)), c4.Training_time_s, color="#f0a030", edgecolor="#333", lw=0.5)
for i, v in enumerate(c4.Training_time_s):
    a.text(v * 1.08, i, f"{v:.2f}", va="center", fontsize=7)
a.set_xscale("log"); a.set_xlim(right=c4.Training_time_s.max() * 4); a.set_yticks(range(len(c4))); a.set_yticklabels(c4.index)
a.set_xlabel("Training time (s, log scale)"); a.grid(axis="x", alpha=0.3)
fig.tight_layout(); save(fig, "FigureR4_training_time.png")

# ---------------------------------------------------------------- Appendix graph3 / graph7
fn = {"Residual Network": "Residual", "Stacking Ensemble": "Stacking_Ensemble",
      "Gradient Boosting": "Gradient_Boosting", "Random Forest": "Random_Forest", "Deep MLP": "Deep_MLP"}
ps = pr.sort_values(["T", "t"]).reset_index(drop=True).iloc[:200]
for m in FIVE:
    fig, a = plt.subplots(figsize=(5, 3))
    a.plot(ps.MR_true.values, color="black", lw=1.2, label="Reference (numerical)")
    a.plot(ps[m].values, ls="--", color="#e06020", lw=1.0, label=m)
    a.set_xlabel(f"Sample index (hold-out test set at {int(ps['T'].iloc[0])} °C, sorted by time, first 200 points)", fontsize=7)
    a.set_ylabel("MR"); a.legend(fontsize=7); a.grid(alpha=0.3)
    fig.tight_layout(); save(fig, f"graph3_{fn[m]}_R3.png")
    res = pr[m] - pr.MR_true
    fig, a = plt.subplots(figsize=(5, 3))
    a.hist(res, bins=60, color=C_TR, edgecolor="#333", lw=0.3)
    a.set_title(f"{m}: mean {res.mean():.1e}, SD {res.std():.1e}", fontsize=8)
    a.set_xlabel("Residual (predicted − reference MR)"); a.set_ylabel("Count"); a.grid(alpha=0.3)
    fig.tight_layout(); save(fig, f"graph7_histogram_{fn[m]}_R3.png")

# ---------------------------------------------------------------- Section 3.6: residence time at 95 °C
#   time to reach MR = 0.02 at 95 °C: reference = numerical data, ML = deposited
#   hold-out models, Page = parameters fitted at 95 °C (Table 7).
import tensorflow as tf
TARGET, T95 = 0.02, 95
E_REF_KJ = 79.3            # energy requirement of the 1-D model at 95 °C (Section 3.6)
K95, N95 = 1.8698, 0.4399  # Page parameters at 95 °C (Table 7)
file_path = ROOT / "data" / "data.csv"
with open(file_path, "r", encoding="utf-8-sig") as f:
    sep = csv.Sniffer().sniff(f.read(2048)).delimiter
d = pd.read_csv(file_path, sep=sep, decimal=",", encoding="utf-8-sig")
d.columns = ["T", "t", "MR"]
s95 = d[d["T"] == T95].sort_values("t")

def crossing(t, mr):
    i = np.where(mr <= TARGET)[0][0]
    return t[i-1] + (TARGET - mr[i-1]) * (t[i] - t[i-1]) / (mr[i] - mr[i-1])

t_ref = crossing(s95.t.values, s95.MR.values)
sc = joblib.load(MOD / "holdout_scalers.joblib")
tg = np.linspace(s95.t.min(), s95.t.max(), 20001)
Xg = sc["scaler_X"].transform(pd.DataFrame({sc["features"][0]: np.full_like(tg, T95),
                                             sc["features"][1]: tg}))
inv = lambda v: sc["scaler_y"].inverse_transform(np.ravel(v).reshape(-1, 1)).ravel()
B = ["Model_2_Residual", "Model_4_Gradient_Boosting", "Model_14_Deep_MLP",
     "Model_7_Attention", "Model_1_Random_Forest"]
P = {}
for c in B:
    if (MOD / f"{c}.keras").exists():
        P[c] = tf.keras.models.load_model(MOD / f"{c}.keras", compile=False).predict(Xg, verbose=0, batch_size=4096).ravel()
    else:
        P[c] = joblib.load(MOD / f"{c}.joblib").predict(Xg)
meta = joblib.load(MOD / "Model_8_Stacking_meta_Ridge.joblib")
t_stack = crossing(tg, inv(meta.predict(np.column_stack([P[b] for b in B]))))
t_gb = crossing(tg, inv(P["Model_4_Gradient_Boosting"]))
t_page = (-np.log(TARGET) / K95) ** (1 / N95)
rt = pd.DataFrame({"Model": ["1-D physical model", "Page model", "Stacking Ensemble", "Gradient Boosting"],
                   "Residence_time_s": [t_ref, t_page, t_stack, t_gb]})
rt["Relative_error_pct"] = 100 * (rt.Residence_time_s - t_ref) / t_ref
rt["Energy_kJ"] = E_REF_KJ * rt.Residence_time_s / t_ref
rt.to_csv(TAB / "residence_time_95C.csv", index=False)
print(rt.to_string(index=False))

fig, a1 = plt.subplots(figsize=(9, 4.6)); a2 = a1.twinx()
xx = np.arange(4); w = 0.3
labels = ["1-D Physical Model", "Page Model", "Stacking Ensemble\n(accuracy priority)", "Gradient Boosting\n(cost priority)"]
b1 = a1.bar(xx - w/2, rt.Residence_time_s, w, color="#1f77b4", edgecolor="black")
b2 = a2.bar(xx + w/2, rt.Energy_kJ, w, color="#e37731", edgecolor="black")
for b in b1:
    a1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.1, f"{b.get_height():.2f} s",
            ha="center", color="#1f77b4", fontsize=9, fontweight="bold", rotation=30)
for b in b2:
    a2.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f} kJ",
            ha="center", color="#e37731", fontsize=9, fontweight="bold", rotation=30)
a1.set_ylim(0, 7); a2.set_ylim(0, 100)
a1.set_ylabel("Residence Time (s)", color="#1f77b4", fontweight="bold")
a2.set_ylabel("Energy requirement (kJ)", color="#e37731", fontweight="bold")
a1.set_xticks(xx); a1.set_xticklabels(labels); a1.grid(alpha=0.3)
fig.tight_layout(); save(fig, "Figure13_energy_requirement.png")
