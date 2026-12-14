"""
02_page_model.py
Page thin-layer model evaluated under the same protocols as the ML/DL models
(hold-out, stratified 5-fold CV, leave-one-temperature-out), Section 2.5.1.

Two variants
  (i)  per-temperature : MR = exp(-k t^n), k and n fitted separately at each
                         temperature (Table 7 when fitted on all the data)
  (ii) global          : k(T) = k0 + k1 T,  n(T) = n0 + n1 T,
                         fitted by nonlinear least squares on the training part
                         only (the only variant usable under LOTO)

Inputs
  data/data.csv                                 columns T (°C); t (s); MR
  results/tables/holdout_predictions_MR.csv     from 01_ml_benchmark.py (row_index = test rows)
  results/tables/cv_fold_membership.csv         from 01_ml_benchmark.py (row_index, fold)
  -> run 01_ml_benchmark.py first, so that Page uses exactly the same splits.

Outputs (results/tables/)
  page_table7_per_temperature.csv   k, n and metrics at each temperature (all data)  -> Table 7
  page_protocols_summary.csv        hold-out, CV (mean ± SD) and LOTO (mean, min)    -> Table 12
  page_loto_per_temperature.csv     LOTO R² at each withheld temperature (global)

Run from any folder:  python code/02_page_model.py
"""
import csv
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data.csv"
TAB = ROOT / "results" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ data
# Same reading rules as the ML script, so that row indices match.
with open(DATA, "r", encoding="utf-8-sig") as f:
    sep = csv.Sniffer().sniff(f.read(2048)).delimiter
data = pd.read_csv(DATA, sep=sep, decimal=",", encoding="utf-8-sig")
for c in data.columns:
    if data[c].dtype == object:
        data[c] = pd.to_numeric(data[c].astype(str).str.replace(",", ".", regex=False)
                                .str.replace(" ", "", regex=False), errors="coerce")
data = data.dropna()
T = data.iloc[:, 0].to_numpy(float)
t = data.iloc[:, 1].to_numpy(float)
MR = data.iloc[:, -1].to_numpy(float)
temps = np.sort(np.unique(T))
print(f"{len(data)} observations, temperatures: {temps}")

# ---------------------------------------------------------------- models
def page(t, k, n):
    return np.exp(-k * np.power(t, n))

def page_global(X, k0, k1, n0, n1):
    TT, tt = X
    return np.exp(-(k0 + k1 * TT) * np.power(tt, n0 + n1 * TT))

def initial_kn(tt, mm):
    """Initial k, n from the linear form ln(-ln MR) = ln k + n ln t."""
    ok = (tt > 0) & (mm > 1e-6) & (mm < 1 - 1e-6)
    n, lnk = np.polyfit(np.log(tt[ok]), np.log(-np.log(mm[ok])), 1)
    return np.exp(lnk), n

def fit_per_T(tt, mm):
    p0 = initial_kn(tt, mm)
    p, _ = curve_fit(page, tt, mm, p0=p0, maxfev=20000)
    return p

def fit_global(TT, tt, mm):
    # initial values: linear regression of the per-temperature k and n on T
    ks, ns, Ts = [], [], []
    for T0 in np.unique(TT):
        s = TT == T0
        k, n = fit_per_T(tt[s], mm[s]); ks.append(k); ns.append(n); Ts.append(T0)
    k1, k0 = np.polyfit(Ts, ks, 1); n1, n0 = np.polyfit(Ts, ns, 1)
    p, _ = curve_fit(page_global, (TT, tt), mm, p0=[k0, k1, n0, n1], maxfev=50000)
    return p

def metrics(y, yp):
    mse = mean_squared_error(y, yp)
    return {"MSE": mse, "RMSE": np.sqrt(mse), "MAE": mean_absolute_error(y, yp),
            "R2": r2_score(y, yp)}

def predict_per_T(tr, ev):
    """Variant (i): fit at each temperature on the training rows, predict the eval rows."""
    yp = np.empty(ev.sum())
    idx_ev = np.where(ev)[0]
    for T0 in np.unique(T[ev]):
        s_tr = tr & (T == T0)
        k, n = fit_per_T(t[s_tr], MR[s_tr])
        sel = T[idx_ev] == T0
        yp[sel] = page(t[idx_ev][sel], k, n)
    return yp

def predict_global(tr, ev):
    p = fit_global(T[tr], t[tr], MR[tr])
    return page_global((T[ev], t[ev]), *p), p

# ------------------------------------------- Table 7: fit on all the data
rows = []
for T0 in temps:
    s = T == T0
    k, n = fit_per_T(t[s], MR[s])
    rows.append({"T": T0, "k": k, "n": n, "N": int(s.sum()), **metrics(MR[s], page(t[s], k, n))})
tab7 = pd.DataFrame(rows)
tab7.to_csv(TAB / "page_table7_per_temperature.csv", index=False)
print("\nPer-temperature Page fits (all data):\n", tab7.to_string(index=False))

# -------------------------------------------------------------- hold-out
pos = {ix: i for i, ix in enumerate(data.index)}            # row_index -> position
test_rows = pd.read_csv(TAB / "holdout_predictions_MR.csv")["row_index"].map(pos).to_numpy()
ev = np.zeros(len(data), bool); ev[test_rows] = True; tr = ~ev
summary = []
for name, fn in [("Page, per temperature", lambda a, b: predict_per_T(a, b)),
                 ("Page, global k(T), n(T)", lambda a, b: predict_global(a, b)[0])]:
    ho = metrics(MR[ev], fn(tr, ev))

    # ------------------------------------------------- 5-fold CV (same folds)
    folds = pd.read_csv(TAB / "cv_fold_membership.csv")
    fold_of = np.empty(len(data), int)
    fold_of[folds["row_index"].map(pos).to_numpy()] = folds["fold"].to_numpy()
    cv = [metrics(MR[fold_of == f], fn(fold_of != f, fold_of == f))
          for f in sorted(np.unique(fold_of))]
    cvd = pd.DataFrame(cv)

    row = {"Model": name,
           "HO_MSE": ho["MSE"], "HO_RMSE": ho["RMSE"], "HO_MAE": ho["MAE"], "HO_R2": ho["R2"],
           "CV_MSE_mean": cvd.MSE.mean(), "CV_MSE_std": cvd.MSE.std(ddof=0),   # ddof=0 as in the ML script
           "CV_R2_mean": cvd.R2.mean(), "CV_R2_std": cvd.R2.std(ddof=0)}
    summary.append(row)

# ------------------------------------------------ LOTO (global variant only)
loto = []
for T0 in temps:
    ev = T == T0
    yp, p = predict_global(~ev, ev)
    loto.append({"Held_out_T": T0, **metrics(MR[ev], yp),
                 "k0": p[0], "k1": p[1], "n0": p[2], "n1": p[3]})
loto = pd.DataFrame(loto)
loto.to_csv(TAB / "page_loto_per_temperature.csv", index=False)
summary[1].update({"LOTO_R2_mean": loto.R2.mean(), "LOTO_R2_min": loto.R2.min()})
summary[0].update({"LOTO_R2_mean": np.nan, "LOTO_R2_min": np.nan})   # not defined for variant (i)

summ = pd.DataFrame(summary)
summ.to_csv(TAB / "page_protocols_summary.csv", index=False)
pd.set_option("display.width", 250)
print("\nPage under the three protocols:\n", summ.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
print("\nLOTO, global variant:\n", loto[["Held_out_T", "R2", "MSE"]].to_string(index=False))
