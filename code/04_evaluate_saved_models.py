# ============================================================================
# 04_evaluate_saved_models.py
#
# Reproduces the hold-out results of the paper (Table 8) EXACTLY, without
# retraining, by loading the trained models deposited in results/models/.
#
# Why this script: retraining neural networks on another computer or with
# another TensorFlow version gives slightly different weights, hence slightly
# different metrics. Evaluating the deposited weights gives the reported values.
#
# Inputs  data/data.csv
#         results/models/*.keras, *.joblib, holdout_scalers.joblib
# Output  results/tables/holdout_metrics_from_saved_models.csv
#         (holdout_metrics.csv is NOT overwritten; both are compared at the end)
#
# Run from any folder:  python code/04_evaluate_saved_models.py
# ============================================================================
import os, csv
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
MOD_DIR = ROOT / "results" / "models"
TAB_DIR = ROOT / "results" / "tables"

# ---------------------------------------------------------------- data
file_path = ROOT / "data" / "data.csv"
with open(file_path, "r", encoding="utf-8-sig") as f:
    sep = csv.Sniffer().sniff(f.read(2048)).delimiter
data = pd.read_csv(file_path, sep=sep, decimal=",", encoding="utf-8-sig")
for col in data.columns:
    if data[col].dtype == object:
        data[col] = pd.to_numeric(data[col].astype(str)
                                  .str.replace(",", ".", regex=False)
                                  .str.replace(" ", "", regex=False),
                                  errors="coerce")
data = data.dropna()
X, y = data.iloc[:, :-1], data.iloc[:, -1]

# ------------------------------------------- same hold-out split as 01
y_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y_bins)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ------------------------------------------------ deposited scalers
sc = joblib.load(MOD_DIR / "holdout_scalers.joblib")
scaler_X, scaler_y = sc["scaler_X"], sc["scaler_y"]
Xtr = scaler_X.transform(X_train.values)
Xte = scaler_X.transform(X_test.values)
inv = lambda v: scaler_y.inverse_transform(np.asarray(v).reshape(-1, 1)).ravel()

def metrics(y_true, y_pred_scaled):
    y_pred = inv(y_pred_scaled)
    mse = mean_squared_error(y_true, y_pred)
    return {"MSE": mse, "RMSE": np.sqrt(mse),
            "MAE": mean_absolute_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred)}

# ------------------------------------------------------- predictions
TABLE_ORDER = [
    ("Model_1_Random_Forest",     "Random Forest",     "ML"),
    ("Model_5_LightGBM",          "LightGBM",          "ML"),
    ("Model_11_Wide_Deep",        "Wide–Deep",         "DL"),
    ("Model_12_Ensemble_Dense",   "Ensemble Dense",    "DL"),
    ("Model_13_Residual_SE",      "Residual SE",       "DL"),
    ("Model_14_Deep_MLP",         "Deep MLP",          "DL"),
    ("Model_15_Regularized",      "Regularized DL",    "DL"),
    ("Model_2_Residual",          "Residual Network",  "DL"),
    ("Model_10_Deep_BN_Dropout",  "Deep BN–Dropout",   "DL"),
    ("Model_4_Gradient_Boosting", "Gradient Boosting", "ML"),
    ("Model_9_Autoencoder",       "Autoencoder",       "DL"),
    ("Model_7_Attention",         "Attention-based",   "DL"),
    ("Model_6_Baseline",          "Baseline DL",       "DL"),
    ("Model_8_Stacking_Ensemble", "Stacking Ensemble", "Ensemble"),
    ("Model_3_XGBoost",           "XGBoost",           "ML"),
]
STACK_BASE = ["Model_2_Residual", "Model_4_Gradient_Boosting",
              "Model_14_Deep_MLP", "Model_7_Attention", "Model_1_Random_Forest"]

pred_tr, pred_te = {}, {}
for code, _, _ in TABLE_ORDER:
    if code == "Model_8_Stacking_Ensemble":
        continue
    keras_path, joblib_path = MOD_DIR / f"{code}.keras", MOD_DIR / f"{code}.joblib"
    if keras_path.exists():
        model = tf.keras.models.load_model(keras_path, compile=False)
        ptr, pte = model.predict(Xtr, verbose=0), model.predict(Xte, verbose=0)
        if isinstance(ptr, list):          # Autoencoder: [reconstruction, MR]
            ptr, pte = ptr[1], pte[1]
    elif joblib_path.exists():
        model = joblib.load(joblib_path)
        ptr, pte = model.predict(Xtr), model.predict(Xte)
    else:
        print(f"  missing model file for {code} – skipped")
        continue
    pred_tr[code], pred_te[code] = np.ravel(ptr), np.ravel(pte)
    print(f"  loaded {code}")

meta = joblib.load(MOD_DIR / "Model_8_Stacking_meta_Ridge.joblib")
pred_tr["Model_8_Stacking_Ensemble"] = meta.predict(np.column_stack([pred_tr[b] for b in STACK_BASE]))
pred_te["Model_8_Stacking_Ensemble"] = meta.predict(np.column_stack([pred_te[b] for b in STACK_BASE]))

# ----------------------------------------------------------- table
rows = []
for code, disp, typ in TABLE_ORDER:
    if code not in pred_te:
        continue
    a, b = metrics(y_train.values, pred_tr[code]), metrics(y_test.values, pred_te[code])
    rows.append({"Model": disp, "Code_Name": code, "Type": typ,
                 "Train_MSE": a["MSE"], "Test_MSE": b["MSE"],
                 "Train_RMSE": a["RMSE"], "Test_RMSE": b["RMSE"],
                 "Train_MAE": a["MAE"], "Test_MAE": b["MAE"],
                 "Train_R2": round(a["R2"], 6), "Test_R2": round(b["R2"], 6)})
out = pd.DataFrame(rows)
out.to_csv(TAB_DIR / "holdout_metrics_from_saved_models.csv", index=False)
print(out.to_string(index=False,
      float_format=lambda x: f"{x:.6f}" if abs(x) > 1e-3 else f"{x:.3e}"))

# ------------------------------- comparison with the training-run table
ref_path = TAB_DIR / "holdout_metrics.csv"
if ref_path.exists():
    ref = pd.read_csv(ref_path).set_index("Model")
    new = out.set_index("Model")
    cols = ["Train_MSE", "Test_MSE", "Test_RMSE", "Test_MAE", "Test_R2"]
    rel = ((new[cols] - ref.loc[new.index, cols]).abs()
           / ref.loc[new.index, cols].abs()).max(axis=1)
    print("\nMax relative difference vs holdout_metrics.csv, per model:")
    print(rel.map(lambda v: f"{v:.1e}").to_string())
    ok = (rel < 1e-4).all()
    print("\nRESULT:", "identical to the reported hold-out table (rel. diff < 1e-4)"
          if ok else "differences found – check that results/models/ matches this run")
