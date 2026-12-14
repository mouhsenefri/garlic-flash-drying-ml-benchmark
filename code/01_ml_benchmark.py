# ============================================================================
# 01_ml_benchmark.py
# Fifteen machine-learning / deep-learning models for the moisture ratio of
# garlic powder in a flash dryer:  MR = f(T, t).
#
# Paper : "Dual Kinetic Modeling of Garlic Flash Drying Using Thin-Layer and
#          Machine Learning Models for Energy Efficiency Assessment",
#          Applied Soft Computing (under review).
#
# Protocols (Section 2.4.2 of the paper)
#   Part I   hold-out 80/20, stratified on ten MR quantile bins, seed 42
#   Part II  stratified 5-fold cross-validation (same bins, seed 42)
#   Part III leave-one-temperature-out (LOTO), 8 inlet-air temperatures
# Scalers are fitted on the training part of every split; all metrics are in
# MR units (after inverse transformation).
#
# Input   data/data.csv                      columns T (°C); t (s); MR
# Outputs results/tables/   holdout_metrics.csv, holdout_predictions_MR.csv,
#                           cv_results_5fold.csv, cv_results_per_fold.csv,
#                           cv_fold_membership.csv, loto_validation_results.csv,
#                           loto_validation_summary.csv, hyperparameters_table.csv,
#                           computational_cost.csv
#         results/figures/  PNG figures (300 dpi)
#         results/models/   trained hold-out models (.keras / .joblib) and scalers
#
# Run from any folder:  python code/01_ml_benchmark.py
# ============================================================================

# ============================================================
# 0. Imports & Reproducibility
# ============================================================
import os, time, random
from pathlib import Path
import joblib
SEED = 42                                   # <-- disclosed in the manuscript
os.environ["PYTHONHASHSEED"] = str(SEED)

import numpy as np
import pandas as pd
import csv
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.keras.utils.set_random_seed(SEED)   # Python + NumPy + TF seeds

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️ XGBoost not available (pip install xgboost)")

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("⚠️ LightGBM not available (pip install lightgbm)")

# ------------------------------------------------------------
# Execution switches (CV and LOTO are computationally heavy)
# ------------------------------------------------------------
RUN_CROSS_VALIDATION = True    # 5-fold stratified CV 
RUN_LOTO_VALIDATION  = True    # unseen-temperature validation
N_FOLDS   = 5
EPOCHS    = 300
BATCH     = 16
PATIENCE_ES  = 30
PATIENCE_LR  = 15
SHOW_FIGURES = False           # True = display windows; False = only save PNGs

# ------------------------------------------------------------
# Output folders — ALL results are saved here
#   revision_outputs/figures/  → all PNG figures (300 dpi)
#   revision_outputs/tables/   → all CSV tables
# ------------------------------------------------------------
ROOT    = Path(__file__).resolve().parents[1]        # repository root
OUT_DIR = str(ROOT / "results")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TAB_DIR = os.path.join(OUT_DIR, "tables")
MOD_DIR = os.path.join(OUT_DIR, "models")
for _d in (FIG_DIR, TAB_DIR, MOD_DIR):
    os.makedirs(_d, exist_ok=True)
print(f"📁 Outputs will be saved in: {os.path.abspath(OUT_DIR)}")

def save_fig(fig, name):
    """Save a figure in FIG_DIR (300 dpi) and show/close it."""
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    print(f"   🖼️  saved: {path}")
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)

# ============================================================
# 1. Load Data
# ============================================================
file_path = str(ROOT / "data" / "data.csv")

with open(file_path, "r", encoding="utf-8-sig") as f:
    sample = f.read(2048)
    sep = csv.Sniffer().sniff(sample).delimiter
print(f"✅ Detected separator: '{sep}'")

data = pd.read_csv(file_path, sep=sep, decimal=',', encoding='utf-8-sig')
for col in data.columns:
    if data[col].dtype == object:
        data[col] = (data[col].astype(str)
                     .str.replace(',', '.', regex=False)
                     .str.replace(' ', '', regex=False))
        data[col] = pd.to_numeric(data[col], errors='coerce')
data = data.dropna()

target_col = data.columns[-1]
X = data.iloc[:, :-1]
y = data.iloc[:, -1]
feature_names = list(X.columns)
print(f"🎯 Target: '{target_col}' | Features: {feature_names}")

# Identify the temperature column (for LOTO validation)
temp_col = None
for c in feature_names:
    if any(k in c.lower() for k in ("temp", "t (", "t(", "°")):
        temp_col = c
        break
if temp_col is None:
    temp_col = feature_names[0]   # fallback: first feature = temperature
temperatures = np.sort(data[temp_col].unique())
print(f"🌡️  Temperature column: '{temp_col}' → levels: {temperatures}")

# ------------------------------------------------------------
# Stratified hold-out split (80/20, random_state=42)
# Stratification on quantile-binned MR ensures a representative
# distribution of the target (as stated in Section 2.4.2(A)).
# ------------------------------------------------------------
y_bins = pd.qcut(y, q=10, labels=False, duplicates='drop')
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y_bins
)

scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled  = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
y_test_scaled  = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()
input_dim = X_train_scaled.shape[1]
print(f"✅ Train: {len(X_train)} | Test: {len(X_test)}")

# ============================================================
# 2. Callbacks & Metrics (R² with 6-decimal precision — R#3.5, R#4)
# ============================================================
def get_callbacks():
    return [
        EarlyStopping(monitor='val_loss', patience=PATIENCE_ES,
                      restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=PATIENCE_LR, min_lr=1e-7, verbose=0)
    ]

def calculate_metrics(y_true, y_pred, sc_y=None):
    # metrics in MR units: targets and predictions are brought back
    # with the target scaler of the split (inverse_transform) before computing.
    if sc_y is not None:
        y_true = sc_y.inverse_transform(np.asarray(y_true).reshape(-1, 1)).ravel()
        y_pred = sc_y.inverse_transform(np.asarray(y_pred).reshape(-1, 1)).ravel()
    mse = mean_squared_error(y_true, y_pred)
    return {'MSE': mse, 'RMSE': np.sqrt(mse),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R2': r2_score(y_true, y_pred)}

# ============================================================
# 3. MODEL FACTORIES
#    Fresh instances are built for every fold / every LOTO split
#    so that no information leaks between evaluations.
# ============================================================

# ---------- Deep Learning (11 architectures) ----------
def f_model2_residual():
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(64, activation='gelu')(inputs)
    x = layers.LayerNormalization()(x)
    for _ in range(2):                                   # 2 residual blocks
        yb = layers.Dense(64, activation='gelu')(x)
        yb = layers.LayerNormalization()(yb)
        yb = layers.Dense(64)(yb)
        x = layers.add([x, yb])
        x = layers.Activation('gelu')(x)
    return models.Model(inputs, layers.Dense(1)(x))

def f_model6_baseline():
    return models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)])

def f_model7_attention(num_heads=4, embed_dim=32):
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(input_dim * embed_dim)(inputs)
    x = layers.Reshape((input_dim, embed_dim))(x)
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(x, x)
    x = layers.Add()([x, attn])
    x = layers.LayerNormalization()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation='gelu')(x)
    x = layers.Dense(32, activation='gelu')(x)
    return models.Model(inputs, layers.Dense(1)(x))

def f_model9_autoencoder(encoding_dim=16):
    inputs = layers.Input(shape=(input_dim,))
    e = layers.Dense(64, activation='relu')(inputs)
    e = layers.Dense(32, activation='relu')(e)
    e = layers.Dense(encoding_dim, activation='relu')(e)
    d = layers.Dense(32, activation='relu')(e)
    d = layers.Dense(64, activation='relu')(d)
    d = layers.Dense(input_dim, activation='linear')(d)
    r = layers.Dense(32, activation='relu')(e)
    r = layers.Dense(16, activation='relu')(r)
    out = layers.Dense(1)(r)
    return models.Model(inputs, [d, out])

def f_model10_deep_bn_dropout():
    return models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(256, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(128, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(64,  activation='relu'), layers.BatchNormalization(), layers.Dropout(0.2),
        layers.Dense(32,  activation='relu'), layers.BatchNormalization(),
        layers.Dense(16,  activation='relu'),
        layers.Dense(1)])

def f_model11_wide_deep():
    inputs = layers.Input(shape=(input_dim,))
    wide = layers.Dense(1, use_bias=False)(inputs)
    deep = layers.Dense(128, activation='relu')(inputs)
    deep = layers.BatchNormalization()(deep)
    deep = layers.Dense(64, activation='relu')(deep)
    deep = layers.BatchNormalization()(deep)
    deep = layers.Dense(32, activation='relu')(deep)
    deep = layers.Dense(16, activation='relu')(deep)
    deep = layers.Dense(1)(deep)
    return models.Model(inputs, layers.Add()([wide, deep]))

def f_model12_ensemble_dense():
    inputs = layers.Input(shape=(input_dim,))
    p1 = layers.Dense(64, activation='relu')(inputs)
    p1 = layers.Dense(32, activation='relu')(p1)
    p1 = layers.Dense(16, activation='relu')(p1)
    p2 = layers.Dense(128, activation='relu')(inputs)
    p2 = layers.Dense(64, activation='relu')(p2)
    p3 = layers.Dense(96, activation='relu')(inputs)
    p3 = layers.Dense(48, activation='relu')(p3)
    p3 = layers.Dense(24, activation='relu')(p3)
    x = layers.Concatenate()([p1, p2, p3])
    x = layers.Dense(64, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(32, activation='relu')(x)
    return models.Model(inputs, layers.Dense(1)(x))

def f_model13_residual_se():
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(128, activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    def se_block(x, units):
        sc = x
        x = layers.Dense(units, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(units)(x)
        x = layers.BatchNormalization()(x)
        se = layers.GlobalAveragePooling1D()(layers.Reshape((units, 1))(x))
        se = layers.Dense(units // 4, activation='relu')(se)
        se = layers.Dense(units, activation='sigmoid')(se)
        x = layers.Multiply()([x, se])
        if sc.shape[-1] != units:
            sc = layers.Dense(units)(sc)
        x = layers.Add()([sc, x])
        return layers.Activation('relu')(x)
    x = se_block(x, 128); x = se_block(x, 128)
    x = se_block(x, 64);  x = se_block(x, 64)
    x = layers.Dense(32, activation='relu')(x)
    return models.Model(inputs, layers.Dense(1)(x))

def f_model14_deep_mlp():
    return models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)])

def f_model15_regularized():
    L2 = regularizers.l2(0.001)
    return models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(256, activation='relu', kernel_regularizer=L2),
        layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(128, activation='relu', kernel_regularizer=L2),
        layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(64, activation='relu', kernel_regularizer=L2),
        layers.BatchNormalization(), layers.Dropout(0.2),
        layers.Dense(32, activation='relu', kernel_regularizer=L2),
        layers.BatchNormalization(),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)])

# ---------- Traditional ML (4 algorithms) ----------
def f_model1_random_forest():
    return RandomForestRegressor(n_estimators=300, max_depth=10,
                                 random_state=SEED, n_jobs=-1)

def f_model3_xgboost():
    return XGBRegressor(n_estimators=500, learning_rate=0.05,
                        max_depth=6, random_state=SEED, n_jobs=-1)

def f_model4_gradient_boosting():
    return GradientBoostingRegressor(n_estimators=300, learning_rate=0.1,
                                     max_depth=5, random_state=SEED)

def f_model5_lightgbm():
    return LGBMRegressor(n_estimators=500, learning_rate=0.05, max_depth=6,
                         random_state=SEED, n_jobs=-1, verbose=-1)

# ---------- Registry ----------
NN_FACTORIES = {
    "Model_2_Residual":         (f_model2_residual,        1e-3, False),
    "Model_6_Baseline":         (f_model6_baseline,        1e-3, False),
    "Model_7_Attention":        (f_model7_attention,       1e-3, False),
    "Model_9_Autoencoder":      (f_model9_autoencoder,     1e-3, True),
    "Model_10_Deep_BN_Dropout": (f_model10_deep_bn_dropout,1e-3, False),
    "Model_11_Wide_Deep":       (f_model11_wide_deep,      1e-3, False),
    "Model_12_Ensemble_Dense":  (f_model12_ensemble_dense, 5e-4, False),
    "Model_13_Residual_SE":     (f_model13_residual_se,    1e-3, False),
    "Model_14_Deep_MLP":        (f_model14_deep_mlp,       1e-3, False),
    "Model_15_Regularized":     (f_model15_regularized,    1e-3, False),
}
ML_FACTORIES = {"Model_1_Random_Forest":     f_model1_random_forest,
                "Model_4_Gradient_Boosting": f_model4_gradient_boosting}
if XGBOOST_AVAILABLE:
    ML_FACTORIES["Model_3_XGBoost"] = f_model3_xgboost
if LIGHTGBM_AVAILABLE:
    ML_FACTORIES["Model_5_LightGBM"] = f_model5_lightgbm

STACK_BASE = ["Model_2_Residual", "Model_4_Gradient_Boosting",
              "Model_14_Deep_MLP", "Model_7_Attention",
              "Model_1_Random_Forest"]

# ============================================================
# 4. Generic training routine (used by hold-out, CV and LOTO)
#    Returns predictions on train & eval sets + timing info.
# ============================================================
def train_all_models(Xtr, ytr, Xev, save_dir=None):
    """Train the 14 individual models + Stacking Ensemble.
       Returns dicts of train/eval predictions and timing.
       If save_dir is given, the fitted models are saved there."""
    preds_tr, preds_ev, times = {}, {}, {}
    # Keras validation_split takes the LAST 20 % of the rows WITHOUT
    # shuffling. In CV and LOTO the rows are ordered by temperature, so the
    # validation set was a block of the highest temperatures, never used for
    # training. A fixed shuffle makes the early-stopping validation set random.
    perm = np.random.RandomState(SEED).permutation(len(ytr))
    Xtr_fit, ytr_fit = Xtr[perm], ytr[perm]

    for name, (factory, lr, special) in NN_FACTORIES.items():
        tf.random.set_seed(SEED)
        model = factory()
        t0 = time.time()
        if special:   # Autoencoder — dual output
            model.compile(optimizer=optimizers.Adam(lr),
                          loss=['mse', 'mse'], loss_weights=[0.3, 0.7])
            model.fit(Xtr_fit, [Xtr_fit, ytr_fit], epochs=EPOCHS, batch_size=BATCH,
                      verbose=0, validation_split=0.2, callbacks=get_callbacks())
            preds_tr[name] = model.predict(Xtr, verbose=0)[1].ravel()
            preds_ev[name] = model.predict(Xev, verbose=0)[1].ravel()
            if save_dir:
                model.save(os.path.join(save_dir, f"{name}.keras"))
        else:
            model.compile(optimizer=optimizers.Adam(lr), loss="mse")
            model.fit(Xtr_fit, ytr_fit, epochs=EPOCHS, batch_size=BATCH,
                      verbose=0, validation_split=0.2, callbacks=get_callbacks())
            preds_tr[name] = model.predict(Xtr, verbose=0).ravel()
            preds_ev[name] = model.predict(Xev, verbose=0).ravel()
            if save_dir:
                model.save(os.path.join(save_dir, f"{name}.keras"))
        times[name] = time.time() - t0

    for name, factory in ML_FACTORIES.items():
        model = factory()
        t0 = time.time()
        model.fit(Xtr, ytr)
        times[name] = time.time() - t0
        preds_tr[name] = model.predict(Xtr)
        preds_ev[name] = model.predict(Xev)
        if save_dir:
            joblib.dump(model, os.path.join(save_dir, f"{name}.joblib"))

    # ---- Model_8: Stacking Ensemble (level-0 = 5 base learners,
    #      level-1 = Ridge, alpha=1.0) ----
    t0 = time.time()
    Ztr = np.column_stack([preds_tr[b] for b in STACK_BASE])
    Zev = np.column_stack([preds_ev[b] for b in STACK_BASE])
    meta = Ridge(alpha=1.0)
    meta.fit(Ztr, ytr)
    if save_dir:
        joblib.dump(meta, os.path.join(save_dir, "Model_8_Stacking_meta_Ridge.joblib"))
    preds_tr["Model_8_Stacking_Ensemble"] = meta.predict(Ztr)
    preds_ev["Model_8_Stacking_Ensemble"] = meta.predict(Zev)
    times["Model_8_Stacking_Ensemble"] = (time.time() - t0 +
                                          sum(times[b] for b in STACK_BASE))
    return preds_tr, preds_ev, times

# ============================================================
# 5. PART I — HOLD-OUT EVALUATION (Table 6, revised precision)
# ============================================================
print("\n" + "="*70)
print("PART I — HOLD-OUT EVALUATION (80/20, seed=42, stratified)")
print("="*70)

t_start = time.time()
preds_train, preds_test, train_times = train_all_models(
    X_train_scaled, y_train_scaled, X_test_scaled, save_dir=MOD_DIR)
joblib.dump({"scaler_X": scaler_X, "scaler_y": scaler_y, "features": feature_names},
            os.path.join(MOD_DIR, "holdout_scalers.joblib"))
print(f"\n⏱️ Total training time (hold-out): {time.time()-t_start:.1f} s")

all_metrics = {n: {'train': calculate_metrics(y_train_scaled, preds_train[n], scaler_y),
                   'test':  calculate_metrics(y_test_scaled,  preds_test[n],  scaler_y)}
               for n in preds_test}

# ----- Table 6 order (as in the article) -----
table6_order = [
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

rows = []
for code, disp, typ in table6_order:
    if code not in all_metrics:
        continue
    m = all_metrics[code]
    rows.append({
        "Model": disp, "Code_Name": code, "Type": typ,
        "Train_MSE": m['train']['MSE'],  "Test_MSE": m['test']['MSE'],
        "Train_RMSE": m['train']['RMSE'],"Test_RMSE": m['test']['RMSE'],
        "Train_MAE": m['train']['MAE'],  "Test_MAE": m['test']['MAE'],
        # R² with 6 decimals
        "Train_R2": round(m['train']['R2'], 6),
        "Test_R2":  round(m['test']['R2'], 6),
    })
metrics_df = pd.DataFrame(rows)
metrics_df.to_csv(os.path.join(TAB_DIR, "holdout_metrics.csv"), index=False)
print(f"sigma_y (hold-out train) = {scaler_y.scale_[0]:.6f} | mu_y = {scaler_y.mean_[0]:.6f}")
# raw hold-out predictions in MR units + test indices (to evaluate Page on the same points)
inv = lambda v: scaler_y.inverse_transform(np.asarray(v).reshape(-1, 1)).ravel()
ho_pred = pd.DataFrame({"row_index": X_test.index.values,
                        "T": X_test.iloc[:, 0].values, "t": X_test.iloc[:, 1].values,
                        "MR_true": y_test.values})
for code, disp, _ in table6_order:
    if code in preds_test:
        ho_pred[disp] = inv(preds_test[code])
ho_pred.to_csv(os.path.join(TAB_DIR, "holdout_predictions_MR.csv"), index=False)

print("\nTABLE 6 (REVISED — R² at 6 decimals):")
print(metrics_df.to_string(index=False,
      float_format=lambda x: f"{x:.6f}" if abs(x) > 1e-3 else f"{x:.3e}"))

# ============================================================
# 6. PART II — STRATIFIED 5-FOLD CROSS-VALIDATION
#   
# ============================================================
if RUN_CROSS_VALIDATION:
    print("\n" + "="*70)
    print(f"PART II — STRATIFIED {N_FOLDS}-FOLD CROSS-VALIDATION")
    print("="*70)

    # Stratification bins on the continuous target (quantiles)
    # scalers are fitted INSIDE each fold on the training part only
    X_np, y_np = X.values, y.values
    cv_folds = []                                   # fold membership, for Page on the same folds
    bins_all = pd.qcut(y, q=10, labels=False, duplicates='drop').values

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cv_store = {}    # {model: {'MSE': [..folds..], 'RMSE': [], 'MAE': [], 'R2': []}}

    for k, (tr_idx, va_idx) in enumerate(skf.split(X_np, bins_all), 1):
        print(f"\n----- Fold {k}/{N_FOLDS} -----")
        scXf, scYf = StandardScaler(), StandardScaler()
        Xtr = scXf.fit_transform(X_np[tr_idx]); Xva = scXf.transform(X_np[va_idx])
        ytr = scYf.fit_transform(y_np[tr_idx].reshape(-1, 1)).ravel()
        yva = scYf.transform(y_np[va_idx].reshape(-1, 1)).ravel()
        cv_folds.append(pd.DataFrame({"row_index": X.index.values[va_idx], "fold": k}))
        _, pv, _ = train_all_models(Xtr, ytr, Xva)
        for nme, pred in pv.items():
            m = calculate_metrics(yva, pred, scYf)
            cv_store.setdefault(nme, {'MSE': [], 'RMSE': [], 'MAE': [], 'R2': []})
            for key in m:
                cv_store[nme][key].append(m[key])
            print(f"   {nme:28s} R²={m['R2']:.6f}  MSE={m['MSE']:.3e}")

    cv_rows = []
    for code, disp, typ in table6_order:
        if code not in cv_store:
            continue
        s = cv_store[code]
        cv_rows.append({
            "Model": disp, "Type": typ,
            "CV_MSE_mean": np.mean(s['MSE']),  "CV_MSE_std": np.std(s['MSE']),
            "CV_RMSE_mean": np.mean(s['RMSE']),"CV_RMSE_std": np.std(s['RMSE']),
            "CV_MAE_mean": np.mean(s['MAE']),  "CV_MAE_std": np.std(s['MAE']),
            "CV_R2_mean": round(np.mean(s['R2']), 6),
            "CV_R2_std":  round(np.std(s['R2']), 6),
        })
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(os.path.join(TAB_DIR, "cv_results_5fold.csv"), index=False)
    pd.concat(cv_folds).to_csv(os.path.join(TAB_DIR, "cv_fold_membership.csv"), index=False)
    # fold-level metrics (allow paired comparisons between models on the same folds)
    pd.DataFrame([{"Model": nme, "Fold": i + 1, **{k: v[i] for k, v in s.items()}}
                  for nme, s in cv_store.items() for i in range(len(s["MSE"]))]
                 ).to_csv(os.path.join(TAB_DIR, "cv_results_per_fold.csv"), index=False)
    print("\n5-FOLD CV RESULTS (mean ± SD):")
    for _, r in cv_df.iterrows():
        print(f"{r['Model']:20s} R² = {r['CV_R2_mean']:.6f} ± {r['CV_R2_std']:.6f} | "
              f"MSE = {r['CV_MSE_mean']:.3e} ± {r['CV_MSE_std']:.3e} | "
              f"MAE = {r['CV_MAE_mean']:.3e} ± {r['CV_MAE_std']:.3e}")

# ============================================================
# 7. PART III — LEAVE-ONE-TEMPERATURE-OUT (LOTO) VALIDATION
#    Generalization to unseen operating temperatures.
# ============================================================
if RUN_LOTO_VALIDATION:
    print("\n" + "="*70)
    print("PART III — LEAVE-ONE-TEMPERATURE-OUT VALIDATION")
    print("="*70)

    loto_rows = []
    for T_out in temperatures:
        print(f"\n🌡️  Held-out temperature: {T_out} °C "
              f"(train on {[t for t in temperatures if t != T_out]})")
        mask_te = data[temp_col] == T_out
        X_tr_raw, y_tr_raw = X[~mask_te], y[~mask_te]
        X_te_raw, y_te_raw = X[mask_te],  y[mask_te]

        scX, scY = StandardScaler(), StandardScaler()
        Xtr = scX.fit_transform(X_tr_raw)
        Xte = scX.transform(X_te_raw)
        ytr = scY.fit_transform(y_tr_raw.values.reshape(-1, 1)).ravel()
        yte = scY.transform(y_te_raw.values.reshape(-1, 1)).ravel()

        _, pv, _ = train_all_models(Xtr, ytr, Xte)
        for nme, pred in pv.items():
            m = calculate_metrics(yte, pred, scY)
            disp = next(d for c, d, _ in table6_order if c == nme)
            loto_rows.append({"Held_out_T": T_out, "Model": disp,
                              "Code_Name": nme,
                              "MSE": m['MSE'], "RMSE": m['RMSE'],
                              "MAE": m['MAE'],
                              "R2": round(m['R2'], 6)})
            print(f"   {nme:28s} R²={m['R2']:.6f}  MSE={m['MSE']:.3e}")

    loto_df = pd.DataFrame(loto_rows)
    loto_df.to_csv(os.path.join(TAB_DIR, "loto_validation_results.csv"), index=False)

    # Summary per model (average over held-out temperatures)
    loto_summary = (loto_df.groupby("Model")
                    .agg(LOTO_MSE_mean=("MSE", "mean"),
                         LOTO_MSE_std=("MSE", "std"),
                         LOTO_MAE_mean=("MAE", "mean"),
                         LOTO_R2_mean=("R2", "mean"),
                         LOTO_R2_min=("R2", "min"))
                    .reset_index())
    loto_summary.to_csv(os.path.join(TAB_DIR, "loto_validation_summary.csv"), index=False)
    print(f"\nLOTO SUMMARY (average over the {len(temperatures)} held-out temperatures):")
    print(loto_summary.to_string(index=False))

# ============================================================
# 8. Hyperparameter Disclosure Table
#   
# ============================================================
def count_params(factory, special=False):
    tf.keras.backend.clear_session()
    m = factory()
    return m.count_params()

hyper_rows = [
    # --- Traditional ML ---
    {"Model": "Random Forest",     "Type": "ML",
     "Hyperparameters": "n_estimators=300; max_depth=10; random_state=42",
     "Optimizer": "-", "Learning_rate": "-", "Epochs": "-", "Batch_size": "-",
     "Regularization": "max_depth limit", "N_parameters": "-"},
    {"Model": "XGBoost",           "Type": "ML",
     "Hyperparameters": "n_estimators=500; learning_rate=0.05; max_depth=6; random_state=42",
     "Optimizer": "-", "Learning_rate": "0.05 (boosting)", "Epochs": "-", "Batch_size": "-",
     "Regularization": "depth limit / shrinkage", "N_parameters": "-"},
    {"Model": "Gradient Boosting", "Type": "ML",
     "Hyperparameters": "n_estimators=300; learning_rate=0.1; max_depth=5; random_state=42",
     "Optimizer": "-", "Learning_rate": "0.1 (boosting)", "Epochs": "-", "Batch_size": "-",
     "Regularization": "depth limit / shrinkage", "N_parameters": "-"},
    {"Model": "LightGBM",          "Type": "ML",
     "Hyperparameters": "n_estimators=500; learning_rate=0.05; max_depth=6; random_state=42",
     "Optimizer": "-", "Learning_rate": "0.05 (boosting)", "Epochs": "-", "Batch_size": "-",
     "Regularization": "depth limit / shrinkage", "N_parameters": "-"},
]

nn_meta = {
    "Model_2_Residual":         ("Residual Network",  "2 residual blocks (64, GELU, LayerNorm)", "None (skip connections)"),
    "Model_6_Baseline":         ("Baseline DL",       "Dense 32-16-1 (ReLU)", "None"),
    "Model_7_Attention":        ("Attention-based",   "MultiHeadAttention (4 heads, key_dim=32) + Dense 64-32", "LayerNorm"),
    "Model_9_Autoencoder":      ("Autoencoder",       "Encoder 64-32-16 + regression head 32-16; loss weights 0.3/0.7", "Bottleneck (dim=16)"),
    "Model_10_Deep_BN_Dropout": ("Deep BN–Dropout",   "Dense 256-128-64-32-16 (ReLU)", "BatchNorm + Dropout 0.2–0.3"),
    "Model_11_Wide_Deep":       ("Wide–Deep",         "Wide linear branch + Deep 128-64-32-16", "BatchNorm"),
    "Model_12_Ensemble_Dense":  ("Ensemble Dense",    "3 parallel paths (64-32-16 / 128-64 / 96-48-24) + fusion 64-32", "BatchNorm"),
    "Model_13_Residual_SE":     ("Residual SE",       "4 residual SE blocks (128,128,64,64)", "BatchNorm + SE gating"),
    "Model_14_Deep_MLP":        ("Deep MLP",          "Dense 128-64-32-16-1 (ReLU)", "None"),
    "Model_15_Regularized":     ("Regularized DL",    "Dense 256-128-64-32-16 (ReLU)", "L2(0.001) + BatchNorm + Dropout 0.2–0.3"),
}
for code, (factory, lr, special) in NN_FACTORIES.items():
    disp, arch, reg = nn_meta[code]
    hyper_rows.append({
        "Model": disp, "Type": "DL",
        "Hyperparameters": arch,
        "Optimizer": "Adam",
        "Learning_rate": f"{lr:g} (ReduceLROnPlateau: factor 0.5, patience 15, min 1e-7)",
        "Epochs": f"{EPOCHS} (EarlyStopping patience={PATIENCE_ES}, restore best weights)",
        "Batch_size": BATCH,
        "Regularization": reg,
        "N_parameters": count_params(factory)})

hyper_rows.append({
    "Model": "Stacking Ensemble", "Type": "Ensemble",
    "Hyperparameters": ("Level-0: Residual Network, Gradient Boosting, Deep MLP, "
                        "Attention-based, Random Forest (hyperparameters above); "
                        "Level-1 meta-learner: Ridge regression, alpha=1.0"),
    "Optimizer": "-", "Learning_rate": "-", "Epochs": "-", "Batch_size": "-",
    "Regularization": "Ridge L2 (alpha=1.0)", "N_parameters": "sum of base learners"})

hyper_df = pd.DataFrame(hyper_rows)
hyper_df.to_csv(os.path.join(TAB_DIR, "hyperparameters_table.csv"), index=False)
print("\n✅ Hyperparameter disclosure table saved: hyperparameters_table.csv")

# ============================================================
# 9. Computational Cost Analysis
# ============================================================
cost_rows = []
for code, disp, typ in table6_order:
    if code not in train_times:
        continue
    # Inference time on the full test set (average of 5 repetitions)
    cost_rows.append({"Model": disp, "Type": typ,
                      "Training_time_s": round(train_times[code], 2)})
cost_df = pd.DataFrame(cost_rows)
cost_df.to_csv(os.path.join(TAB_DIR, "computational_cost.csv"), index=False)
print("\nCOMPUTATIONAL COST (hold-out training):")
print(cost_df.to_string(index=False))

# ============================================================
# 10. FIGURES — all saved in revision_outputs/figures/ (300 dpi)
#     Article-style Figures 5, 6, 7 and 8 are regenerated with a
#     SINGLE consistent Train/Test color code,
#     plus the new revision figures figR1–figR4.
# ============================================================
COL_TRAIN = "#4C72B0"     # consistent color for 'Train' in ALL panels
COL_TEST  = "#C44E52"     # consistent color for 'Test'  in ALL panels

model_labels = metrics_df['Model'].tolist()
xpos  = np.arange(len(metrics_df))
width = 0.38

# ------------------------------------------------------------
# FIGURE 5 (article) — Error-based performance comparison
# Train vs Test MSE (left) and MAE (right), SAME colors/legend
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(18, 6))
axes[0].bar(xpos - width/2, metrics_df['Train_MSE'], width,
            label='Train', color=COL_TRAIN, edgecolor='black', alpha=0.9)
axes[0].bar(xpos + width/2, metrics_df['Test_MSE'], width,
            label='Test', color=COL_TEST, edgecolor='black', alpha=0.9)
axes[0].set_yscale('log')
axes[0].set_ylabel("MSE (log scale)", fontsize=12, fontweight='bold')
axes[0].set_title("(a) Training vs Testing MSE", fontsize=13, fontweight='bold')
axes[1].bar(xpos - width/2, metrics_df['Train_MAE'], width,
            label='Train', color=COL_TRAIN, edgecolor='black', alpha=0.9)
axes[1].bar(xpos + width/2, metrics_df['Test_MAE'], width,
            label='Test', color=COL_TEST, edgecolor='black', alpha=0.9)
axes[1].set_yscale('log')
axes[1].set_ylabel("MAE (log scale)", fontsize=12, fontweight='bold')
axes[1].set_title("(b) Training vs Testing MAE", fontsize=13, fontweight='bold')
for ax in axes:
    ax.set_xticks(xpos)
    ax.set_xticklabels(model_labels, rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
fig.suptitle("Figure 5 — Error-based performance comparison of predictive models",
             fontsize=14, fontweight='bold')
plt.tight_layout()
save_fig(fig, "fig5_error_comparison.png")

# ------------------------------------------------------------
# FIGURE 6 (article) — Training–testing error consistency and
# generalization assessment (Train MSE vs Test MSE, log–log)
# Points on the diagonal = perfectly consistent train/test errors
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 8))
cmap = plt.cm.tab20(np.linspace(0, 1, len(metrics_df)))
for i, (_, r) in enumerate(metrics_df.iterrows()):
    ax.scatter(r['Train_MSE'], r['Test_MSE'], s=90, color=cmap[i],
               edgecolors='black', linewidths=0.6, zorder=3, label=r['Model'])
lims = [min(metrics_df['Train_MSE'].min(), metrics_df['Test_MSE'].min()) * 0.5,
        max(metrics_df['Train_MSE'].max(), metrics_df['Test_MSE'].max()) * 2.0]
ax.plot(lims, lims, 'k--', lw=1.4, label='Test = Train (consistency line)')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Training MSE (log scale)", fontsize=12, fontweight='bold')
ax.set_ylabel("Testing MSE (log scale)", fontsize=12, fontweight='bold')
ax.set_title("Figure 6 — Training–testing error consistency and\n"
             "generalization assessment of predictive models",
             fontsize=13, fontweight='bold')
ax.grid(alpha=0.3, which='both'); ax.set_axisbelow(True)
ax.legend(fontsize=7.5, loc='upper left', ncol=2, framealpha=0.9)
plt.tight_layout()
save_fig(fig, "fig6_error_consistency.png")

# ------------------------------------------------------------
# FIGURE 7 (article) — (a) Train/Test R² across models
#                      (b) Overfitting analysis: R² train–test gap
# ------------------------------------------------------------
metrics_df['R2_gap'] = (metrics_df['Train_R2'] - metrics_df['Test_R2']).abs()
fig, axes = plt.subplots(1, 2, figsize=(18, 6))
axes[0].bar(xpos - width/2, metrics_df['Train_R2'], width,
            label='Train R²', color=COL_TRAIN, edgecolor='black', alpha=0.9)
axes[0].bar(xpos + width/2, metrics_df['Test_R2'], width,
            label='Test R²', color=COL_TEST, edgecolor='black', alpha=0.9)
r2_lo = min(metrics_df['Train_R2'].min(), metrics_df['Test_R2'].min())
axes[0].set_ylim(max(0.0, r2_lo - 0.002), 1.0005)
axes[0].set_ylabel("R²", fontsize=12, fontweight='bold')
axes[0].set_title("(a) Comparison of training and testing R² scores across models",
                  fontsize=12, fontweight='bold')
axes[0].set_xticks(xpos)
axes[0].set_xticklabels(model_labels, rotation=45, ha='right', fontsize=9)
axes[0].legend(fontsize=11)
axes[0].yaxis.grid(True, alpha=0.3); axes[0].set_axisbelow(True)

gap_sorted = metrics_df.sort_values('R2_gap')
colors_gap = ['#2E7D32' if i == 0 else '#77AC30' if i < 3 else '#D95319'
              for i in range(len(gap_sorted))]
axes[1].bar(gap_sorted['Model'], gap_sorted['R2_gap'],
            color=colors_gap, edgecolor='black', alpha=0.9)
axes[1].set_yscale('log')
axes[1].set_ylabel("|R² train − R² test| (log scale)", fontsize=12, fontweight='bold')
axes[1].set_title("(b) Overfitting analysis based on the R² train–test gap\n"
                  "(smaller = better generalization)", fontsize=12, fontweight='bold')
axes[1].set_xticklabels(gap_sorted['Model'], rotation=45, ha='right', fontsize=9)
axes[1].yaxis.grid(True, alpha=0.3, which='both'); axes[1].set_axisbelow(True)
fig.suptitle("Figure 7 — Stability and generalization behavior",
             fontsize=14, fontweight='bold')
plt.tight_layout()
save_fig(fig, "fig7_r2_stability_and_gap.png")

# ------------------------------------------------------------
# FIGURE 8 (article) — Overall generalization performance
# comparison (Train vs Test R², zoomed scale, all 15 models)
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(xpos - width/2, metrics_df['Train_R2'], width, label='Train R²',
       color=COL_TRAIN, edgecolor='black', alpha=0.9)
ax.bar(xpos + width/2, metrics_df['Test_R2'], width, label='Test R²',
       color=COL_TEST, edgecolor='black', alpha=0.9)
ax.set_ylim(max(0.0, r2_lo - 0.001), 1.0003)
ax.set_ylabel("R²", fontsize=12, fontweight='bold')
ax.set_title("Figure 8 — Overall generalization performance comparison "
             "of the 15 ML/DL models", fontsize=14, fontweight='bold')
ax.set_xticks(xpos)
ax.set_xticklabels(model_labels, rotation=45, ha='right', fontsize=9)
ax.legend(fontsize=11)
ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
# annotate the best test R² (6 decimals) to link with revised Table 6
best_i = int(metrics_df['Test_R2'].idxmax())
ax.annotate(f"best Test R² = {metrics_df.loc[best_i, 'Test_R2']:.6f}",
            xy=(best_i + width/2, metrics_df.loc[best_i, 'Test_R2']),
            xytext=(best_i, r2_lo + 0.0005), fontsize=9, ha='center',
            arrowprops=dict(arrowstyle='->', lw=1))
plt.tight_layout()
save_fig(fig, "fig8_generalization_overall.png")

# ------------------------------------------------------------
# Fig. R1 — Hold-out Test MSE ranking (all 15 models)
# ------------------------------------------------------------
ranked = metrics_df.sort_values("Test_MSE")
fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(ranked['Model'], ranked['Test_MSE'], color='steelblue',
       edgecolor='black', alpha=0.85)
ax.set_yscale('log')
ax.set_ylabel("Test MSE (log scale)", fontsize=12, fontweight='bold')
ax.set_title("Hold-out Test MSE — 15 ML/DL Models", fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
plt.tight_layout()
save_fig(fig, "figR1_test_mse_all15.png")

# ------------------------------------------------------------
# Fig. R2 — 5-fold CV: MSE mean ± SD (error bars)
# ------------------------------------------------------------
if RUN_CROSS_VALIDATION:
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(cv_df['Model'], cv_df['CV_MSE_mean'],
           yerr=cv_df['CV_MSE_std'], capsize=4,
           color='steelblue', edgecolor='black', alpha=0.85)
    ax.set_yscale('log')
    ax.set_ylabel("CV MSE (mean ± SD, log scale)", fontsize=12, fontweight='bold')
    ax.set_title(f"Stratified {N_FOLDS}-Fold Cross-Validation — 15 Models",
                 fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
    plt.tight_layout()
    save_fig(fig, "figR2_cv_mse_errorbars.png")

# ------------------------------------------------------------
# Fig. R3 — LOTO: R² per held-out temperature (heatmap)
# ------------------------------------------------------------
if RUN_LOTO_VALIDATION:
    pivot = loto_df.pivot(index="Model", columns="Held_out_T", values="R2")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(pivot.values, cmap='RdYlGn',
                   vmin=pivot.values.min(), vmax=1.0, aspect='auto')
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{t:g} °C" for t in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.4f}",
                    ha='center', va='center', fontsize=8)
    ax.set_title("LOTO Validation — Test R² on Unseen Temperature",
                 fontsize=13, fontweight='bold')
    fig.colorbar(im, ax=ax, label="R²")
    plt.tight_layout()
    save_fig(fig, "figR3_loto_r2_heatmap.png")

# ------------------------------------------------------------
# Fig. R4 — Computational cost: training time per model
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))
cs = cost_df.sort_values("Training_time_s")
ax.barh(cs['Model'], cs['Training_time_s'], color='darkorange',
        edgecolor='black', alpha=0.85)
ax.set_xlabel("Training time (s)", fontsize=12, fontweight='bold')
ax.set_title("Computational Cost — Training Time per Model",
             fontsize=14, fontweight='bold')
ax.grid(axis='x', alpha=0.3); ax.set_axisbelow(True)
plt.tight_layout()
save_fig(fig, "figR4_training_time.png")

# ============================================================
# 11. Final Summary
# ============================================================
print("\n" + "="*70)
print("✅ OUTPUTS — saved in:", os.path.abspath(OUT_DIR))
print("="*70)
print(f"Tables (CSV) in {TAB_DIR}:")
print("  • holdout_metrics.csv               (hold-out, R² at 6 decimals)")
if RUN_CROSS_VALIDATION:
    print("  • cv_results_5fold.csv              (mean ± SD)")
if RUN_LOTO_VALIDATION:
    print("  • loto_validation_results.csv / _summary.csv")
print("  • hyperparameters_table.csv        ")
print("  • computational_cost.csv           ")
print(f"Figures (PNG, 300 dpi) in {FIG_DIR}:")
print("  • fig5_error_comparison.png         (article Figure 5, consistent colors)")
print("  • fig6_error_consistency.png        (article Figure 6)")
print("  • fig7_r2_stability_and_gap.png     (article Figure 7a–b)")
print("  • fig8_generalization_overall.png   (article Figure 8)")
print("  • figR1–figR4 (revision figures: ranking, CV, LOTO, cost)")
print(f"Random seed: {SEED} (numpy, tensorflow, python, sklearn splits)")
print("\n🎉 Evaluation complete!")
