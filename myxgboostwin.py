# === XGBoost (podium) with EarlyStopping, threshold tuning, importances ===
# pip install xgboost scikit-learn joblib matplotlib

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt

# -------------------- 1) Load --------------------
CSV_PATH = r"C:\Users\Rahul\Downloads\archive\driver_race_with_weather_imputed.csv"
df = pd.read_csv(CSV_PATH)

# -------------------- 2) Features / Target --------------------
features = ["driverId", "constructorId", "grid", "circuitId",
            "tavg", "wspd", "prcp", "weather_bucket"]
target = "y_win"   # change to y_top10 / y_win for other tasks

X = df[features].copy()
y = df[target].astype(int).copy()

cat_features = ["driverId", "constructorId", "circuitId", "weather_bucket"]
num_features = ["grid", "tavg", "wspd", "prcp"]

# Encoder: OHE for categoricals, passthrough numeric (trees don't need scaling)
pre = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)],
    remainder="passthrough"
)

# -------------------- 3) Split: train/val/test --------------------
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.20, random_state=42, stratify=y_train_full
)

# -------------------- 4) Fit encoder, transform arrays --------------------
X_train_enc = pre.fit_transform(X_train)
X_val_enc   = pre.transform(X_val)
X_test_enc  = pre.transform(X_test)

# Names for importances
ohe = pre.named_transformers_["cat"]
cat_names = list(ohe.get_feature_names_out(cat_features))
all_feature_names = cat_names + num_features

# -------------------- 5) Handle class imbalance --------------------
pos = int((y_train == 1).sum())
neg = int((y_train == 0).sum())
scale_pos_weight = max(1.0, neg / max(1, pos))

# -------------------- 6) Train with xgboost.train (supports early stopping) --------------------
params = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "eta": 0.03,                 # learning_rate
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "lambda": 1.5,               # L2
    "alpha": 0.0,                # L1
    "seed": 42,
    "nthread": -1,
    "scale_pos_weight": float(scale_pos_weight),
}

# DMatrix containers (works with scipy sparse from OneHotEncoder)
dm_train = xgb.DMatrix(X_train_enc, label=y_train, feature_names=all_feature_names)
dm_val   = xgb.DMatrix(X_val_enc,   label=y_val,   feature_names=all_feature_names)
dm_test  = xgb.DMatrix(X_test_enc,                 feature_names=all_feature_names)

num_boost_round = 1200
bst = xgb.train(
    params=params,
    dtrain=dm_train,
    num_boost_round=num_boost_round,
    evals=[(dm_val, "validation")],
    early_stopping_rounds=100,   # ← early stopping in core API
    verbose_eval=False,
)

# -------------------- 7) Evaluate @ default 0.5 --------------------
y_proba = bst.predict(dm_test, iteration_range=(0, bst.best_iteration + 1))
y_pred  = (y_proba >= 0.5).astype(int)

print("\n=== XGBoost (Podium) — default threshold 0.5 ===")
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# -------------------- 8) Threshold tuning for podium class --------------------
def best_threshold(y_true, y_scores):
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        preds = (y_scores >= t).astype(int)
        f1 = f1_score(y_true, preds, pos_label=1)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1

t_opt, f1_opt = best_threshold(y_test, y_proba)
print(f"\nBest threshold: {t_opt:.2f} | Best F1 (class 1): {f1_opt:.3f}")

y_pred_tuned = (y_proba >= t_opt).astype(int)
print("\n=== Tuned threshold results ===")
print(classification_report(y_test, y_pred_tuned))
print("Confusion matrix (tuned):\n", confusion_matrix(y_test, y_pred_tuned))

# -------------------- 9) Feature importances (top 20) --------------------
# Gain-based importance; map dict -> dense vector aligned to all_feature_names
imp_dict = bst.get_score(importance_type="gain")  # keys are feature names from DMatrix
importances = np.array([imp_dict.get(name, 0.0) for name in all_feature_names], dtype=float)
idx = np.argsort(importances)[::-1]
top_k = min(20, len(all_feature_names))

print("\nTop features:")
for i in range(top_k):
    j = idx[i]
    print(f"{i+1:2d}. {all_feature_names[j]:30s} {importances[j]:.4f}")

plt.figure(figsize=(12,6))
plt.bar(range(top_k), importances[idx][:top_k])
plt.xticks(range(top_k), [all_feature_names[j] for j in idx[:top_k]], rotation=90)
plt.title("Top 20 Feature Importances — XGBoost (Podium)")
plt.tight_layout()
plt.show()

# -------------------- 10) Save model + encoder + meta --------------------
# --- Save Top 10 model ---
# --- Save Win model ---
bst.save_model(r"C:\Users\Rahul\Downloads\archive\xgb_win_model.json")
joblib.dump(pre, r"C:\Users\Rahul\Downloads\archive\xgb_win_encoder.joblib")
joblib.dump(
    {"features": features, "cat": cat_features, "num": num_features, "threshold": float(t_opt)},
    r"C:\Users\Rahul\Downloads\archive\xgb_win_meta.joblib"
)


print("\n✅ Saved booster (.json), encoder, and metadata.")
