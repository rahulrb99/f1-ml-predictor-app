# --- Logistic Regression for Podium Prediction ---

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# ---------------------------
# Load your dataset
# ---------------------------
df = pd.read_csv(r"C:\Users\Rahul\Downloads\archive\driver_race_with_weather_imputed.csv")

features = ["driverId", "constructorId", "grid", "circuitId",
            "tavg", "wspd", "prcp", "weather_bucket"]
X = df[features]
y = df["y_top10"]

cat_features = ["driverId", "constructorId", "circuitId", "weather_bucket"]
num_features = ["grid", "tavg", "wspd", "prcp"]

# Encoding categorical vars
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

pre = ColumnTransformer(transformers=[
    ("num", "passthrough", num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
])

# ---------------------------
# Train-test split
# ---------------------------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# ---------------------------
# Build pipeline
# ---------------------------
log_reg = Pipeline(steps=[
    ("pre", pre),
    ("clf", LogisticRegression(max_iter=500, solver="liblinear"))
])

# ---------------------------
# Fit model
# ---------------------------
log_reg.fit(X_train, y_train)

# ---------------------------
# Default threshold 0.5
# ---------------------------
y_proba = log_reg.predict_proba(X_val)[:, 1]
y_pred_default = (y_proba >= 0.5).astype(int)

print("=== Logistic Regression – Default threshold (0.5) ===")
print(classification_report(y_val, y_pred_default))
print("ROC-AUC:", roc_auc_score(y_val, y_proba))
print("Confusion matrix:")
print(confusion_matrix(y_val, y_pred_default))

# ---------------------------
# Find best threshold (max F1 for class 1)
# ---------------------------
from sklearn.metrics import f1_score

thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores = [f1_score(y_val, (y_proba >= t).astype(int)) for t in thresholds]
best_t = thresholds[np.argmax(f1_scores)]
best_f1 = np.max(f1_scores)

print(f"\nBest threshold: {best_t:.2f} | Best F1 (class 1): {best_f1:.3f}")

# ---------------------------
# Tuned threshold
# ---------------------------
y_pred_tuned = (y_proba >= best_t).astype(int)

print("\n=== Tuned threshold results ===")
print(classification_report(y_val, y_pred_tuned))
print("Confusion matrix (tuned):")
print(confusion_matrix(y_val, y_pred_tuned))
