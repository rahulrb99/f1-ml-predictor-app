import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np
from sklearn.metrics import f1_score, classification_report, confusion_matrix

# ---------- LOAD ----------
df = pd.read_csv(r"C:\Users\Rahul\Downloads\archive\driver_race_with_weather_imputed.csv")

# ---------- FEATURES / LABEL ----------
features = ["driverId", "constructorId", "grid", "circuitId", "tavg", "wspd", "prcp", "weather_bucket"]
X = df[features]
y = df["y_podium"]   # podium target

cat_features = ["driverId", "constructorId", "circuitId", "weather_bucket"]
num_features = ["grid", "tavg", "wspd", "prcp"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
])

clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=400,          # a bit larger forest
        max_depth=None,
        random_state=42,
        class_weight="balanced"    # << key change for imbalance
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

clf.fit(X_train, y_train)

# Default 0.5 threshold
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]
print("=== Default threshold (0.5) ===")
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

def best_threshold(y_true, y_scores):
    best_t, best_f1 = 0.5, -1
    for t in np.linspace(0.1, 0.9, 81):
        preds = (y_scores >= t).astype(int)
        f1 = f1_score(y_true, preds, pos_label=1)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1

t_opt, f1_opt = best_threshold(y_test, y_proba)
print(f"Best threshold: {t_opt:.2f} | Best F1 for podiums: {f1_opt:.3f}")

y_pred_tuned = (y_proba >= t_opt).astype(int)
print("\n=== Tuned threshold results ===")
print(classification_report(y_test, y_pred_tuned))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_tuned))