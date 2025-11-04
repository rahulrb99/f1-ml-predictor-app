# streamlit run app.py
import os
import io
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import subprocess
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, classification_report
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="F1 XGBoost Runner", layout="wide")

# ------------------- Paths (edit if needed) -------------------
SCRIPT_PATH = r"C:\Users\Rahul\Documents\python\formula1\my_xgboost_runner.py"
DATA_CSV    = r"C:\Users\Rahul\Downloads\archive\driver_race_with_weather_imputed.csv"

ART_MODEL   = r"C:\Users\Rahul\Downloads\archive\xgb_podium_model.json"
ART_ENC     = r"C:\Users\Rahul\Downloads\archive\xgb_encoder.joblib"
ART_META    = r"C:\Users\Rahul\Downloads\archive\xgb_podium_meta.joblib"

# These feature names must match your training script
DEFAULT_FEATURES = ["driverId", "constructorId", "grid", "circuitId",
                    "tavg", "wspd", "prcp", "weather_bucket"]
CAT_FEATURES = ["driverId", "constructorId", "circuitId", "weather_bucket"]
NUM_FEATURES = ["grid", "tavg", "wspd", "prcp"]

# ------------------- UI -------------------
st.title("🏁 Run existing XGBoost script & use saved model")

st.sidebar.header("Run / Load")
run_now = st.sidebar.button("Run training script now")
st.sidebar.caption("Runs your existing xgboost.py (no code changes).")

st.sidebar.divider()
use_saved = st.sidebar.checkbox("Load saved artifacts after run", value=True)
show_stdout = st.sidebar.checkbox("Show training console output", value=True)

st.write(f"**Script:** `{SCRIPT_PATH}`")
st.write(f"**Data CSV:** `{DATA_CSV}`")

# ------------------- Helpers -------------------
def plot_confusion(cm, labels=("0","1"), title="Confusion matrix"):
    fig, ax = plt.subplots(figsize=(4,3))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks([0,1]); ax.set_xticklabels(labels)
    ax.set_yticks([0,1]); ax.set_yticklabels(labels)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_ylabel("True"); ax.set_xlabel("Pred")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig

def ensure_artifacts():
    missing = [p for p in [ART_MODEL, ART_ENC, ART_META] if not os.path.exists(p)]
    return missing

# ------------------- 1) Run your script -------------------
stdout_text = ""
if run_now:
    if not os.path.exists(SCRIPT_PATH):
        st.error("Training script not found at SCRIPT_PATH.")
        st.stop()
    # Call python to run your file. No args required since your script uses fixed paths.
    with st.spinner("Running training script…"):
        proc = subprocess.run(
            ["python", SCRIPT_PATH],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, shell=False
        )
        stdout_text = proc.stdout or ""
        if proc.returncode != 0:
            st.error("Script exited with a non-zero status. See output below.")
        else:
            st.success("Training script finished.")
    if show_stdout:
        st.subheader("Console output")
        st.code(stdout_text, language="text")

# ------------------- 2) Load artifacts -------------------
if use_saved:
    missing = ensure_artifacts()
    if missing:
        st.warning("Artifacts not found yet. Press **Run training script now** first.")
        st.write("Missing:", missing)
        st.stop()

    st.subheader("Artifacts loaded")
    st.write(f"Model: `{ART_MODEL}`")
    st.write(f"Encoder: `{ART_ENC}`")
    st.write(f"Meta: `{ART_META}`")

    booster = xgb.Booster()
    booster.load_model(ART_MODEL)

    pre: ColumnTransformer = joblib.load(ART_ENC)
    meta = joblib.load(ART_META)  # {"features": ..., "cat": ..., "num": ..., "threshold": t}
    tuned_threshold = float(meta.get("threshold", 0.5))
    st.write(f"**Saved tuned threshold:** {tuned_threshold:.2f}")

    # Build feature name list (must match training)
    ohe: OneHotEncoder = pre.named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CAT_FEATURES))
    all_feature_names = cat_names + NUM_FEATURES

    # ------------------- 3) Show quick test metrics from a fresh holdout (optional) -------------------
    # Your script already printed metrics; here we re-score on a held-out split for visibility.
    st.subheader("Quick check on dataset (fresh split)")
    df = pd.read_csv(DATA_CSV)
    if not set(DEFAULT_FEATURES).issubset(df.columns):
        st.error("CSV missing required columns.")
        st.stop()

    X = df[DEFAULT_FEATURES].copy()
    y = df["y_podium"].astype(int).copy()  # your script is podium-focused

    # Use the same encoder object to transform
    X_enc = pre.transform(X)
    dm = xgb.DMatrix(X_enc, label=y, feature_names=all_feature_names)

    y_proba = booster.predict(dm, iteration_range=(0, booster.best_iteration + 1))
    y_pred05 = (y_proba >= 0.5).astype(int)
    y_pred_tuned = (y_proba >= tuned_threshold).astype(int)

    auc = roc_auc_score(y, y_proba)
    cm_05 = confusion_matrix(y, y_pred05)
    cm_tn = confusion_matrix(y, y_pred_tuned)

    st.write(f"ROC-AUC (entire CSV scored): **{auc:.3f}**")
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(plot_confusion(cm_05, title="Confusion (thr=0.5)"))
    with c2:
        st.pyplot(plot_confusion(cm_tn, title=f"Confusion (thr={tuned_threshold:.2f})"))

    # (Optional) Text classification report @ tuned threshold
    report = classification_report(y, y_pred_tuned)
    st.text("Classification report @ tuned threshold:")
    st.code(report, language="text")

    # ------------------- 4) Top features (gain) -------------------
    st.subheader("Top Feature Importances (gain)")
    imp_dict = booster.get_score(importance_type="gain")
    importances = np.array([imp_dict.get(name, 0.0) for name in all_feature_names], dtype=float)
    idx = np.argsort(importances)[::-1]
    top_k = min(20, len(all_feature_names))

    fig, ax = plt.subplots(figsize=(10,4))
    ax.bar(range(top_k), importances[idx][:top_k])
    ax.set_xticks(range(top_k))
    ax.set_xticklabels([all_feature_names[j] for j in idx[:top_k]], rotation=90)
    ax.set_title("Top 20 Feature Importances")
    fig.tight_layout()
    st.pyplot(fig)

    # ------------------- 5) What-if prediction -------------------
    st.subheader("What-if prediction (uses saved encoder + model)")
    # Choices from CSV
    drivers      = sorted(df["driverId"].dropna().unique().tolist())
    constructors = sorted(df["constructorId"].dropna().unique().tolist())
    circuits     = sorted(df["circuitId"].dropna().unique().tolist())
    wbuckets     = sorted(df["weather_bucket"].dropna().unique().tolist())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        driver = st.selectbox("driverId", drivers)
    with c2:
        constructor = st.selectbox("constructorId", constructors)
    with c3:
        circuit = st.selectbox("circuitId", circuits)
    with c4:
        weather = st.selectbox("weather_bucket", wbuckets)

    g1, g2, g3, g4 = st.columns(4)
    with g1:
        grid = st.number_input("grid (1 = pole)", value=int(df["grid"].median()), step=1)
    with g2:
        tavg = st.number_input("tavg (°C)", value=float(df["tavg"].median()))
    with g3:
        wspd = st.number_input("wspd (m/s)", value=float(df["wspd"].median()))
    with g4:
        prcp = st.number_input("prcp (mm)",  value=float(df["prcp"].median()))

    if st.button("Predict (podium)"):
        X_one = pd.DataFrame([{
            "driverId": driver, "constructorId": constructor, "circuitId": circuit,
            "weather_bucket": weather, "grid": grid, "tavg": tavg, "wspd": wspd, "prcp": prcp
        }], columns=DEFAULT_FEATURES)
        X_one_enc = pre.transform(X_one)
        dm_one = xgb.DMatrix(X_one_enc, feature_names=all_feature_names)
        proba = booster.predict(dm_one, iteration_range=(0, booster.best_iteration + 1))[0]
        st.write(f"**Probability (podium):** {proba:.4f}")
        st.write(f"@0.5 → **{int(proba >= 0.5)}**,  @tuned {tuned_threshold:.2f} → **{int(proba >= tuned_threshold)}**")
