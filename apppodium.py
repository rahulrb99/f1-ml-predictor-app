# streamlit run simple_app.py
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import streamlit as st

# ----------------- Paths -----------------
ART_MODEL = r"C:\Users\Rahul\Downloads\archive\xgb_podium_model.json"
ART_ENC   = r"C:\Users\Rahul\Downloads\archive\xgb_encoder.joblib"
ART_META  = r"C:\Users\Rahul\Downloads\archive\xgb_podium_meta.joblib"
CSV_PATH  = r"C:\Users\Rahul\Downloads\archive\driver_race_with_weather_imputed.csv"

# ----------------- Load artifacts -----------------
booster = xgb.Booster(); booster.load_model(ART_MODEL)
pre = joblib.load(ART_ENC)
meta = joblib.load(ART_META)  # {"features": ..., "cat": ..., "num": ..., "threshold": ...}

DEFAULT_FEATURES = meta["features"]
CAT_FEATURES = meta["cat"]
NUM_FEATURES = meta["num"]

# Build feature-name list (robust across sklearn versions)
ohe = pre.named_transformers_["cat"]
cat_names = list(ohe.get_feature_names_out(CAT_FEATURES))
all_feature_names = cat_names + NUM_FEATURES

# ----------------- Load dataset for choices -----------------
df = pd.read_csv(CSV_PATH)

drivers  = sorted(df["driverId"].dropna().unique().tolist())
circuits = sorted(df["circuitId"].dropna().unique().tolist())

# Keep only three simple weather choices.
weather_choices = ["dry", "light rain", "heavy rain"]
valid_buckets = set(str(x).lower() for x in df["weather_bucket"].dropna().unique())
def canonical_weather(w):
    w_l = w.lower()
    # if the exact label exists in data, use it; else fall back to closest simple variant
    if w_l in valid_buckets:
        return w_l
    if "light" in w_l and "rain" in w_l:
        for cand in ["light rain", "drizzle", "light_rain"]:
            if cand in valid_buckets: return cand
    if "heavy" in w_l and "rain" in w_l:
        for cand in ["heavy rain", "rain_heavy", "rain"]:
            if cand in valid_buckets: return cand
    if "dry" in w_l:
        for cand in ["dry", "clear"]:
            if cand in valid_buckets: return cand
    # final fallback: use any one existing bucket
    return next(iter(valid_buckets))

# Defaults for non-UI numeric inputs
MED_TAVG = float(df["tavg"].median())
MED_WSPD = float(df["wspd"].median())
MED_PRCP = float(df["prcp"].median())

# Helper: pick the driver’s most common constructor (mode)
def most_common_constructor_for(driver_id: str):
    subset = df.loc[df["driverId"] == driver_id, "constructorId"]
    if subset.empty:
        return df["constructorId"].mode().iat[0]
    return subset.mode().iat[0]

# ----------------- Streamlit UI -----------------
st.set_page_config(page_title="F1 Podium Predictor", layout="centered")
st.title("🏁 F1 Podium Probability")

col1, col2 = st.columns(2)
with col1:
    driver  = st.selectbox("Driver", drivers)
with col2:
    circuit = st.selectbox("Circuit", circuits)

weather = st.selectbox("Expected Weather", weather_choices)
grid = st.number_input("Qualifying position (1 = pole)", min_value=1, max_value=30, value=5, step=1)

if st.button("Predict Podium %"):
    constructor = most_common_constructor_for(driver)
    weather_bucket = canonical_weather(weather)

    # Prepare one-row input (keeps features exactly as trained)
    X_one = pd.DataFrame([{
        "driverId": driver,
        "constructorId": constructor,
        "circuitId": circuit,
        "weather_bucket": weather_bucket,
        "grid": int(grid),
        "tavg": MED_TAVG,
        "wspd": MED_WSPD,
        "prcp": MED_PRCP
    }], columns=DEFAULT_FEATURES)

    # Encode and predict
    X_one_enc = pre.transform(X_one)
    dm_one = xgb.DMatrix(X_one_enc, feature_names=all_feature_names)
    proba = float(booster.predict(dm_one, iteration_range=(0, booster.best_iteration + 1))[0])

    st.metric("Podium Probability", f"{proba * 100:.2f} %")
    st.caption(f"(driver={driver}, circuit={circuit}, weather='{weather_bucket}', grid={grid})")
