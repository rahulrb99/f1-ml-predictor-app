# streamlit run f1_predictor_win.py
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import streamlit as st

# ----------------- Paths -----------------
ARTIFACTS = {
    "Win": {
        "model": r"C:\Users\Rahul\Downloads\archive\xgb_win_model.json",
        "meta":  r"C:\Users\Rahul\Downloads\archive\xgb_win_meta.joblib",
        "enc":   r"C:\Users\Rahul\Downloads\archive\xgb_win_encoder.joblib",
    }
}

CSV_PATH = r"C:\Users\Rahul\Downloads\archive\driver_race_with_weather_imputed.csv"

# ----------------- Load dataset -----------------
df = pd.read_csv(CSV_PATH)

drivers  = sorted(df["driverId"].dropna().unique().tolist())
circuits = sorted(df["circuitId"].dropna().unique().tolist())
weather_choices = sorted([str(x) for x in df["weather_bucket"].dropna().unique().tolist()])

MED_TAVG = float(df["tavg"].median())
MED_WSPD = float(df["wspd"].median())
MED_PRCP = float(df["prcp"].median())

def most_common_constructor_for(driver_id: str) -> str:
    subset = df.loc[df["driverId"] == driver_id, "constructorId"]
    if subset.empty:
        return df["constructorId"].mode().iat[0]
    return subset.mode().iat[0]

def canonical_weather(w: str) -> str:
    w = str(w).lower()
    valid_buckets = [str(x).lower() for x in df["weather_bucket"].dropna().unique()]
    s = set(valid_buckets)
    if w in s:
        return w
    if "light" in w and "light rain" in s:
        return "light rain"
    if "heavy" in w and "heavy rain" in s:
        return "heavy rain"
    if "dry" in w and "dry" in s:
        return "dry"
    return valid_buckets[0] if valid_buckets else "dry"

# ----------------- Predictor -----------------
def predict_win(driver: str, constructor: str, circuit: str, weather: str, grid: int) -> float:
    booster = xgb.Booster()
    booster.load_model(ARTIFACTS["Win"]["model"])
    meta = joblib.load(ARTIFACTS["Win"]["meta"])
    pre  = joblib.load(ARTIFACTS["Win"]["enc"])

    DEFAULT_FEATURES = meta["features"]

    ohe = pre.named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(meta["cat"]))
    all_feature_names = cat_names + meta["num"]

    X_one = pd.DataFrame([{
        "driverId": driver,
        "constructorId": constructor,
        "circuitId": circuit,
        "weather_bucket": weather,
        "grid": int(grid),
        "tavg": MED_TAVG,
        "wspd": MED_WSPD,
        "prcp": MED_PRCP
    }], columns=DEFAULT_FEATURES)

    X_one_enc = pre.transform(X_one)
    dm_one = xgb.DMatrix(X_one_enc, feature_names=all_feature_names)

    # Use best_iteration if saved; otherwise fallback
    best_iter = None
    try:
        best_iter_attr = booster.attributes().get("best_iteration")
        if best_iter_attr is not None:
            best_iter = int(best_iter_attr)
    except Exception:
        best_iter = None

    if best_iter is not None:
        proba = float(booster.predict(dm_one, iteration_range=(0, best_iter + 1))[0])
    else:
        proba = float(booster.predict(dm_one)[0])

    return proba

# ----------------- Streamlit UI -----------------
st.set_page_config(page_title="F1 Win Predictor", layout="centered")
st.title("🏆 F1 Driver — Win Prediction")

col1, col2 = st.columns(2)
with col1:
    driver  = st.selectbox("Driver", drivers)
with col2:
    circuit = st.selectbox("Circuit", circuits)

weather = st.selectbox("Expected Weather", weather_choices)
grid = st.number_input("Qualifying position (1 = pole)", min_value=1, max_value=30, value=5, step=1)

if st.button("Predict Win"):
    constructor = most_common_constructor_for(driver)
    weather_bucket = canonical_weather(weather)

    proba = predict_win(driver, constructor, circuit, weather_bucket, grid)

    st.metric("Win %", f"{proba*100:.2f}")
    st.caption(
        f"(driver={driver}, constructor={constructor}, circuit={circuit}, "
        f"weather='{weather_bucket}', grid={grid})"
    )
