# streamlit run f1_predictor_all.py
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import streamlit as st

# ----------------- Paths -----------------
ARTIFACTS = {
    "Podium": {
        "model": r"C:\Users\Rahul\Downloads\archive\xgb_podium_model.json",
        "meta":  r"C:\Users\Rahul\Downloads\archive\xgb_podium_meta.joblib",
        "enc":   r"C:\Users\Rahul\Downloads\archive\xgb_podium_encoder.joblib",
    },
    "Top 10": {
        "model": r"C:\Users\Rahul\Downloads\archive\xgb_top10_model.json",
        "meta":  r"C:\Users\Rahul\Downloads\archive\xgb_top10_meta.joblib",
        "enc":   r"C:\Users\Rahul\Downloads\archive\xgb_top10_encoder.joblib",
    },
    "Win": {
        "model": r"C:\Users\Rahul\Downloads\archive\xgb_win_model.json",
        "meta":  r"C:\Users\Rahul\Downloads\archive\xgb_win_meta.joblib",
        "enc":   r"C:\Users\Rahul\Downloads\archive\xgb_win_encoder.joblib",
    },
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

# ----------------- Caching loaders per target -----------------
@st.cache_resource(show_spinner=False)
def load_artifacts(target_key: str):
    booster = xgb.Booster()
    booster.load_model(ARTIFACTS[target_key]["model"])
    meta = joblib.load(ARTIFACTS[target_key]["meta"])
    pre  = joblib.load(ARTIFACTS[target_key]["enc"])
    # Compute feature name list from this encoder to match the model
    ohe = pre.named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(meta["cat"]))
    all_feature_names = cat_names + meta["num"]
    # Try to read best_iteration if you saved it during training
    best_iter = None
    try:
        attr = booster.attributes().get("best_iteration")
        if attr is not None:
            best_iter = int(attr)
    except Exception:
        best_iter = None
    return booster, meta, pre, all_feature_names, best_iter

def predict_for_target(driver: str, constructor: str, circuit: str, weather: str, grid: int, target_key: str):
    booster, meta, pre, all_feature_names, best_iter = load_artifacts(target_key)

    # Prepare single-row input with the exact feature order used at training
    X_one = pd.DataFrame([{
        "driverId": driver,
        "constructorId": constructor,
        "circuitId": circuit,
        "weather_bucket": weather,
        "grid": int(grid),
        "tavg": MED_TAVG,
        "wspd": MED_WSPD,
        "prcp": MED_PRCP
    }], columns=meta["features"])

    # Defensive dtypes for categoricals (pre was fit on object/string)
    for col in ["driverId", "constructorId", "circuitId", "weather_bucket"]:
        X_one[col] = X_one[col].astype(str)

    X_one_enc = pre.transform(X_one)
    dm_one = xgb.DMatrix(X_one_enc, feature_names=all_feature_names)

    if best_iter is not None:
        proba = float(booster.predict(dm_one, iteration_range=(0, best_iter + 1))[0])
    else:
        proba = float(booster.predict(dm_one)[0])

    return proba

# ----------------- Streamlit UI -----------------
st.set_page_config(page_title="F1 Predictions — Podium / Top10 / Win", layout="centered")
st.title("🏎️ F1 Driver Predictions (Podium / Top 10 / Win)")

col1, col2 = st.columns(2)
with col1:
    driver  = st.selectbox("Driver", drivers)
with col2:
    circuit = st.selectbox("Circuit", circuits)

weather = st.selectbox("Expected Weather", weather_choices)
grid = st.number_input("Qualifying position (1 = pole)", min_value=1, max_value=30, value=5, step=1)

if st.button("Predict All"):
    constructor = most_common_constructor_for(driver)
    weather_bucket = canonical_weather(weather)

    cols = st.columns(3)
    order = [("Win", "Win %"), ("Podium", "Podium %"), ("Top 10", "Top 10 %")]

    for i, (key, label) in enumerate(order):
        try:
            proba = predict_for_target(driver, constructor, circuit, weather_bucket, grid, key)
            cols[i].metric(label, f"{proba*100:.2f}")
        except Exception as e:
            cols[i].error(f"{label} error")
            st.exception(e)

    st.caption(
        f"(driver={driver}, constructor={constructor}, circuit={circuit}, "
        f"weather='{weather_bucket}', grid={grid})"
    )
