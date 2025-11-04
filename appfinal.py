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

# Build driver name map from CSV columns driverId + driverName
drivers_df = (
    df[["driverId", "driverName"]]
    .dropna()
    .astype({"driverId": str, "driverName": str})
    .drop_duplicates()
)
driver_id_to_name = dict(zip(drivers_df["driverId"], drivers_df["driverName"]))
driver_name_to_id = {v: k for k, v in driver_id_to_name.items()}
driver_names = sorted(driver_name_to_id.keys())

# Build circuit name map from CSV columns circuitId + circuitName
circuits_df = (
    df[["circuitId", "circuitName"]]
    .dropna()
    .astype({"circuitId": str, "circuitName": str})
    .drop_duplicates()
)
circuit_id_to_name = dict(zip(circuits_df["circuitId"], circuits_df["circuitName"]))
circuit_name_to_id = {v: k for k, v in circuit_id_to_name.items()}
circuit_names = sorted(circuit_name_to_id.keys())

# Weather buckets (lowercased to match training)
weather_choices = sorted([str(x).lower() for x in df["weather_bucket"].dropna().unique().tolist()])

# Medians for numeric features
MED_TAVG = float(df["tavg"].median())
MED_WSPD = float(df["wspd"].median())
MED_PRCP = float(df["prcp"].median())

def most_common_constructor_for(driver_id: str) -> str:
    subset = df.loc[df["driverId"].astype(str) == str(driver_id), "constructorId"]
    if subset.empty:
        return df["constructorId"].mode().iat[0]
    return subset.mode().iat[0]

def canonical_weather(w: str) -> str:
    w = str(w).lower()
    valid = [str(x).lower() for x in df["weather_bucket"].dropna().unique()]
    s = set(valid)
    if w in s:
        return w
    if "light" in w and "light rain" in s:
        return "light rain"
    if "heavy" in w and "heavy rain" in s:
        return "heavy rain"
    if "dry" in w and "dry" in s:
        return "dry"
    return valid[0] if valid else "dry"

# ----------------- Caching loaders per target -----------------
@st.cache_resource(show_spinner=False)
def load_artifacts(target_key: str):
    booster = xgb.Booster()
    booster.load_model(ARTIFACTS[target_key]["model"])
    meta = joblib.load(ARTIFACTS[target_key]["meta"])
    pre  = joblib.load(ARTIFACTS[target_key]["enc"])
    # Feature names from THIS encoder (must match training)
    ohe = pre.named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(meta["cat"]))
    all_feature_names = cat_names + meta["num"]
    # Try to read best_iteration if you saved it with set_attr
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

    # Single-row input with exact training feature order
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

    # Ensure categoricals are strings for the OHE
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
    driver_name = st.selectbox("Select Driver", driver_names)
    driver_id = driver_name_to_id[driver_name]  # for model
with col2:
    circuit_name = st.selectbox("Select Circuit", circuit_names)
    circuit_id = circuit_name_to_id[circuit_name]  # for model

weather = st.selectbox("Expected Weather", weather_choices)
grid = st.number_input("Qualifying position (1 = pole)", min_value=1, max_value=30, value=5, step=1)

if st.button("Predict All"):
    constructor = most_common_constructor_for(driver_id)
    weather_bucket = canonical_weather(weather)

    # Show Win first, then Podium, then Top 10
    cols = st.columns(3)
    order = [("Win", "Win %"), ("Podium", "Podium %"), ("Top 10", "Top 10 %")]

    for i, (key, label) in enumerate(order):
        try:
            proba = predict_for_target(driver_id, constructor, circuit_id, weather_bucket, grid, key)
            cols[i].metric(label, f"{proba*100:.2f}")
        except Exception as e:
            cols[i].error(f"{label} error")
            st.exception(e)

    st.caption(
        f"(driver='{driver_name}', constructor={constructor}, circuit='{circuit_name}', "
        f"weather='{weather_bucket}', grid={grid})"
    )
