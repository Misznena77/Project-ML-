"""FFB Quality Predictor: Streamlit app (prototype).

Predicts the Free Fatty Acid (FFA %) of a Fresh Fruit Bunch load before the
truck leaves the block, and turns it into a rejection risk level.

Run locally:  streamlit run app.py
"""
import json
import os
from datetime import date, time

import joblib
import pandas as pd
import streamlit as st

from features import FEATURES, build_features, load_data

st.set_page_config(page_title="FFB Quality Predictor", page_icon="🌴", layout="wide")

MODEL_PATH = "models/ffa_model.joblib"
REJECT_MODEL_PATH = "models/reject_model.joblib"  # optional, from the ML Engineer
INFO_PATH = "models/model_info.json"

# Prototype risk bands based on predicted FFA %. Mills typically reject above ~4%.
FFA_REJECT_LIMIT = 4.0
RISK_BANDS = [(2.5, "Low", "green"), (3.0, "Medium", "orange"), (99, "High", "red")]


# ---------- Loading (cached so it only runs once) ----------
@st.cache_resource
def load_model(path):
    return joblib.load(path) if os.path.exists(path) else None


@st.cache_data
def load_tables():
    blocks = pd.read_csv("data/blocks.csv")
    mills = pd.read_csv("data/mills.csv")
    trucks = pd.read_csv("data/trucks.csv")
    trips = build_features(load_data("data"))
    return blocks, mills, trucks, trips


@st.cache_data
def load_info():
    if os.path.exists(INFO_PATH):
        with open(INFO_PATH) as f:
            return json.load(f)
    return {}


ffa_model = load_model(MODEL_PATH)
reject_model = load_model(REJECT_MODEL_PATH)
blocks, mills, trucks, trips = load_tables()
info = load_info()


# ---------- Helpers ----------
def to_hour(t: time) -> float:
    return t.hour + t.minute / 60


def risk_level(ffa):
    for limit, label, colour in RISK_BANDS:
        if ffa < limit:
            return label, colour
    return RISK_BANDS[-1][1], RISK_BANDS[-1][2]


def predict_ffa(row: dict) -> float:
    return float(ffa_model.predict(pd.DataFrame([row])[FEATURES])[0])


# ---------- Sidebar navigation ----------
st.sidebar.title("🌴 FFB Quality Predictor")
page = st.sidebar.radio("Go to", ["Predict", "Insights", "Model results", "About"])
st.sidebar.caption("BSD3523 Machine Learning · Group project prototype")

if ffa_model is None:
    st.error("Model file not found. Run `python train_placeholder.py` first to create models/ffa_model.joblib.")
    st.stop()


# =====================================================================
# PAGE 1: PREDICT
# =====================================================================
if page == "Predict":
    st.title("Predict FFB quality before dispatch")
    st.write(
        "Enter the trip plan. The model estimates the **FFA %** of the load when it reaches the mill, "
        "so the estate can act early: send the load sooner, pick a less busy mill, or avoid heavy rain."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Block and route")
        block_id = st.selectbox("Plantation block", blocks["block_id"])
        b = blocks.set_index("block_id").loc[block_id]
        mill_id = st.selectbox(
            "Destination mill",
            mills["mill_id"],
            index=int(mills.index[mills["mill_id"] == b["mill_id"]][0]),
            format_func=lambda m: f"{m} · {mills.set_index('mill_id').loc[m, 'mill_name']}",
        )
        distance = st.number_input("Road distance (km)", 1.0, 150.0, float(b["road_distance_km"]), 0.5)
        surface = st.selectbox("Road surface", ["paved", "gravel", "earth"],
                               index=["paved", "gravel", "earth"].index(b["road_surface"]))
        terrain = st.selectbox("Terrain", ["flat", "undulating", "hilly"],
                               index=["flat", "undulating", "hilly"].index(b["terrain"]))
        st.caption(f"{b['estate']} · palm age {int(b['palm_age_years'])} years · {b['area_ha']} ha")

    with col2:
        st.subheader("Truck and load")
        truck_id = st.selectbox("Truck", trucks["truck_id"])
        tr = trucks.set_index("truck_id").loc[truck_id]
        st.caption(f"Capacity {tr['capacity_t']} t · age {tr['age_years']} years")
        load_t = st.slider("FFB load (tonnes)", 1.0, float(tr["capacity_t"]),
                           float(tr["capacity_t"]) * 0.9, 0.1)

    with col3:
        st.subheader("Timing and weather")
        trip_date = st.date_input("Trip date", date.today())
        harvest_start = st.time_input("Harvest start", time(7, 30))
        departure = st.time_input("Planned departure", time(11, 0))
        rainfall = st.slider("Rainfall (mm)", 0.0, 80.0, 5.0, 0.5)
        queue = st.slider("Expected mill queue (min)", 0, 180, 30, 5)

    if to_hour(departure) < to_hour(harvest_start):
        st.warning("Departure is earlier than harvest start. Check the times.")

    row = {
        "road_distance_km": distance,
        "rainfall_mm": rainfall,
        "harvest_start_hour": to_hour(harvest_start),
        "departure_hour": to_hour(departure),
        "wait_before_departure_h": max(0.0, to_hour(departure) - to_hour(harvest_start)),
        "expected_queue_min": queue,
        "ffb_weight_t": load_t,
        "truck_capacity_t": float(tr["capacity_t"]),
        "truck_age_years": float(tr["age_years"]),
        "palm_age_years": float(b["palm_age_years"]),
        "month": trip_date.month,
        "road_surface": surface,
        "terrain": terrain,
        "mill_id": mill_id,
    }

    if st.button("Predict quality", type="primary", use_container_width=True):
        ffa = predict_ffa(row)
        label, colour = risk_level(ffa)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted FFA", f"{ffa:.2f} %", f"{ffa - trips['ffa_pct'].mean():+.2f} vs average",
                  delta_color="inverse")
        m2.markdown(f"**Rejection risk**  \n### :{colour}[{label}]")
        if reject_model is not None:
            prob = reject_model.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1]
            m3.metric("Rejection probability", f"{prob:.1%}")
        else:
            m3.metric("Headroom to reject limit", f"{FFA_REJECT_LIMIT - ffa:.2f} %")

        # What-if scenarios: same trip with one thing changed
        st.subheader("What would lower the FFA?")
        scenarios = {
            "Depart 1 hour earlier": {"departure_hour": row["departure_hour"] - 1,
                                      "wait_before_departure_h": max(0, row["wait_before_departure_h"] - 1)},
            "Mill queue halved": {"expected_queue_min": queue / 2},
            "No rain": {"rainfall_mm": 0.0},
            "Paved road": {"road_surface": "paved"},
        }
        results = []
        for name, change in scenarios.items():
            new_ffa = predict_ffa({**row, **change})
            results.append({"Scenario": name, "FFA %": round(new_ffa, 2), "Change": round(new_ffa - ffa, 2)})
        res = pd.DataFrame(results).sort_values("Change")
        st.dataframe(res, hide_index=True, use_container_width=True)
        best = res.iloc[0]
        if best["Change"] < -0.01:
            st.success(f"Best action: **{best['Scenario']}** (FFA {best['Change']:+.2f} %).")

        st.caption("Prototype model. Risk bands: Low < 2.5 %, Medium 2.5 to 3.0 %, High ≥ 3.0 %. "
                   f"Mills usually reject loads above about {FFA_REJECT_LIMIT} % FFA.")


# =====================================================================
# PAGE 2: INSIGHTS
# =====================================================================
elif page == "Insights":
    st.title("Insights from the trip data")
    st.caption(f"{len(trips):,} trips · {trips['date'].min():%d %b %Y} to {trips['date'].max():%d %b %Y}")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Average FFA", f"{trips['ffa_pct'].mean():.2f} %")
    k2.metric("Avg harvest-to-mill", f"{trips['harvest_to_mill_hours'].mean():.1f} h")
    k3.metric("Avg mill queue", f"{trips['mill_queue_min'].mean():.0f} min")
    k4.metric("Rejected batches", f"{trips['batch_rejected_flag'].sum()} ({trips['batch_rejected_flag'].mean():.2%})")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("FFA rises the longer fruit waits")
        binned = trips.assign(hours=trips["harvest_to_mill_hours"].round().clip(upper=14))
        st.line_chart(binned.groupby("hours")["ffa_pct"].mean(), x_label="Harvest-to-mill time (hours)",
                      y_label="Average FFA (%)")
    with c2:
        st.subheader("Heavy rain raises FFA")
        rain = pd.cut(trips["rainfall_mm"], [-0.1, 0, 10, 25, 100],
                      labels=["0 mm", "0–10 mm", "10–25 mm", "> 25 mm"])
        st.bar_chart(trips.groupby(rain, observed=True)["ffa_pct"].mean(), x_label="Rainfall",
                     y_label="Average FFA (%)")

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Average mill queue by hour of arrival")
        arr = trips["mill_arrival_time"].str[:2].astype(int)
        st.bar_chart(trips.groupby(arr)["mill_queue_min"].mean(), x_label="Arrival hour",
                     y_label="Average queue (min)")
    with c4:
        st.subheader("Average FFA by mill")
        by_mill = trips.merge(mills[["mill_id", "mill_name"]], on="mill_id").groupby("mill_name")["ffa_pct"].mean()
        st.bar_chart(by_mill, x_label="Mill", y_label="Average FFA (%)")

    st.info("These charts are placeholders. Replace or add to them with the Data Analyst's final EDA figures.")


# =====================================================================
# PAGE 3: MODEL RESULTS
# =====================================================================
elif page == "Model results":
    st.title("Model results")
    if info:
        st.write(f"**Model in use:** {info.get('model_name', 'unknown')}")
        a, b_, c = st.columns(3)
        a.metric("MAE", info.get("MAE"))
        b_.metric("RMSE", info.get("RMSE"))
        c.metric("R²", info.get("R2"))
        st.caption(f"Trained on {info.get('n_train')} trips, tested on {info.get('n_test')} · "
                   f"training time {info.get('train_seconds')} s")

    st.subheader("Predicted vs actual FFA (sample of 500 trips)")
    sample = trips.sample(500, random_state=1)
    sample = sample.assign(predicted=ffa_model.predict(sample[FEATURES]))
    st.scatter_chart(sample, x="ffa_pct", y="predicted", x_label="Actual FFA (%)", y_label="Predicted FFA (%)")

    st.info("To be updated with the ML Engineer's model comparison table, confusion matrix, "
            "ROC curve and SHAP plots (save them as images in an `assets/` folder and show with `st.image`).")


# =====================================================================
# PAGE 4: ABOUT
# =====================================================================
else:
    st.title("About this project")
    st.markdown(
        """
**Machine Learning-Based Prediction of FFB Rejection and Free Fatty Acid Levels
in Palm Oil Supply Chain Logistics**

**Problem.** Once a fresh fruit bunch is cut, its free fatty acid (FFA) level starts rising.
Delays in loading, travel, rain and mill queues lower oil quality, and poor loads can be rejected.

**What the app does.** Estate managers enter a planned trip and get the predicted FFA % and
a rejection risk level *before* the truck leaves, plus which change would lower FFA the most.

**ESG link.**
- *Environmental:* fewer wasted bunches and fewer wasted truck trips, so less fuel and emissions.
- *Social:* protects the income of estate workers and smallholders.
- *Governance:* data-driven, transparent dispatch decisions.

**Data.** Synthetic FFB logistics dataset (Pahang, Oct 2025 to Sep 2026) provided by the lecturer:
9,748 trips across 60 blocks, 5 mills and 30 trucks.

**Limitation.** Rejections in the dataset are rare (0.35%) and mostly random, so rejection risk
is derived from predicted FFA rather than a separate classifier.
"""
    )
