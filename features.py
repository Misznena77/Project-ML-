"""Shared feature logic used by both the training script and the Streamlit app.

Keeping it in one file means the app builds its inputs exactly the same way
the model was trained, so there is no mismatch at prediction time.
"""
import pandas as pd

# Columns the model expects (all known BEFORE the truck leaves the block).
NUMERIC_FEATURES = [
    "road_distance_km",
    "rainfall_mm",
    "harvest_start_hour",
    "departure_hour",
    "wait_before_departure_h",
    "expected_queue_min",
    "ffb_weight_t",
    "truck_capacity_t",
    "truck_age_years",
    "palm_age_years",
    "month",
]
CATEGORICAL_FEATURES = ["road_surface", "terrain", "mill_id"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "ffa_pct"


def _hhmm_to_hour(series):
    """'07:22' -> 7.37"""
    parts = series.str.split(":", expand=True).astype(float)
    return parts[0] + parts[1] / 60


def load_data(data_dir="data"):
    """Load trips and join block and truck attributes."""
    trips = pd.read_csv(f"{data_dir}/trips.csv", parse_dates=["date"])
    blocks = pd.read_csv(f"{data_dir}/blocks.csv")
    trucks = pd.read_csv(f"{data_dir}/trucks.csv")

    df = trips.merge(blocks[["block_id", "palm_age_years", "estate"]], on="block_id", how="left")
    df = df.merge(
        trucks[["truck_id", "age_years"]].rename(columns={"age_years": "truck_age_years"}),
        on="truck_id",
        how="left",
    )
    return df


def build_features(df):
    """Create the model features from the raw trip table."""
    out = df.copy()
    out["harvest_start_hour"] = _hhmm_to_hour(out["harvest_start_time"])
    out["departure_hour"] = _hhmm_to_hour(out["departure_time"])
    out["wait_before_departure_h"] = (out["departure_hour"] - out["harvest_start_hour"]).clip(lower=0)
    # In the historical data this is the actual queue; in the app the user enters an expected value.
    out["expected_queue_min"] = out["mill_queue_min"]
    out["month"] = out["date"].dt.month
    return out
