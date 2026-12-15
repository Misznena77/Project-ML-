"""Train a PLACEHOLDER FFA model so the app works before the final model is ready.

Run:  python train_placeholder.py
Output: models/ffa_model.joblib and models/model_info.json

When the ML Engineer hands over the final model, replace models/ffa_model.joblib
with their file. It must be a full sklearn Pipeline (preprocessing + model) that
accepts a DataFrame with the columns listed in features.FEATURES.
"""
import json
import time

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, build_features, load_data

df = build_features(load_data("data"))
X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocess = ColumnTransformer(
    [
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)
model = Pipeline(
    [
        ("preprocess", preprocess),
        ("model", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)),
    ]
)

start = time.time()
model.fit(X_train, y_train)
train_seconds = time.time() - start

pred = model.predict(X_test)
metrics = {
    "model_name": "HistGradientBoostingRegressor (placeholder)",
    "MAE": round(mean_absolute_error(y_test, pred), 4),
    "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 4),
    "R2": round(r2_score(y_test, pred), 4),
    "train_seconds": round(train_seconds, 2),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "features": FEATURES,
}

joblib.dump(model, "models/ffa_model.joblib")
with open("models/model_info.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))
