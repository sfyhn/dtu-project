"""
Linear regression for prediction.

Input:  data/ENB2012_data.csv
Output: output/results_regression.log

Usage:  uv run src/linear_regression.py
"""

import logging
import os

import numpy as np
import polars as pl
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.makedirs("output", exist_ok=True)

logging.basicConfig(
    filename="output/results_regression.log",
    filemode="a",
    encoding="utf-8",
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

log.info("─" * 60)

df = pl.read_csv(
    "data/ENB2012_data.csv",
    schema_overrides={
        "RelativeCompactness": pl.Float64,
        "SurfaceArea": pl.Float64,
        "WallArea": pl.Float64,
        "RoofArea": pl.Float64,
        "OverallHeight": pl.Float64,
        "Orientation": pl.Categorical,  # nominal for OHE
        "GlazingArea": pl.Float64,
        "GlazingAreaDistribution": pl.Categorical,  # nominal for OHE
        "HeatingLoad": pl.Float64,
        "CoolingLoad": pl.Float64,
    },
)

X = df.drop(["HeatingLoad", "CoolingLoad"])

y = df["HeatingLoad"].to_numpy()

preprocessor = make_column_transformer(
    (
        StandardScaler(),
        [
            "RelativeCompactness",
            "SurfaceArea",
            "WallArea",
            "RoofArea",
            "OverallHeight",
            "GlazingArea",
        ],
    ),
    (
        OneHotEncoder(handle_unknown="ignore"),
        ["Orientation", "GlazingAreaDistribution"],
    ),
)

model = TransformedTargetRegressor(
    regressor=make_pipeline(preprocessor, LinearRegression()),
    func=np.log1p,
    inverse_func=np.expm1,
)

cv = KFold(n_splits=10, shuffle=True, random_state=42)

y_pred = cross_val_predict(model, X, y, cv=cv)

log.info(f"MAE:  {mean_absolute_error(y, y_pred):,.3f}")
log.info(f"RMSE: {root_mean_squared_error(y, y_pred):,.3f}")
log.info(f"R²:   {r2_score(y, y_pred):.3f}")
