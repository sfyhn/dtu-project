"""
Nested cross-validation for pairwise comparison of two regression models.

Input:  data/ENB2012_data.csv
Output: output/results_regression.log

Usage:  uv run src/pairwise_regression.py
"""

import logging
import os

import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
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

preprocessor = ColumnTransformer(
    [
        (
            "numerical",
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
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            ["Orientation", "GlazingAreaDistribution"],
        ),
    ],
    remainder="drop",  # switch to "passthrough" if some columns should flow through untouched
)

models = {
    "baseline": (DummyRegressor(), {}),  # kept as sanity check
    "ridge": (Ridge(), {"model__alpha": np.logspace(-3, 1, 10).tolist()}),
    "hgb": (
        HistGradientBoostingRegressor(
            max_iter=3000, early_stopping=True, random_state=0
        ),
        {
            "model__learning_rate": [0.05, 0.1],
            "model__max_leaf_nodes": [15, 31, 63, 127, 255],
            "model__min_samples_leaf": [20, 100],
        },
    ),
}

inner_cv = KFold(n_splits=10, shuffle=True, random_state=42)
outer_cv = KFold(n_splits=10, shuffle=True, random_state=42)
outer_splits = list(outer_cv.split(X))  # ensures identical folds for paired comparison

fold_scores = {}

for name, (model, param_grid) in models.items():
    pipe = Pipeline([("preproc", preprocessor), ("model", model)])
    regr = TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1
    )
    prefixed_grid = {f"regressor__{k}": v for k, v in param_grid.items()}
    search = GridSearchCV(
        regr,
        prefixed_grid,
        cv=inner_cv,
        scoring="neg_mean_squared_error",
        n_jobs=1,  # keep n_jobs = 1 in inner loop to avoid nested parallelism
    )
    cv_results = cross_validate(
        search,
        X,
        y,
        cv=outer_splits,
        scoring="neg_mean_squared_error",
        n_jobs=-1,  # control parallism here
    )

    scores = -cv_results["test_score"]
    fold_scores[name] = scores

    log.info(f"{name}: MSE = {scores.mean():.3f}  (n={len(y)}, {len(scores)} folds)")
    # f"best params: {search.best_params_}"

# Paired comparison
model_a, model_b = "ridge", "hgb"
diffs = fold_scores[model_a] - fold_scores[model_b]

log.info(
    f"MSE({model_a}) - MSE({model_b}): Δ MSE = {diffs.mean():.3f}, "
    f"(positive → {model_b} better)"
)
log.info(f"Per-fold differences: {np.round(diffs, 4).tolist()}")
