"""
Nested cross-validation for pairwise comparison of two classifiers.

Input:  data/ENB2012_data.csv
Output: output/results_classification.log

Usage:  uv run src/pairwise_classification.py
"""

import logging
import os

import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.makedirs("output", exist_ok=True)

logging.basicConfig(
    filename="output/results_classification.log",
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

# Binarize target for use as label
y = (df["HeatingLoad"] > df["HeatingLoad"].median()).cast(pl.Int8).to_numpy()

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
    "baseline": (
        DummyClassifier(strategy="prior"),
        {},
    ),
    "logreg": (
        LogisticRegression(max_iter=5000),
        {"model__C": np.logspace(-3, 3, 13).tolist()},
    ),
    "hgb": (
        HistGradientBoostingClassifier(
            max_iter=3000, early_stopping=True, random_state=0
        ),
        {
            "model__learning_rate": [0.05, 0.1],
            "model__max_leaf_nodes": [15, 31, 63, 127, 255],
            "model__min_samples_leaf": [20, 100],
        },
    ),
}

inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
outer_splits = list(
    outer_cv.split(X, y)  # y is required for stratified sampling
)  # ensures identical folds for paired comparison

fold_scores = {}

for name, (model, param_grid) in models.items():
    pipe = Pipeline([("preproc", preprocessor), ("model", model)])
    search = GridSearchCV(
        pipe,
        param_grid,
        cv=inner_cv,
        scoring="neg_log_loss",
        n_jobs=1,  # keep n_jobs = 1 in inner loop to avoid nested parallelism
    )
    cv_results = cross_validate(
        search,
        X,
        y,
        cv=outer_splits,
        scoring="neg_log_loss",
        n_jobs=-1,  # control parallelism here
    )

    scores = -cv_results["test_score"]
    fold_scores[name] = scores

    log.info(
        f"{name}: log loss = {scores.mean():.4f}  (n={len(y)}, {len(scores)} folds)"
    )

# Paired comparison
model_a, model_b = "logreg", "hgb"
diffs = fold_scores[model_a] - fold_scores[model_b]

log.info(
    f"logloss({model_a}) - logloss({model_b}): Δ = {diffs.mean():.4f} "
    f"(positive → {model_b} better)"
)
log.info(f"Per-fold differences: {np.round(diffs, 4).tolist()}")
