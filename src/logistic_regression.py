"""
Logistic regression for binary classification, with a grid search of C.

Input:  data/ENB2012_data.csv
Output: output/results_classification.log

Usage:  uv run src/logistic_regression.py
"""

import logging
import os

import numpy as np
import polars as pl
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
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

y = (df["HeatingLoad"] > df["HeatingLoad"].median()).cast(pl.Int8).to_numpy()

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

pipeline = make_pipeline(preprocessor, LogisticRegression(max_iter=1_000))

inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

model = GridSearchCV(
    pipeline,
    # Log-spaced because C acts multiplicatively
    param_grid={"logisticregression__C": np.logspace(-3, 3, 13)},
    scoring="neg_log_loss",
    cv=inner_cv,
    n_jobs=-1,
)

y_prob = cross_val_predict(model, X, y, cv=outer_cv, method="predict_proba")[:, 1]

y_pred = (y_prob >= 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

log.info(f"Accuracy: {accuracy_score(y, y_pred):.3f}")
log.info(f"F1:       {f1_score(y, y_pred):.3f}")
log.info(f"ROC AUC:  {roc_auc_score(y, y_prob):.3f}")
log.info(f"Log loss: {log_loss(y, y_prob):.3f}")
log.info(f"Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")
