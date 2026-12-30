"""
Fit a Gaussian Mixture Model.

Use best K from gmm_select_k.py.

Input:  data/ENB2012_data.csv
Output: output/gmm/ENB2012_data_gmm.csv

Usage:  uv run src/gmm.py
"""

import os

import polars as pl
import polars.selectors as cs
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

os.makedirs("output/gmm", exist_ok=True)

N_COMPONENTS = 3  # K from CV log-likelihood (gmm_select_k.py)

df = pl.read_csv(
    "data/ENB2012_data.csv",
    schema_overrides={
        "RelativeCompactness": pl.Float64,
        "SurfaceArea": pl.Float64,
        "WallArea": pl.Float64,
        "RoofArea": pl.Float64,
        "OverallHeight": pl.Float64,
        "Orientation": pl.Categorical,  # nominal - exclude from gmm
        "GlazingArea": pl.Float64,
        "GlazingAreaDistribution": pl.Categorical,  # nominal - exclude from gmm
        "HeatingLoad": pl.Float64,  # target - exclude from clustering
        "CoolingLoad": pl.Float64,  # target - exclude from clustering
    },
)

features = df.select(cs.numeric() - cs.by_name("HeatingLoad", "CoolingLoad"))

X = StandardScaler().fit_transform(features.to_numpy())

gmm = GaussianMixture(
    n_components=N_COMPONENTS,
    covariance_type="full",
    n_init=10,
    random_state=0,
)
labels = gmm.fit_predict(X)
responsibilities = gmm.predict_proba(X)

df = df.with_columns(
    pl.Series("gmm", labels),
    # Keep the winning responsibility
    pl.Series("gmm_prob", responsibilities.max(axis=1)),
)

df.write_csv("output/gmm/ENB2012_data_gmm.csv")

with pl.Config(
    tbl_formatting="ASCII_MARKDOWN",  # for Markdown, use: ASCII_MARKDOWN UTF8_FULL_CONDENSED
    tbl_cols=-1,
    tbl_width_chars=200,
    float_precision=3,
    tbl_hide_dataframe_shape=True,
):
    print(df.group_by("gmm").len().sort("gmm"))
    print(df.group_by("gmm").agg(cs.numeric().mean()).sort("gmm"))
