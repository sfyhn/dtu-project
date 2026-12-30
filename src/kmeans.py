"""
Compute K-Means clustering.

Use best K from kmeans_select_k.py.

Input:  data/ENB2012_data.csv
Output: output/gmm/ENB2012_data_kmeans.csv

Usage:  uv run src/kmeans.py
"""

import os

import polars as pl
import polars.selectors as cs
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

os.makedirs("output/kmeans", exist_ok=True)

N_CLUSTERS = 3  # Use K from kmeans_select_k.py

df = pl.read_csv(
    "data/ENB2012_data.csv",
    schema_overrides={
        "RelativeCompactness": pl.Float64,
        "SurfaceArea": pl.Float64,
        "WallArea": pl.Float64,
        "RoofArea": pl.Float64,
        "OverallHeight": pl.Float64,
        "Orientation": pl.Categorical,  # nominal - exclude for kmeans
        "GlazingArea": pl.Float64,
        "GlazingAreaDistribution": pl.Categorical,  # nominal - exclude for kmeans
        "HeatingLoad": pl.Float64,  # target - exclude from clustering
        "CoolingLoad": pl.Float64,  # target - exclude from clustering
    },
)

X = StandardScaler().fit_transform(
    df.select(cs.numeric() - cs.by_name("HeatingLoad", "CoolingLoad")).to_numpy()
)

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
labels = kmeans.fit_predict(X)

df = df.with_columns(pl.Series("kmeans", labels))

df.write_csv("output/kmeans/ENB2012_data_kmeans.csv")

with pl.Config(
    tbl_formatting="UTF8_FULL_CONDENSED",  # for Markdown, use: ASCII_MARKDOWN
    tbl_cols=-1,
    tbl_width_chars=200,
    float_precision=3,
    tbl_hide_dataframe_shape=True,
):
    print(df.group_by("kmeans").len().sort("kmeans"))
    print(df.group_by("kmeans").agg(cs.numeric().mean()).sort("kmeans"))
