"""
Select K for K-Means clustering.

Input:  data/ENB2012_data.csv
Output: output/kmeans/kmeans_elbow_plot.png

Usage:  uv run src/kmeans_select_k.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
import polars.selectors as cs
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

os.makedirs("output/kmeans", exist_ok=True)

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

# Test range of K's
ks = range(1, 11)
inertias = [
    KMeans(n_clusters=k, random_state=42, n_init=10).fit(X).inertia_ for k in ks
]

for k, inertia in zip(ks, inertias, strict=True):
    print(f"K={k}: {inertia:.1f}")

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
ax.plot(ks, inertias, marker="o")
ax.set_xlabel("K")
ax.set_ylabel("Sum-Of-Squares Error")
ax.set_title("Elbow plot for K-Means")
ax.set_xticks(ks)
fig.savefig("output/kmeans/kmeans_elbow_plot.png", dpi=150)
plt.close(fig)
