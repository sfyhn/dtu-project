"""
Compute Ward hierarchical clustering and visualize dendrogram.

Input:  data/ENB2012_data.csv
Output: output/hierarchical/ENB2012_data_hierarchical.csv
        output/hierarchical/dendrogram.png

Usage:  uv run src/hierarchical.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
import polars.selectors as cs
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.preprocessing import StandardScaler

os.makedirs("output/hierarchical", exist_ok=True)

N_CLUSTERS = 3  # Adjust after seing the dendrogram

df = pl.read_csv(
    "data/ENB2012_data.csv",
    schema_overrides={
        "RelativeCompactness": pl.Float64,
        "SurfaceArea": pl.Float64,
        "WallArea": pl.Float64,
        "RoofArea": pl.Float64,
        "OverallHeight": pl.Float64,
        "Orientation": pl.Categorical,  # nominal - exclude for hclust
        "GlazingArea": pl.Float64,
        "GlazingAreaDistribution": pl.Categorical,  # nominal - exclude for hclust
        "HeatingLoad": pl.Float64,  # target - exclude from clustering
        "CoolingLoad": pl.Float64,  # target - exclude from clustering
    },
)

X = StandardScaler().fit_transform(
    df.select(cs.numeric() - cs.by_name("HeatingLoad", "CoolingLoad")).to_numpy()
)

linkage_matrix = linkage(X, method="ward")
labels = fcluster(linkage_matrix, t=N_CLUSTERS, criterion="maxclust")

df = df.with_columns(pl.Series("hclust", labels))

df.write_csv("output/hierarchical/ENB2012_data_hierarchical.csv")

with pl.Config(
    tbl_formatting="UTF8_FULL_CONDENSED",  # for Markdown, use: ASCII_MARKDOWN
    tbl_cols=-1,
    tbl_width_chars=200,
    float_precision=3,
    tbl_hide_dataframe_shape=True,
):
    print(df.group_by("hclust").len().sort("hclust"))
    print(df.group_by("hclust").agg(cs.numeric().mean()).sort("hclust"))

# Create dendrogram
fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
dendrogram(
    linkage_matrix,
    truncate_mode="lastp",  # Show the top of the tree
    p=30,
    ax=ax,
    color_threshold=linkage_matrix[
        -(N_CLUSTERS - 1), 2
    ],  # Match colors to fcluster cut
)
ax.set(
    title=f"Ward hierarchical clustering (k={N_CLUSTERS})",
    xlabel="Leaf (cluster size in brackets)",
    ylabel="Merge distance",
)
fig.savefig("output/hierarchical/dendrogram.png", dpi=150)
plt.close(fig)
