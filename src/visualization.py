"""
Creates histograms, bar plots, scatter plots, and boxplots for Exploratory Data Analysis.

Input:  data/ENB2012_data.csv
Output: PNG files in output/plots/:
        - histogram_<col>.png, boxplot_<col>.png    for each numeric column
        - barplot_<col>.png                         for categoricals with cardinality ≤ MAX_CARDINALITY
        - scatter_<col_x>_vs_<col_y>.png            for each pair of numeric columns

Usage:  uv run src/visualization.py
"""

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
import polars.selectors as cs

MAX_CARDINALITY = 50  # Check results from summary_stats.py
CATEGORICAL = cs.by_dtype(pl.String, pl.Categorical, pl.Enum, pl.Boolean)

os.makedirs("output/plots", exist_ok=True)

df = pl.read_csv(
    "data/ENB2012_data.csv",
    schema_overrides={
        "RelativeCompactness": pl.Float64,
        "SurfaceArea": pl.Float64,
        "WallArea": pl.Float64,
        "RoofArea": pl.Float64,
        "OverallHeight": pl.Float64,
        "Orientation": pl.Categorical,  # nominal
        "GlazingArea": pl.Float64,
        "GlazingAreaDistribution": pl.Categorical,  # nominal
        "HeatingLoad": pl.Float64,
        "CoolingLoad": pl.Float64,
    },
)


numeric_cols = df.select(cs.numeric()).columns
categorical_cols = df.select(CATEGORICAL).columns

# Create histograms and boxplots in one pass
for col in numeric_cols:
    values = df[col].drop_nulls().to_numpy()

    # Cap bin size
    bins = min(len(np.histogram_bin_edges(values, bins="auto")) - 1, 100)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.hist(values, bins=bins, histtype="stepfilled", edgecolor="black", alpha=0.7)
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    fig.savefig(f"output/plots/histogram_{col}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    # ax: Axes
    ax.boxplot(values, tick_labels=[col])
    ax.set_title(f"Boxplot of {col}")
    fig.savefig(f"output/plots/boxplot_{col}.png", dpi=150)
    plt.close(fig)

# Remove high cardinality columns
cardinality = df.select(pl.col(categorical_cols).n_unique()).row(0, named=True)
bar_cols = [col for col, n in cardinality.items() if n <= MAX_CARDINALITY]

# Create bar charts for low-cardinality categoricals
for col in bar_cols:
    counts = (
        df[col]
        .cast(pl.String)
        .fill_null("missing")  # Matplotlib requires all category labels as strings
        .value_counts()
        .sort(["count", col], descending=[True, False])
    )

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.bar(counts[col], counts["count"], edgecolor="black", alpha=0.7)
    ax.set_title(f"Value counts of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", labelrotation=90)
    fig.savefig(f"output/plots/barplot_{col}.png", dpi=150)
    plt.close(fig)

# Sample for scatter plots to reduce render time
sample = df.select(numeric_cols).sample(n=min(20_000, df.height), seed=42)

# Scatter plots for upper-triangle numeric pairs
for i in range(len(numeric_cols)):
    for j in range(i + 1, len(numeric_cols)):
        col_x = numeric_cols[i]
        col_y = numeric_cols[j]

        pair = sample.select([col_x, col_y]).drop_nulls()

        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.scatter(pair[col_x], pair[col_y], alpha=0.7, s=20)
        ax.set_title(f"{col_x} vs {col_y}")
        ax.set_xlabel(col_x)
        ax.set_ylabel(col_y)
        fig.savefig(f"output/plots/scatter_{col_x}_vs_{col_y}.png", dpi=150)
        plt.close(fig)
