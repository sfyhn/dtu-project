"""
Select K for GMM clustering.

Input:  data/ENB2012_data.csv
Output: output/gmm/gmm_cv_loglik.png

Usage:  uv run src/gmm_select_k.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
import polars.selectors as cs
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("output/gmm", exist_ok=True)

df = pl.read_csv(
    "data/ENB2012_data.csv",
    schema_overrides={
        "RelativeCompactness": pl.Float64,
        "SurfaceArea": pl.Float64,
        "WallArea": pl.Float64,
        "RoofArea": pl.Float64,
        "OverallHeight": pl.Float64,
        "Orientation": pl.Categorical,  # nominal - exclude for gmm
        "GlazingArea": pl.Float64,
        "GlazingAreaDistribution": pl.Categorical,  # nominal - exclude for gmm
        "HeatingLoad": pl.Float64,  # target - exclude from clustering
        "CoolingLoad": pl.Float64,  # target - exclude from clustering
    },
)

X = df.select(cs.numeric() - cs.by_name("HeatingLoad", "CoolingLoad")).to_numpy()

cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)

# Test range of K's
ks = range(1, 11)

scores = [
    cross_val_score(
        make_pipeline(
            StandardScaler(),
            GaussianMixture(n_components=k, random_state=42, n_init=10),
        ),
        X,
        cv=cv,
        # Sum gives log p(X_test); default score() would give the per-sample mean
        scoring=lambda est, X_test, y=None: est.score_samples(X_test).sum(),
    ).mean()
    for k in ks
]

for k, score in zip(ks, scores, strict=True):
    print(f"K={k}: {score:.4f}")

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
ax.plot(ks, scores, marker="o")
ax.set_xlabel("K (number of mixture components)")
ax.set_ylabel("Test log-likelihood")
ax.set_title("GMM CV log-likelihood")
ax.set_xticks(ks)
fig.savefig("output/gmm/gmm_cv_loglik.png", dpi=150)
plt.close(fig)
