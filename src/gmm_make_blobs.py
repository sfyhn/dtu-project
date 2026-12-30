"""
Select K for GMM clustering using synthetic data.

Input:  data/ENB2012_data.csv
Output: output/gmm/gmm_cv_loglik_synthetic.png

Usage:  uv run src/gmm_make_blobs.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("output/gmm", exist_ok=True)

# Continuous data with 3 true clusters
X = make_blobs(
    n_samples=300, centers=3, n_features=2, cluster_std=0.7, random_state=42
)[0]

cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)

# Test range of K's
k_range = range(1, 11)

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
    for k in k_range
]

for k, score in zip(k_range, scores, strict=True):
    print(f"K={k}: {score:.4f}")

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
ax.plot(k_range, scores, marker="o")
ax.set_xlabel("K (number of mixture components)")
ax.set_ylabel("Test log-likelihood")
ax.set_title("GMM CV log-likelihood (synthetic data with 3 true clusters)")
ax.set_xticks(k_range)
fig.savefig("output/gmm/gmm_cv_loglik_synthetic.png", dpi=150)
plt.close(fig)
