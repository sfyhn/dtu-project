# DTU project

## Project description

This repository constains my project work for a Machine Learning course at DTU in 2023. The report with findings and discussions is not included. The intention is not to showcase the actual analysis of a particular dataset, but more to keep the code as a template for future projects. In a rework of this project, I have replaced neural networks with Gradient Boosted Decision Tree models due to their good performance on tabular data.

### Summary of project deliverables

Find a dataset that can be used for regression, classification, and clustering problems.

Perform the following tasks on the data:

1. Exploratory data analysis.
2. Fit a linear regression model to the data.
3. Fit a logistic regression model to the data.
4. Train two regression models and a simple baseline.
    1. Compare all three using cross-validation.
5. Train two classsification models and a simple baseline.
    1. Compare all three using crosss-validation.
6. Perform clustering using K-Means, Gaussian Mixture Model, and Hierarchical models.

## Data

The Energy Efficiency dataset is available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/242/energy+efficiency).

## Setup

Requires `uv`. Install the dependencies from `uv.lock`:

```bash
uv sync
```

## Usage

Run from the project root:

```bash
uv run src/summary_stats.py > output/summary_stats.md   # Output: output/summary_stats.md
uv run src/visualization.py                             # Output: PNG files in output/plots/
uv run src/linear_regression.py                         # Output: output/results_regression.log
uv run src/logistic_regression.py                       # Output: output/results_classification.log
uv run src/pairwise_regression.py                       # Output: output/results_regression.log
uv run src/pairwise_classification.py                   # Output: output/results_classification.log
uv run src/gmm_select_k.py                              # Output: output/gmm/gmm_cv_loglik.png
uv run src/gmm.py                                       # Output: output/gmm/ENB2012_data_gmm.csv
uv run src/hierarchical.py                              # Output:
                                                        # output/hierarchical/ENB2012_data_hierarchical.csv
                                                        # output/hierarchical/dendrogram.png
uv run src/kmeans_select_k.py                           # Output: output/kmeans/kmeans_elbow_plot.png
uv run src/kmeans.py                                    # Output: output/gmm/ENB2012_data_kmeans.csv
```
