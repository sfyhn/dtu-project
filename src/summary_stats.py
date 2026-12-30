"""
Summary statistics and cardinality assessment in Polars.

Input:  data/ENB2012_data.csv
Output: output/summary_stats.md

Usage:  uv run src/summary_stats.py > output/summary_stats.md
"""

import polars as pl
import polars.selectors as cs

CATEGORICAL = cs.by_dtype(pl.String, pl.Categorical, pl.Enum, pl.Boolean)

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

n_rows = df.height

n_duplicate_rows = n_rows - df.n_unique()

# Summary statistics
numeric_summary = pl.concat(
    (
        df.select(
            column=pl.lit(col),
            dtype=pl.lit(str(df.schema[col])),
            null=pl.col(col).null_count(),
            mean=pl.col(col).mean(),
            std=pl.col(col).std(),
            min=pl.col(col).min(),
            p25=pl.col(col).quantile(0.25, "linear"),
            p50=pl.col(col).quantile(0.50, "linear"),
            p75=pl.col(col).quantile(0.75, "linear"),
            max=pl.col(col).max(),
            n_unique=pl.col(col).n_unique(),
        )
        for col in df.select(cs.numeric()).columns
    ),
    how="vertical_relaxed",  # Allow Polars to upcast to common dtype
)

# Cardinality assessment
categorical_cols = df.select(CATEGORICAL).columns

if categorical_cols:
    cardinality_summary = pl.concat(
        df.select(
            column=pl.lit(col),
            dtype=pl.lit(str(df.schema[col])),
            null=pl.col(col).null_count(),
            n_unique=pl.col(col).n_unique(),
            card_ratio=pl.col(col).n_unique() / pl.col(col).count(),
        )
        for col in df.select(CATEGORICAL).columns
    )

# Temporal assessment
temporal_cols = df.select(cs.temporal()).columns

if temporal_cols:
    temporal_summary = pl.concat(
        df.select(
            column=pl.lit(col),
            dtype=pl.lit(str(df.schema[col])),
            null=pl.col(col).null_count(),
            n_unique=pl.col(col).n_unique(),
            card_ratio=pl.col(col).n_unique() / pl.col(col).count(),
            min=pl.col(col).min().cast(pl.String),  # temporals have no common dtype
            max=pl.col(col).max().cast(pl.String),
        )
        for col in df.select(cs.temporal()).columns
    )


with pl.Config(
    tbl_formatting="ASCII_MARKDOWN",
    tbl_cols=-1,
    tbl_rows=-1,
    tbl_width_chars=200,
    float_precision=3,
    tbl_hide_dataframe_shape=True,
    tbl_hide_column_data_types=True,
):
    print("# Summary statistics\n")
    print(
        f"Duplicate rows: {n_duplicate_rows} of {n_rows} "
        f"({n_duplicate_rows / n_rows * 100:.2f}%)"
    )
    print("\nNUMERIC SUMMARY:\n")
    print(numeric_summary)
    if categorical_cols:
        print("\nCATEGORICAL SUMMARY:\n")
        print(cardinality_summary)
    if temporal_cols:
        print("\nTEMPORAL SUMMARY:\n")
        print(temporal_summary)
