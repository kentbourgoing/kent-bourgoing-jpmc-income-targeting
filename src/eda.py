"""Reusable EDA helpers.

These functions return pandas tables that are mainly used in the notebook.
`run()` is a simple driver that writes a standard set of CSV tables and PNG
figures under `outputs/` for the final report.

Run from the project root:

    python -m src.eda
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_prep import TARGET_COL, WEIGHT_COL, Schema, load_clean
from .utils import FIG_DIR, TAB_DIR, ensure_dirs

NOT_IN_UNIVERSE = "Not in universe"


def data_dictionary(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Return one row per column with basic metadata."""
    rows = []
    for col in df.columns:
        role = (
            "target"
            if col == TARGET_COL
            else "weight"
            if col == WEIGHT_COL
            else "numeric"
            if col in schema.numeric
            else "int_coded_categorical"
            if col in schema.integer_coded_categorical
            else "categorical"
        )
        series = df[col]
        example = series.dropna().iloc[0] if series.notna().any() else None
        rows.append(
            {
                "column": col,
                "role": role,
                "dtype": str(series.dtype),
                "n_unique": int(series.nunique(dropna=True)),
                "n_missing": int(series.isna().sum()),
                "pct_missing": round(100 * series.isna().mean(), 3),
                "example_value": example,
            }
        )
    return pd.DataFrame(rows)


def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize true missing values and 'Not in universe' separately."""
    n = len(df)
    missing = df.isna().sum()
    not_in_universe = (df.astype(object) == NOT_IN_UNIVERSE).sum()

    out = pd.DataFrame(
        {
            "n_missing_nan": missing,
            "pct_missing_nan": (100 * missing / n).round(3),
            "n_not_in_universe": not_in_universe,
            "pct_not_in_universe": (100 * not_in_universe / n).round(3),
        }
    )
    out["pct_either"] = (
        out["pct_missing_nan"] + out["pct_not_in_universe"]
    ).round(3)

    return out.sort_values("pct_either", ascending=False)


def target_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return weighted and unweighted target counts."""
    n = len(df)
    unweighted = df[TARGET_COL].value_counts().sort_index()
    weighted = df.groupby(TARGET_COL)[WEIGHT_COL].sum()

    return pd.DataFrame(
        {
            "count": unweighted,
            "pct_unweighted": (100 * unweighted / n).round(3),
            "sum_weight": weighted.round(2),
            "pct_weighted": (100 * weighted / weighted.sum()).round(3),
        }
    )


def numeric_summary(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Return summary stats for the numeric columns."""
    cols = schema.numeric
    desc = df[cols].describe().T[["mean", "std", "min", "50%", "max"]]
    desc = desc.rename(columns={"50%": "median"})
    desc["pct_zero"] = (df[cols] == 0).mean().mul(100).round(3)
    desc["skew"] = df[cols].skew().round(3)

    weights = df[WEIGHT_COL].to_numpy()
    desc["weighted_mean"] = [
        float(np.average(df[col].to_numpy(), weights=weights)) for col in cols
    ]

    return desc.round(3)


def categorical_cardinality(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Return basic cardinality info for categorical columns."""
    rows = []
    for col in schema.categorical:
        top_values = df[col].value_counts(dropna=False).head(3)
        top_text = "; ".join(f"{k!s}={v}" for k, v in top_values.items())
        rows.append(
            {
                "column": col,
                "n_unique": int(df[col].nunique(dropna=True)),
                "pct_not_in_universe": round(
                    100 * (df[col] == NOT_IN_UNIVERSE).mean(), 3
                ),
                "top_3": top_text,
            }
        )
    return pd.DataFrame(rows).sort_values("n_unique", ascending=False)


def target_rate_by_category(
    df: pd.DataFrame,
    col: str,
    min_count: int = 500,
) -> pd.DataFrame:
    """Return weighted and unweighted positive rates by category."""
    grouped = df.groupby(col, dropna=False)
    out = pd.DataFrame(
        {
            "n": grouped.size(),
            "positive_rate_unweighted": grouped[TARGET_COL].mean(),
            "sum_weight": grouped[WEIGHT_COL].sum(),
            "positive_rate_weighted": grouped.apply(
                lambda x: np.average(x[TARGET_COL], weights=x[WEIGHT_COL]),
                include_groups=False,
            ),
        }
    )
    return (
        out[out["n"] >= min_count]
        .sort_values("positive_rate_weighted", ascending=False)
        .round(4)
    )


def duplicates_summary(df: pd.DataFrame) -> dict:
    """Return a small duplicate summary."""
    n_rows = len(df)
    exact = int(df.duplicated().sum())
    ignoring_weight_target = int(
        df.drop(columns=[WEIGHT_COL, TARGET_COL]).duplicated().sum()
    )

    return {
        "rows_total": n_rows,
        "exact_duplicates_all_columns": exact,
        "duplicates_ignoring_weight_and_target": ignoring_weight_target,
    }


# ------------------------------------------------------------------ plotting


def _save_fig(fig: plt.Figure, name: str) -> Path:
    """Save a figure under outputs/figures and close it."""
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_target_distribution(dist: pd.DataFrame) -> Path:
    """Plot the weighted and unweighted target distribution."""
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(dist))
    width = 0.35

    ax.bar(x - width / 2, dist["pct_unweighted"], width, label="Unweighted %")
    ax.bar(x + width / 2, dist["pct_weighted"], width, label="Weighted %")

    ax.set_xticks(x)
    ax.set_xticklabels(["<=50k", ">50k"])
    ax.set_ylabel("% of observations")
    ax.set_title("Target distribution: unweighted vs survey-weighted")
    ax.legend()

    return _save_fig(fig, "target_distribution.png")


def plot_missingness(miss: pd.DataFrame, top: int = 15) -> Path:
    """Plot the columns with the most missingness / not-in-universe values."""
    top_miss = miss.head(top)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top_miss.index[::-1], top_miss["pct_either"][::-1])
    ax.set_xlabel("% rows missing or 'Not in universe'")
    ax.set_title(f"Top {top} columns by missing / not-in-universe share")
    return _save_fig(fig, "missingness_top.png")


def plot_age_by_target(df: pd.DataFrame) -> Path:
    """Plot age distributions by target class."""
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(0, 96, 5)

    for label, color in [(0, "#4C72B0"), (1, "#C44E52")]:
        subset = df.loc[df[TARGET_COL] == label, "age"]
        ax.hist(
            subset,
            bins=bins,
            alpha=0.6,
            label=f"income_gt_50k={label}",
            color=color,
            density=True,
        )

    ax.set_xlabel("Age")
    ax.set_ylabel("Density")
    ax.set_title("Age distribution by income class (unweighted)")
    ax.legend()

    return _save_fig(fig, "age_by_target.png")


def plot_rate_by_category(
    df: pd.DataFrame,
    col: str,
    fname: str,
    top: int = 12,
) -> Path:
    """Plot weighted positive rates for the top categories."""
    rates = target_rate_by_category(df, col).head(top)
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(rates))

    ax.barh(y, rates["positive_rate_weighted"][::-1])
    ax.set_yticks(y)
    ax.set_yticklabels(rates.index[::-1])
    ax.set_xlabel("Weighted P(income > 50k)")
    ax.set_title(f"Top {min(top, len(rates))} {col} categories by weighted positive rate")

    return _save_fig(fig, fname)


def plot_weight_distribution(df: pd.DataFrame) -> Path:
    """Plot the survey-weight distribution."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df[WEIGHT_COL], bins=60, color="#55A868")
    ax.set_xlabel("instance_weight (survey weight)")
    ax.set_ylabel("Row count")
    ax.set_title("Distribution of instance_weight")
    return _save_fig(fig, "weight_distribution.png")


# ------------------------------------------------------------------ driver


def _write_table(df: pd.DataFrame, name: str) -> Path:
    """Save a table under outputs/tables."""
    path = TAB_DIR / name
    df.to_csv(path, index=True)
    return path


def run() -> None:
    """Write the standard EDA tables and figures used in the report."""
    ensure_dirs()
    df, schema = load_clean()

    _write_table(data_dictionary(df, schema).set_index("column"), "data_dictionary.csv")

    miss = missingness_summary(df)
    _write_table(miss, "missingness.csv")

    target = target_distribution(df)
    _write_table(target, "target_distribution.csv")

    _write_table(numeric_summary(df, schema), "numeric_summary.csv")
    _write_table(
        categorical_cardinality(df, schema).set_index("column"),
        "categorical_cardinality.csv",
    )

    for col in [
        "education",
        "major_occupation_code",
        "sex",
        "class_of_worker",
        "marital_stat",
    ]:
        _write_table(target_rate_by_category(df, col), f"target_rate_by_{col}.csv")

    plot_target_distribution(target)
    plot_missingness(miss)
    plot_age_by_target(df)
    plot_rate_by_category(df, "education", "rate_by_education.png")
    plot_rate_by_category(df, "major_occupation_code", "rate_by_major_occupation.png")
    plot_rate_by_category(df, "sex", "rate_by_sex.png", top=10)
    plot_weight_distribution(df)


if __name__ == "__main__":
    run()