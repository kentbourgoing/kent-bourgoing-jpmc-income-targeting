"""Load and clean the Census-Income (KDD) dataset.

This module keeps the data step simple:
- read the header file and raw data file
- clean whitespace and missing-value markers
- rename the weight column
- create the binary income target
- group columns into numeric, categorical, target, and weight

Feature engineering is handled elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .utils import DATA_DIR, snake_case

COLUMNS_FILE = DATA_DIR / "census-bureau.columns"
DATA_FILE = DATA_DIR / "census-bureau.data"

# These columns use integer values, but they behave like category codes.
# Keep them numeric in the dataframe and let downstream code decide how to use them.
INTEGER_CODED_CATEGORICAL = {
    "detailed_industry_recode",
    "detailed_occupation_recode",
    "own_business_or_self_employed",
    "veterans_benefits",
    "year",
}

# Columns that represent real counts or dollar amounts.
TRUE_NUMERIC = {
    "age",
    "wage_per_hour",
    "capital_gains",
    "capital_losses",
    "dividends_from_stocks",
    "num_persons_worked_for_employer",
    "weeks_worked_in_year",
}

TARGET_COL = "income_gt_50k"
WEIGHT_COL = "instance_weight"


@dataclass
class Schema:
    numeric: list[str] = field(default_factory=list)
    integer_coded_categorical: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    target: str = TARGET_COL
    weight: str = WEIGHT_COL

    @property
    def feature_columns(self) -> list[str]:
        return self.numeric + self.integer_coded_categorical + self.categorical


def read_column_names(columns_file: Path = COLUMNS_FILE) -> list[str]:
    """Read the header file and return the column names in order."""
    names: list[str] = []
    with columns_file.open(encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            names.append(snake_case(raw))
    return names


def load_raw(
    data_file: Path = DATA_FILE,
    columns_file: Path = COLUMNS_FILE,
) -> pd.DataFrame:
    """Load the raw data file and apply the header.

    Notes:
    - `?` is treated as missing, which matches the UCI file format.
    - `"Not in universe"` is kept as a normal value because it means the
      question did not apply, not that the value is missing.
    """
    columns = read_column_names(columns_file)
    df = pd.read_csv(
        data_file,
        header=None,
        names=columns,
        na_values=["?"],
        skipinitialspace=True,
        dtype=str,
        keep_default_na=False,
        engine="c",
    )

    # A few fields can still come in as " ?" or empty strings.
    df = df.replace({"?": np.nan, "": np.nan})

    # Strip surrounding whitespace from all string columns.
    for col in df.columns:
        df[col] = df[col].str.strip()

    return df


def _coerce_numeric(df: pd.DataFrame, cols: Iterable[str]) -> None:
    """Convert selected columns to numeric."""
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="raise")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, Schema]:
    """Clean the raw dataframe and return `(clean_df, schema)`.

    Main steps:
    - rename `weight` to `instance_weight`
    - convert the raw label into binary `income_gt_50k`
    - cast numeric columns
    - keep `"Not in universe"` for categorical fields
    - drop exact duplicate rows
    """
    df = df.copy()

    if "weight" in df.columns:
        df = df.rename(columns={"weight": WEIGHT_COL})

    numeric_cols = sorted(TRUE_NUMERIC | {WEIGHT_COL} | INTEGER_CODED_CATEGORICAL)
    _coerce_numeric(df, numeric_cols)

    # The raw label is "- 50000." or "50000+." after trimming spaces.
    label_raw = df["label"].astype(str).str.strip()
    mapping = {"50000+.": 1, "- 50000.": 0}
    unknown = set(label_raw.unique()) - set(mapping)
    if unknown:
        raise ValueError(f"Unexpected label values: {sorted(unknown)!r}")

    df[TARGET_COL] = label_raw.map(mapping).astype("int8")
    df = df.drop(columns=["label"])

    # Remove rows that are exactly identical across all columns.
    # Rows with the same features but different weight or label are kept.
    df = df.drop_duplicates(ignore_index=True)

    categorical_cols = [
        col
        for col in df.columns
        if col not in numeric_cols and col != TARGET_COL
    ]

    schema = Schema(
        numeric=sorted(TRUE_NUMERIC),
        integer_coded_categorical=sorted(INTEGER_CODED_CATEGORICAL),
        categorical=sorted(categorical_cols),
    )
    return df, schema


def load_clean() -> tuple[pd.DataFrame, Schema]:
    """Load the raw data and return the cleaned dataframe plus schema."""
    return clean(load_raw())