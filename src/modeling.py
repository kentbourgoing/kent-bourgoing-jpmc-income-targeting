"""Helpers for the Census-Income classification work.

This module covers:
- the train / validation / test split
- feature flags for skewed money columns
- preprocessing for linear and tree models
- training helpers for logistic regression and HGBT
- final refit on train + validation
- evaluation metrics, including weighted top-decile metrics
- simple interpretation helpers
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, make_scorer, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data_prep import TARGET_COL, WEIGHT_COL, Schema

RANDOM_SEED = 42

SENSITIVE_ATTRS: tuple[str, ...] = (
    "sex",
    "race",
    "hispanic_origin",
    "citizenship",
    "country_of_birth_self",
    "country_of_birth_mother",
    "country_of_birth_father",
)

# Money-like fields with many zeros.
SKEWED_AMOUNT_COLS: tuple[str, ...] = (
    "capital_gains",
    "capital_losses",
    "wage_per_hour",
    "dividends_from_stocks",
)

HAS_FLAGS: tuple[str, ...] = (
    "has_capital_gains",
    "has_capital_losses",
    "has_wage_per_hour",
    "has_dividends",
)

# Census top-code value.
TOPCODE_SENTINEL = 99999
TOPCODE_FLAGS_MAP: dict[str, str] = {
    "capital_gains": "is_topcoded_capital_gains",
    "dividends_from_stocks": "is_topcoded_dividends_from_stocks",
}
TOPCODE_FLAGS: tuple[str, ...] = tuple(TOPCODE_FLAGS_MAP.values())

ALL_FLAG_COLS: tuple[str, ...] = HAS_FLAGS + TOPCODE_FLAGS


# ------------------------------------------------------------------ splits


@dataclass
class Splits:
    train: pd.Index
    val: pd.Index
    test: pd.Index


def make_splits(df: pd.DataFrame, seed: int = RANDOM_SEED) -> Splits:
    """Create a 60/20/20 split, stratified by target and year."""
    strat = df[TARGET_COL].astype(str) + "_" + df["year"].astype(str)
    train_idx, temp_idx = train_test_split(
        df.index,
        train_size=0.6,
        stratify=strat,
        random_state=seed,
        shuffle=True,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=0.5,
        stratify=strat.loc[temp_idx],
        random_state=seed,
        shuffle=True,
    )
    return Splits(train=train_idx, val=val_idx, test=test_idx)


# ------------------------------------------------------------------ features


def add_has_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with simple flags added to the money columns.

    Two kinds of flags are added:
    - has_*: 1 when the amount is greater than 0
    - is_topcoded_*: 1 when the value equals the Census top-code value
    """
    df = df.copy()
    for amount_col, flag_col in zip(SKEWED_AMOUNT_COLS, HAS_FLAGS):
        df[flag_col] = (df[amount_col] > 0).astype("int8")
    for amount_col, flag_col in TOPCODE_FLAGS_MAP.items():
        df[flag_col] = (df[amount_col] == TOPCODE_SENTINEL).astype("int8")
    return df


def feature_columns(schema: Schema, include_sensitive: bool = False) -> list[str]:
    """Return the model feature columns.

    Target, weight, and sensitive fields are excluded by default.
    The returned list also includes the has_* and is_topcoded_* flags.
    """
    excluded: set[str] = {TARGET_COL, WEIGHT_COL}
    if not include_sensitive:
        excluded.update(SENSITIVE_ATTRS)

    base = [
        col
        for col in (*schema.numeric, *schema.integer_coded_categorical, *schema.categorical)
        if col not in excluded
    ]
    return base + list(ALL_FLAG_COLS)


def _categorical_cols(schema: Schema, feature_cols: Iterable[str]) -> list[str]:
    cats = set(schema.integer_coded_categorical) | set(schema.categorical)
    return [col for col in feature_cols if col in cats]


def _numeric_cols(schema: Schema, feature_cols: Iterable[str]) -> list[str]:
    nums = set(schema.numeric)
    return [col for col in feature_cols if col in nums]


# ------------------------------------------------------------------ preprocess


def build_linear_preprocessor(schema: Schema, feature_cols: list[str]) -> ColumnTransformer:
    """Build the sparse preprocessing pipeline for logistic regression.

    - log1p + scale for skewed money columns
    - scale for other numeric columns
    - fill missing + one-hot encode categorical columns
    - pass through the binary flag columns
    """
    num_cols = _numeric_cols(schema, feature_cols)
    skewed = [col for col in num_cols if col in SKEWED_AMOUNT_COLS]
    smooth = [col for col in num_cols if col not in SKEWED_AMOUNT_COLS]
    cat_cols = _categorical_cols(schema, feature_cols)
    flag_cols = [col for col in feature_cols if col in ALL_FLAG_COLS]

    skewed_pipe = Pipeline(
        [
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    smooth_pipe = StandardScaler()
    cat_pipe = Pipeline(
        [
            ("fill", FunctionTransformer(_fill_missing_cat, feature_names_out="one-to-one")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=20,
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("skew", skewed_pipe, skewed),
            ("num", smooth_pipe, smooth),
            ("cat", cat_pipe, cat_cols),
            ("flag", "passthrough", flag_cols),
        ],
        sparse_threshold=1.0,
    )


def _fill_missing_cat(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Fill missing categorical values with the string 'Missing'."""
    df = pd.DataFrame(X).astype(object)
    return df.where(df.notna(), "Missing").astype(str)


def learn_train_categories(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    schema: Schema,
) -> dict[str, list]:
    """Save the category levels seen in the training data.

    This is used so validation and test use the same category levels.
    Values not seen in training become NaN.
    """
    cat_cols = _categorical_cols(schema, feature_cols)
    return {col: pd.Index(df_train[col].dropna().unique()).tolist() for col in cat_cols}


def prepare_for_tree(
    df: pd.DataFrame,
    feature_cols: list[str],
    schema: Schema,
    categories: dict[str, list] | None = None,
) -> pd.DataFrame:
    """Prepare features for HGBT.

    Categorical columns are cast to pandas category dtype.
    If category levels are provided, those exact levels are used.
    """
    X = df[feature_cols].copy()
    for col in _categorical_cols(schema, feature_cols):
        if categories is not None and col in categories:
            X[col] = pd.Categorical(X[col], categories=categories[col])
        else:
            X[col] = X[col].astype("category")
    return X


# ------------------------------------------------------------------ training


def train_logistic(
    X,
    y,
    sample_weight=None,
    C: float = 1.0,
    seed: int = RANDOM_SEED,
) -> LogisticRegression:
    """Fit logistic regression."""
    model = LogisticRegression(
        C=C,
        solver="liblinear",
        dual=False,
        max_iter=2000,
        random_state=seed,
        tol=1e-3,
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


def train_hgbt(
    X,
    y,
    sample_weight=None,
    learning_rate: float = 0.1,
    max_leaf_nodes: int = 31,
    seed: int = RANDOM_SEED,
) -> HistGradientBoostingClassifier:
    """Fit HistGradientBoostingClassifier."""
    model = HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        categorical_features="from_dtype",
        random_state=seed,
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


# ------------------------------------------------------------------ refit


def refit_on_train_val(
    df: pd.DataFrame,
    schema: Schema,
    splits: Splits,
    feat_cols: list[str],
    spec: dict[str, Any],
) -> tuple[Any, Any, pd.Index]:
    """Refit the chosen model on train + validation.

    Works for dummy, logistic regression, and HGBT.
    Returns:
    - the fitted model
    - test features prepared for that model
    - the combined train + validation index
    """
    tv_idx = splits.train.union(splits.val)
    y = df[TARGET_COL].to_numpy()
    w = df[WEIGHT_COL].to_numpy()

    y_tv = y[tv_idx]
    sw_tv = w[tv_idx] if spec.get("weighted", False) else None
    params = spec.get("params", {})

    recipe = spec["recipe"]
    if recipe == "tree":
        tv_cats = learn_train_categories(df.loc[tv_idx], feat_cols, schema)
        X_tv = prepare_for_tree(df.loc[tv_idx], feat_cols, schema, categories=tv_cats)
        X_test = prepare_for_tree(df.loc[splits.test], feat_cols, schema, categories=tv_cats)
    elif recipe == "linear":
        prep = build_linear_preprocessor(schema, feat_cols)
        X_tv = prep.fit_transform(df.loc[tv_idx, feat_cols])
        X_test = prep.transform(df.loc[splits.test, feat_cols])
    else:
        raise ValueError(f"Unknown recipe: {recipe!r}")

    kind = spec["kind"]
    if kind == "hgbt":
        final_model = train_hgbt(X_tv, y_tv, sample_weight=sw_tv, **params)
    elif kind == "lr":
        final_model = train_logistic(X_tv, y_tv, sample_weight=sw_tv, **params)
    elif kind == "dummy":
        final_model = DummyClassifier(strategy="prior").fit(X_tv, y_tv, sample_weight=sw_tv)
    else:
        raise ValueError(f"Unknown kind: {kind!r}")

    return final_model, X_test, tv_idx


# ------------------------------------------------------------------ evaluation


def _top_k_row_mask(scores: np.ndarray, k_frac: float = 0.10) -> np.ndarray:
    """Return a mask for the top-scored rows.

    The number of rows is round(k_frac * n), with a minimum of 1.
    """
    n = len(scores)
    k = max(1, int(round(k_frac * n)))
    order = np.argsort(-scores, kind="stable")[:k]
    mask = np.zeros(n, dtype=bool)
    mask[order] = True
    return mask


def _top_k_weight_mask(
    scores: np.ndarray,
    weights: np.ndarray,
    k_frac: float = 0.10,
) -> np.ndarray:
    """Return a mask for the top weighted-population cutoff.

    Rows are sorted by score, then selected until cumulative weight reaches
    k_frac of the total weight.
    """
    order = np.argsort(-scores, kind="stable")
    cum_weight = np.cumsum(weights[order])
    total_weight = cum_weight[-1]
    cutoff = k_frac * total_weight
    idx = int(np.searchsorted(cum_weight, cutoff, side="left"))
    idx = min(idx, len(scores) - 1)

    selected = order[: idx + 1]
    mask = np.zeros(len(scores), dtype=bool)
    mask[selected] = True
    return mask


def evaluate(y_true, y_score, sample_weight=None, top_k_frac: float = 0.10) -> dict:
    """Compute weighted and unweighted ranking metrics.

    Includes:
    - PR-AUC and ROC-AUC
    - precision / recall for top 10% of rows
    - precision / recall for top 10% of weighted population
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

    out: dict[str, float] = {}
    out["pr_auc_unw"] = average_precision_score(y_true, y_score)
    out["roc_auc_unw"] = roc_auc_score(y_true, y_score)

    if w is not None:
        out["pr_auc_w"] = average_precision_score(y_true, y_score, sample_weight=w)
        out["roc_auc_w"] = roc_auc_score(y_true, y_score, sample_weight=w)

    row_mask = _top_k_row_mask(y_score, top_k_frac)
    total_pos_unw = int(y_true.sum())
    out["precision_at_top10pct_rows"] = float(y_true[row_mask].mean())
    out["recall_at_top10pct_rows"] = (
        float(y_true[row_mask].sum() / total_pos_unw) if total_pos_unw else 0.0
    )

    if w is not None:
        wpop_mask = _top_k_weight_mask(y_score, w, top_k_frac)
        w_in = w[wpop_mask]
        hits_w = float((y_true[wpop_mask] * w_in).sum())
        total_pos_w = float((y_true * w).sum())

        out["precision_at_top10pct_wpop"] = float(hits_w / w_in.sum()) if w_in.sum() else 0.0
        out["recall_at_top10pct_wpop"] = float(hits_w / total_pos_w) if total_pos_w else 0.0

    return {k: round(v, 5) for k, v in out.items()}


# ------------------------------------------------------------------ interpretation


def logistic_top_coefficients(
    pipeline: Pipeline,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return the largest-magnitude logistic regression coefficients."""
    pre: ColumnTransformer = pipeline.named_steps["prep"]
    model: LogisticRegression = pipeline.named_steps["model"]

    names = pre.get_feature_names_out()
    coefs = model.coef_.ravel()
    order = np.argsort(-np.abs(coefs))[: top_n * 2]

    tbl = pd.DataFrame(
        {"feature": names[order], "coefficient": coefs[order].round(4)}
    )
    tbl = tbl.assign(abs_coef=tbl["coefficient"].abs()).sort_values(
        "abs_coef", ascending=False
    )

    pos = tbl[tbl["coefficient"] > 0].head(top_n)
    neg = tbl[tbl["coefficient"] < 0].head(top_n)

    return pd.concat([pos, neg]).drop(columns="abs_coef").reset_index(drop=True)


def _weighted_average_precision(y_true, y_proba, *, sample_weight=None) -> float:
    """Compute weighted average precision from positive-class probabilities."""
    y_proba = np.asarray(y_proba)
    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1]
    return float(average_precision_score(y_true, y_proba, sample_weight=sample_weight))


WEIGHTED_AP_SCORER = make_scorer(
    _weighted_average_precision,
    response_method="predict_proba",
    greater_is_better=True,
)
"""Scorer used for weighted permutation importance."""


def hgbt_permutation_importance(
    model: HistGradientBoostingClassifier,
    X: pd.DataFrame,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_sample: int = 5000,
    n_repeats: int = 5,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compute HGBT permutation importance on a random subset.

    The scoring uses weighted average precision so it matches the same
    weighted objective used to choose the model.
    """
    rng = np.random.default_rng(seed)

    if len(X) > n_sample:
        idx = rng.choice(len(X), size=n_sample, replace=False)
        X_s = X.iloc[idx]
        y_s = y[idx] if isinstance(y, np.ndarray) else y.iloc[idx].to_numpy()
        w_s = None if sample_weight is None else np.asarray(sample_weight)[idx]
    else:
        X_s = X
        y_s = np.asarray(y)
        w_s = None if sample_weight is None else np.asarray(sample_weight)

    result = permutation_importance(
        model,
        X_s,
        y_s,
        scoring=WEIGHTED_AP_SCORER,
        sample_weight=w_s,
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=-1,
    )

    return (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance_mean": result.importances_mean.round(5),
                "importance_std": result.importances_std.round(5),
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )