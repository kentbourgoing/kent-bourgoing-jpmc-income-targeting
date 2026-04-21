"""Helpers for the segmentation work.

This module covers:
- the segmentation feature set
- preprocessing for clustering
- MiniBatchKMeans fitting and k comparison
- weighted segment summaries
- the classifier overlay used for targeting
- a small PCA helper for plotting
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data_prep import TARGET_COL, WEIGHT_COL, Schema
from .modeling import ALL_FLAG_COLS, SENSITIVE_ATTRS

RANDOM_SEED = 42

# Income-related columns removed from segmentation.
INCOME_COMPONENT_COLS: tuple[str, ...] = (
    "wage_per_hour",
    "weeks_worked_in_year",
    "capital_gains",
    "capital_losses",
    "dividends_from_stocks",
)

# Survey-structure fields removed from segmentation.
SURVEY_STRUCTURE_COLS: tuple[str, ...] = (
    "year",
    "migration_code_change_in_msa",
    "migration_code_change_in_reg",
    "migration_code_move_within_reg",
    "migration_prev_res_in_sunbelt",
    "live_in_this_house_1_year_ago",
    "region_of_previous_residence",
    "state_of_previous_residence",
    "fill_inc_questionnaire_for_veteran_s_admin",
)


# ------------------------------------------------------------------ feature set


def segmentation_feature_columns(
    schema: Schema,
    include_sensitive: bool = False,
) -> list[str]:
    """Return the feature set used for segmentation.

    Excludes:
    - target and weight
    - income-related fields
    - derived flag columns from the classifier
    - sensitive attributes by default
    - survey-structure fields
    """
    excluded: set[str] = {TARGET_COL, WEIGHT_COL}
    excluded.update(INCOME_COMPONENT_COLS)
    excluded.update(ALL_FLAG_COLS)
    excluded.update(SURVEY_STRUCTURE_COLS)

    if not include_sensitive:
        excluded.update(SENSITIVE_ATTRS)

    all_cols = (*schema.numeric, *schema.integer_coded_categorical, *schema.categorical)
    return [col for col in all_cols if col not in excluded]


def _categorical_cols(schema: Schema, feat_cols: Iterable[str]) -> list[str]:
    cats = set(schema.integer_coded_categorical) | set(schema.categorical)
    return [col for col in feat_cols if col in cats]


def _numeric_cols(schema: Schema, feat_cols: Iterable[str]) -> list[str]:
    nums = set(schema.numeric)
    return [col for col in feat_cols if col in nums]


# ------------------------------------------------------------------ preprocessing


def _fill_missing_cat(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Fill missing categorical values with the string 'Missing'."""
    df = pd.DataFrame(X).astype(object)
    return df.where(df.notna(), "Missing").astype(str)


def build_segmentation_preprocessor(
    schema: Schema,
    feat_cols: list[str],
    min_frequency: int = 200,
) -> ColumnTransformer:
    """Build the sparse preprocessing pipeline for segmentation.

    - scale numeric columns
    - one-hot encode categorical columns
    - group rare levels using min_frequency
    """
    num_cols = _numeric_cols(schema, feat_cols)
    cat_cols = _categorical_cols(schema, feat_cols)

    cat_pipe = Pipeline(
        [
            ("fill", FunctionTransformer(_fill_missing_cat, feature_names_out="one-to-one")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_frequency,
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(with_mean=True, with_std=True), num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        sparse_threshold=1.0,
    )


# ------------------------------------------------------------------ clustering


def fit_minibatch_kmeans(
    X,
    k: int,
    seed: int = RANDOM_SEED,
    batch_size: int = 4096,
    n_init: int = 5,
    max_iter: int = 200,
) -> MiniBatchKMeans:
    """Fit MiniBatchKMeans with simple defaults."""
    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        batch_size=batch_size,
        n_init=n_init,
        max_iter=max_iter,
        reassignment_ratio=0.01,
    )
    model.fit(X)
    return model


def silhouette_on_subsample(
    X,
    labels: np.ndarray,
    n_sample: int = 10_000,
    seed: int = RANDOM_SEED,
) -> float:
    """Compute silhouette on a random subset.

    This keeps the calculation light enough for a local machine.
    """
    n = X.shape[0]
    rng = np.random.default_rng(seed)

    if n > n_sample:
        idx = rng.choice(n, size=n_sample, replace=False)
        X_s = X[idx] if sparse.issparse(X) else X[idx]
        labels_s = labels[idx]
    else:
        X_s, labels_s = X, labels

    if len(np.unique(labels_s)) < 2:
        return float("nan")

    return float(silhouette_score(X_s, labels_s, metric="euclidean"))


@dataclass
class CandidateResult:
    k: int
    model: MiniBatchKMeans
    labels: np.ndarray
    silhouette: float
    inertia: float


def sweep_candidate_ks(
    X,
    ks: Iterable[int] = (4, 6, 8),
    seed: int = RANDOM_SEED,
    silhouette_sample: int = 10_000,
) -> list[CandidateResult]:
    """Fit MiniBatchKMeans for each candidate k and return the results."""
    out: list[CandidateResult] = []

    for k in ks:
        model = fit_minibatch_kmeans(X, k=k, seed=seed)
        labels = model.predict(X)
        sil = silhouette_on_subsample(X, labels, n_sample=silhouette_sample, seed=seed)

        out.append(
            CandidateResult(
                k=k,
                model=model,
                labels=labels,
                silhouette=sil,
                inertia=float(model.inertia_),
            )
        )

    return out


# ------------------------------------------------------------------ profiling


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    total = weights.sum()
    return float((values * weights).sum() / total) if total else float("nan")


def _weighted_mode(series: pd.Series, weights: pd.Series) -> str:
    """Return the weighted most common value."""
    grouped = pd.Series(weights.to_numpy(), index=series.to_numpy()).groupby(level=0).sum()
    if grouped.empty:
        return ""
    return str(grouped.idxmax())


def profile_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    profile_cols: list[str],
    score_col: str | None = None,
    top_decile_col: str | None = None,
    target_col: str = TARGET_COL,
    weight_col: str = WEIGHT_COL,
) -> pd.DataFrame:
    """Return one summary row per segment.

    Includes:
    - row count
    - total weight
    - weighted population share
    - weighted mean age
    - weighted and unweighted target rate
    - weighted modes for selected profile columns
    - optional weighted mean score
    - optional share of the weighted top-decile list
    """
    frame = df.copy()
    frame["_cluster"] = labels
    total_weight = float(frame[weight_col].sum())

    rows: list[dict[str, Any]] = []

    for cid, grp in frame.groupby("_cluster", sort=True):
        weights = grp[weight_col].to_numpy(dtype=float)
        y = grp[target_col].to_numpy(dtype=float)

        row: dict[str, Any] = {
            "cluster": int(cid),
            "n_rows": int(len(grp)),
            "weight_total": round(float(weights.sum()), 1),
            "weight_share": round(float(weights.sum()) / total_weight, 4) if total_weight else 0.0,
            "mean_age": round(_weighted_mean(grp["age"].to_numpy(dtype=float), weights), 2),
            "income_gt_50k_rate_w": round(_weighted_mean(y, weights), 4),
            "income_gt_50k_rate_unw": round(float(y.mean()), 4),
        }

        for col in profile_cols:
            if col not in grp.columns or col == "age":
                continue
            row[f"mode_{col}"] = _weighted_mode(grp[col].astype("object"), grp[weight_col])

        if score_col is not None and score_col in grp.columns:
            row["pred_p_mean_w"] = round(
                _weighted_mean(grp[score_col].to_numpy(dtype=float), weights), 4
            )

        if top_decile_col is not None and top_decile_col in grp.columns:
            total_top = float(
                (frame[top_decile_col].to_numpy() * frame[weight_col].to_numpy()).sum()
            )
            seg_top = float((grp[top_decile_col].to_numpy() * weights).sum())
            row["top10pct_share_w"] = round(seg_top / total_top, 4) if total_top else 0.0

        rows.append(row)

    return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)


# ------------------------------------------------------------------ overlay


def top_decile_weighted_mask(
    scores: np.ndarray,
    weights: np.ndarray,
    k_frac: float = 0.10,
) -> np.ndarray:
    """Return a mask for the top weighted-population cutoff."""
    order = np.argsort(-scores, kind="stable")
    cum = np.cumsum(weights[order])
    total = cum[-1]
    cutoff_idx = int(np.searchsorted(cum, k_frac * total, side="left"))
    cutoff_idx = min(cutoff_idx, len(scores) - 1)

    selected = order[: cutoff_idx + 1]
    mask = np.zeros(len(scores), dtype=bool)
    mask[selected] = True
    return mask


def targeting_summary_by_segment(
    labels: np.ndarray,
    top_decile_mask: np.ndarray,
    weights: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
) -> pd.DataFrame:
    """Return a targeting summary for each segment.

    Includes:
    - row count inside the top-decile list
    - total weight inside the top-decile list
    - share of the full weighted top-decile list
    - weighted precision inside that segment's top-decile rows
    - weighted mean score for the full segment
    """
    weights = np.asarray(weights, dtype=float)
    scores = np.asarray(scores, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    total_weight_in_top = float(weights[top_decile_mask].sum())

    rows: list[dict[str, Any]] = []

    for cid in np.unique(labels):
        seg_mask = labels == cid
        seg_weights = weights[seg_mask]
        seg_scores = scores[seg_mask]

        seg_top_mask = top_decile_mask & seg_mask
        seg_top_weights = weights[seg_top_mask]
        seg_top_y = y_true[seg_top_mask]

        precision_w = (
            float((seg_top_y * seg_top_weights).sum() / seg_top_weights.sum())
            if seg_top_weights.sum()
            else 0.0
        )

        rows.append(
            {
                "cluster": int(cid),
                "top10pct_rows": int(seg_top_mask.sum()),
                "top10pct_weight": round(float(seg_top_weights.sum()), 1),
                "share_of_top10pct_w": (
                    round(float(seg_top_weights.sum()) / total_weight_in_top, 4)
                    if total_weight_in_top
                    else 0.0
                ),
                "precision_within_top10pct_w": round(precision_w, 4),
                "mean_score_w": round(
                    float((seg_scores * seg_weights).sum() / seg_weights.sum())
                    if seg_weights.sum()
                    else 0.0,
                    4,
                ),
            }
        )

    return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)


# ------------------------------------------------------------------ visualization


def pca_2d_for_plotting(
    X,
    n_sample: int = 20_000,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a 2D projection on a random subset for plotting.

    This is only for visualization. Clustering is done on the full matrix.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.choice(n, size=min(n_sample, n), replace=False)

    sub = X[idx] if sparse.issparse(X) else X[idx]
    svd = TruncatedSVD(n_components=2, random_state=seed)
    coords = svd.fit_transform(sub)

    return coords, idx