"""Run the full segmentation workflow and save the main outputs.

Run from the project root:

    python -m scripts.run_segmentation

This script writes:
- outputs/tables/segmentation_candidate_k.csv
- outputs/tables/segmentation_cluster_profile.csv
- outputs/tables/segmentation_targeting_by_segment.csv
- outputs/tables/segment_assignments.csv
- outputs/figures/segmentation_candidate_k.png
- outputs/figures/segmentation_pca_scatter.png
- outputs/figures/segmentation_income_by_segment.png

The notebook `notebooks/segmentation.ipynb` shows the same workflow with
more explanation.
"""

from __future__ import annotations

import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_prep import TARGET_COL, WEIGHT_COL, load_clean
from src.modeling import (
    add_has_flags,
    feature_columns,
    learn_train_categories,
    make_splits,
    prepare_for_tree,
    refit_on_train_val,
)
from src.segmentation import (
    RANDOM_SEED,
    build_segmentation_preprocessor,
    pca_2d_for_plotting,
    profile_clusters,
    segmentation_feature_columns,
    sweep_candidate_ks,
    targeting_summary_by_segment,
    top_decile_weighted_mask,
)
from src.utils import FIG_DIR, TAB_DIR, ensure_dirs

CANDIDATE_KS: tuple[int, ...] = (4, 6, 8)

# Final classifier used for the overlay step.
CLASSIFIER_SPEC: dict[str, Any] = {
    "name": "hgbt_lr0.05_leaves63_weighted",
    "kind": "hgbt",
    "recipe": "tree",
    "params": {"learning_rate": 0.05, "max_leaf_nodes": 63},
    "weighted": True,
}

# Short names used in the client-facing figure.
SEGMENT_DISPLAY_NAMES: dict[int, str] = {
    0: "Children /\ndependents",
    1: "Clerical /\nadmin",
    2: "Older, out of\nlabour force",
    3: "Service\noccupations",
}

PROFILE_MODE_COLS: tuple[str, ...] = (
    "education",
    "marital_stat",
    "detailed_household_summary_in_household",
    "family_members_under_18",
    "major_occupation_code",
    "major_industry_code",
    "class_of_worker",
    "tax_filer_stat",
    "full_or_part_time_employment_stat",
)


def _min_segment_share(labels: np.ndarray) -> float:
    """Return the share of the smallest segment."""
    _, counts = np.unique(labels, return_counts=True)
    return float(counts.min() / counts.sum())


def _pick_k(candidates) -> int:
    """Choose k using silhouette, with a simple balance check.

    Prefer the candidate with the highest silhouette, but avoid very small
    segments when possible.
    """
    viable = [c for c in candidates if _min_segment_share(c.labels) >= 0.03]
    pool = viable if viable else candidates
    return max(pool, key=lambda c: c.silhouette).k


def main() -> None:
    start = time.perf_counter()
    ensure_dirs()

    # Load data.
    df, schema = load_clean()
    df = add_has_flags(df)

    feat_cols = segmentation_feature_columns(schema, include_sensitive=False)
    print(f"Rows: {len(df):,}")
    print(f"Features for segmentation: {len(feat_cols)}")

    # Build the clustering matrix.
    pre = build_segmentation_preprocessor(schema, feat_cols, min_frequency=200)
    X = pre.fit_transform(df[feat_cols])
    nnz = X.nnz if hasattr(X, "nnz") else "dense"
    print(f"Preprocessed matrix: shape={X.shape}, nnz={nnz}")

    # Try a small set of k values.
    candidates = sweep_candidate_ks(X, ks=CANDIDATE_KS, seed=RANDOM_SEED)
    k_tbl = pd.DataFrame(
        [
            {
                "k": c.k,
                "silhouette_10k": round(c.silhouette, 4),
                "inertia": round(c.inertia, 1),
                "min_segment_share": round(_min_segment_share(c.labels), 4),
            }
            for c in candidates
        ]
    )
    k_tbl.to_csv(TAB_DIR / "segmentation_candidate_k.csv", index=False)

    print("\n=== Candidate-k comparison ===")
    print(k_tbl.to_string(index=False))

    chosen_k = _pick_k(candidates)
    chosen = next(c for c in candidates if c.k == chosen_k)
    labels = chosen.labels

    print(f"\nSelected k: {chosen_k} (silhouette={chosen.silhouette:.4f})")

    # Candidate-k plot.
    fig, ax1 = plt.subplots(figsize=(6.5, 4.0))
    ax2 = ax1.twinx()

    ax1.plot(
        k_tbl["k"],
        k_tbl["silhouette_10k"],
        "o-",
        color="#2a7ab0",
        label="Silhouette (10k sample)",
    )
    ax2.plot(
        k_tbl["k"],
        k_tbl["inertia"],
        "s--",
        color="#d66a3a",
        label="Inertia",
    )

    ax1.set_xlabel("k (number of clusters)")
    ax1.set_ylabel("Silhouette", color="#2a7ab0")
    ax2.set_ylabel("Inertia", color="#d66a3a")
    ax1.set_xticks(list(CANDIDATE_KS))
    ax1.axvline(chosen_k, color="grey", lw=0.8, ls=":")
    ax1.set_title("MiniBatchKMeans candidate k comparison")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "segmentation_candidate_k.png", dpi=150)
    plt.close(fig)

    # Overlay the final classifier on all rows.
    print("\n=== Classifier overlay ===")
    splits = make_splits(df)
    classifier_feat = feature_columns(schema, include_sensitive=False)

    final_model, _x_test_unused, train_val_idx = refit_on_train_val(
        df, schema, splits, classifier_feat, CLASSIFIER_SPEC
    )

    train_val_cats = learn_train_categories(
        df.loc[train_val_idx], classifier_feat, schema
    )
    X_all = prepare_for_tree(
        df, classifier_feat, schema, categories=train_val_cats
    )
    scores = final_model.predict_proba(X_all)[:, 1]

    print(f"Scored all {len(scores):,} rows with the refit classifier.")

    df_overlay = df.copy()
    df_overlay["segment"] = labels
    df_overlay["pred_p_gt_50k"] = scores

    top_mask = top_decile_weighted_mask(
        scores,
        df_overlay[WEIGHT_COL].to_numpy(dtype=float),
        k_frac=0.10,
    )
    df_overlay["in_top10pct_wpop"] = top_mask.astype("int8")

    # Segment profile table.
    profile = profile_clusters(
        df_overlay,
        labels,
        profile_cols=list(PROFILE_MODE_COLS),
        score_col="pred_p_gt_50k",
        top_decile_col="in_top10pct_wpop",
    )
    profile.to_csv(TAB_DIR / "segmentation_cluster_profile.csv", index=False)

    print("\n=== Segment profile ===")
    print(profile.to_string(index=False))

    # Targeting summary by segment.
    targeting = targeting_summary_by_segment(
        labels=labels,
        top_decile_mask=top_mask,
        weights=df_overlay[WEIGHT_COL].to_numpy(dtype=float),
        y_true=df_overlay[TARGET_COL].to_numpy(dtype=float),
        scores=scores,
    )
    targeting.to_csv(TAB_DIR / "segmentation_targeting_by_segment.csv", index=False)

    print("\n=== Targeting summary by segment ===")
    print(targeting.to_string(index=False))

    # Save one row per person with segment and score info.
    assignments = pd.DataFrame(
        {
            "row_id": df.index,
            "segment": labels,
            "instance_weight": df[WEIGHT_COL].to_numpy(),
            "income_gt_50k": df[TARGET_COL].to_numpy(),
            "pred_p_gt_50k": scores,
            "in_top10pct_wpop": top_mask.astype("int8"),
        }
    )
    assignments.to_csv(TAB_DIR / "segment_assignments.csv", index=False)

    # Client-facing segment chart.
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    order = profile.sort_values("weight_share", ascending=False)
    x = np.arange(len(order))
    width = 0.38

    pop_rate = float((df[TARGET_COL] * df[WEIGHT_COL]).sum() / df[WEIGHT_COL].sum())

    ax.axhline(
        pop_rate,
        color="#666666",
        lw=1.0,
        ls="--",
        label="Population baseline",
        zorder=1,
    )
    ax.bar(
        x - width / 2,
        order["income_gt_50k_rate_w"],
        width=width,
        label="Actual >$50k rate",
        color="#2a7ab0",
        zorder=2,
    )
    ax.bar(
        x + width / 2,
        order["pred_p_mean_w"],
        width=width,
        label="Mean predicted score",
        color="#d66a3a",
        zorder=2,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"{SEGMENT_DISPLAY_NAMES[int(cluster)]}\n({share:.1%} of population)"
            for cluster, share in zip(order["cluster"], order["weight_share"])
        ],
        fontsize=9,
    )
    ax.set_ylabel("Share earning more than $50k")
    ax.set_xlabel("")
    ax.set_title("Income rate by segment")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, loc="upper right", frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "segmentation_income_by_segment.png", dpi=150)
    plt.close(fig)

    # PCA scatter for a quick visual check.
    coords, idx = pca_2d_for_plotting(X, n_sample=20_000, seed=RANDOM_SEED)

    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=labels[idx],
        s=4,
        alpha=0.45,
        cmap="tab10",
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Segmentation: 2D PCA of feature matrix (k={chosen_k}, 20k sample)")

    handles, _ = sc.legend_elements(prop="colors")
    legend_labels = [
        SEGMENT_DISPLAY_NAMES.get(i, f"seg {i}").replace("\n", " ")
        for i in range(chosen_k)
    ]
    ax.legend(
        handles=handles,
        labels=legend_labels,
        loc="upper right",
        fontsize=8,
        markerscale=2,
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "segmentation_pca_scatter.png", dpi=150)
    plt.close(fig)

    runtime = time.perf_counter() - start
    print(f"\nTotal runtime: {runtime:.1f}s")


if __name__ == "__main__":
    main()