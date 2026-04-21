"""Run the full classification workflow and save the main outputs.

Run from the project root:

    python -m scripts.run_classification

This script writes:
- validation model comparison
- final test metrics
- logistic regression coefficient table
- HGBT permutation importance table
- PR curve figure
- HGBT importance figure

The notebook `notebooks/classification.ipynb` shows the same workflow with
more explanation.
"""

from __future__ import annotations

import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline

from src.data_prep import TARGET_COL, WEIGHT_COL, load_clean
from src.modeling import (
    RANDOM_SEED,
    add_has_flags,
    build_linear_preprocessor,
    evaluate,
    feature_columns,
    hgbt_permutation_importance,
    learn_train_categories,
    logistic_top_coefficients,
    make_splits,
    prepare_for_tree,
    refit_on_train_val,
    train_hgbt,
    train_logistic,
)
from src.utils import FIG_DIR, TAB_DIR, ensure_dirs


def _candidate_specs() -> list[dict[str, Any]]:
    """Return the list of model settings to compare."""
    specs: list[dict[str, Any]] = [
        {
            "name": "dummy_prior",
            "kind": "dummy",
            "recipe": "linear",
            "params": {},
            "weighted": True,
        }
    ]

    for c_value in (0.3, 1.0, 3.0):
        for weighted, tag in ((False, "unweighted"), (True, "weighted")):
            specs.append(
                {
                    "name": f"lr_C{c_value}_{tag}",
                    "kind": "lr",
                    "recipe": "linear",
                    "params": {"C": c_value},
                    "weighted": weighted,
                }
            )

    for learning_rate in (0.05, 0.10):
        for max_leaf_nodes in (31, 63):
            specs.append(
                {
                    "name": f"hgbt_lr{learning_rate}_leaves{max_leaf_nodes}_weighted",
                    "kind": "hgbt",
                    "recipe": "tree",
                    "params": {
                        "learning_rate": learning_rate,
                        "max_leaf_nodes": max_leaf_nodes,
                    },
                    "weighted": True,
                }
            )

    return specs


def main() -> None:
    start = time.perf_counter()
    ensure_dirs()

    # Load data and basic setup.
    df, schema = load_clean()
    df = add_has_flags(df)

    splits = make_splits(df)
    feat_cols = feature_columns(schema, include_sensitive=False)

    y = df[TARGET_COL].to_numpy()
    w = df[WEIGHT_COL].to_numpy()

    y_train, y_val, y_test = y[splits.train], y[splits.val], y[splits.test]
    w_train, w_val, w_test = w[splits.train], w[splits.val], w[splits.test]

    # Linear input.
    prep_lin = build_linear_preprocessor(schema, feat_cols)
    X_lin_train = prep_lin.fit_transform(df.loc[splits.train, feat_cols])
    X_lin_val = prep_lin.transform(df.loc[splits.val, feat_cols])

    # Tree input. Validation must use the same category levels as train.
    train_cats = learn_train_categories(df.loc[splits.train], feat_cols, schema)
    X_tree_train = prepare_for_tree(
        df.loc[splits.train], feat_cols, schema, categories=train_cats
    )
    X_tree_val = prepare_for_tree(
        df.loc[splits.val], feat_cols, schema, categories=train_cats
    )

    specs = _candidate_specs()
    results: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}

    # Fit every candidate and score it on validation.
    for spec in specs:
        name = spec["name"]
        sample_weight = w_train if spec["weighted"] else None

        if spec["recipe"] == "tree":
            X_train, X_val = X_tree_train, X_tree_val
        else:
            X_train, X_val = X_lin_train, X_lin_val

        if spec["kind"] == "dummy":
            model = DummyClassifier(strategy="prior").fit(
                X_train, y_train, sample_weight=sample_weight
            )
        elif spec["kind"] == "lr":
            model = train_logistic(
                X_train, y_train, sample_weight=sample_weight, **spec["params"]
            )
        elif spec["kind"] == "hgbt":
            model = train_hgbt(
                X_train, y_train, sample_weight=sample_weight, **spec["params"]
            )
        else:
            raise ValueError(f"Unknown model kind: {spec['kind']!r}")

        val_scores = model.predict_proba(X_val)[:, 1]
        results.append(
            {
                "model": name,
                **evaluate(y_val, val_scores, sample_weight=w_val),
            }
        )
        fitted[name] = model

    comparison = pd.DataFrame(results)
    comparison.to_csv(TAB_DIR / "classifier_comparison.csv", index=False)

    print("\n=== Validation comparison ===")
    print(comparison.to_string(index=False))

    # Choose the winner using weighted PR-AUC.
    best_name = comparison.loc[comparison["pr_auc_w"].idxmax(), "model"]
    best_spec = next(spec for spec in specs if spec["name"] == best_name)

    print(
        f"\nSelected model: {best_name} "
        f"(kind={best_spec['kind']}, recipe={best_spec['recipe']}, weighted={best_spec['weighted']})"
    )

    # Plot weighted PR curves for the dummy baseline, best weighted LR, and winner.
    best_lr_name = (
        comparison[
            comparison["model"].str.startswith("lr_")
            & comparison["model"].str.endswith("_weighted")
        ]
        .sort_values("pr_auc_w", ascending=False)
        .iloc[0]["model"]
    )

    weighted_prev = float((y_val * w_val).sum() / w_val.sum())

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    curve_models = {"dummy_prior", best_lr_name, best_name}

    for name in sorted(curve_models, key=lambda n: (n != best_name, n)):
        model = fitted[name]
        recipe = next(spec for spec in specs if spec["name"] == name)["recipe"]
        X_val = X_tree_val if recipe == "tree" else X_lin_val

        val_scores = model.predict_proba(X_val)[:, 1]
        precision, recall, _ = precision_recall_curve(
            y_val, val_scores, sample_weight=w_val
        )

        ax.plot(
            recall,
            precision,
            label=name,
            lw=2 if name == best_name else 1.2,
        )

    ax.axhline(
        weighted_prev,
        color="grey",
        lw=0.8,
        ls="--",
        label=f"weighted prevalence = {weighted_prev:.3f}",
    )
    ax.set_xlabel("Recall (weighted)")
    ax.set_ylabel("Precision (weighted)")
    ax.set_title("Validation PR curves (weighted)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "val_pr_curves.png", dpi=150)
    plt.close(fig)

    # Refit the winning model on train + validation, then score test once.
    final_model, X_test_final, train_val_idx = refit_on_train_val(
        df, schema, splits, feat_cols, best_spec
    )

    test_scores = final_model.predict_proba(X_test_final)[:, 1]
    test_metrics = {
        "model": f"{best_name}__refit_train_val",
        **evaluate(y_test, test_scores, sample_weight=w_test),
    }
    test_tbl = pd.DataFrame([test_metrics])
    test_tbl.to_csv(TAB_DIR / "final_model_test_metrics.csv", index=False)

    print("\n=== Held-out test (refit on train + validation) ===")
    print(test_tbl.to_string(index=False))

    # Logistic regression coefficients.
    # If LR wins, fit it on train + validation.
    # Otherwise, fit the best weighted LR on train only as a second interpretation view.
    if best_spec["kind"] == "lr":
        lr_params = best_spec["params"]
        lr_fit_idx = train_val_idx
        lr_sample_weight = w[train_val_idx] if best_spec["weighted"] else None
        lr_label = "final logistic regression fit on train + validation"
    else:
        best_lr_c = float(best_lr_name.split("_")[1][1:])
        lr_params = {"C": best_lr_c}
        lr_fit_idx = splits.train
        lr_sample_weight = w_train
        lr_label = "best weighted logistic regression fit on train"

    lr_pipe = Pipeline(
        [
            ("prep", build_linear_preprocessor(schema, feat_cols)),
            (
                "model",
                LogisticRegression(
                    solver="liblinear",
                    dual=False,
                    max_iter=2000,
                    tol=1e-3,
                    random_state=RANDOM_SEED,
                    **lr_params,
                ),
            ),
        ]
    )

    lr_pipe.fit(
        df.loc[lr_fit_idx, feat_cols],
        y[lr_fit_idx],
        model__sample_weight=lr_sample_weight,
    )

    coef_tbl = logistic_top_coefficients(lr_pipe, top_n=10)
    coef_tbl.to_csv(TAB_DIR / "logistic_top_coefficients.csv", index=False)

    print(f"\n=== Logistic regression top coefficients ({lr_label}) ===")
    print(coef_tbl.to_string(index=False))

    # HGBT permutation importance only makes sense if HGBT is the final model.
    if best_spec["kind"] == "hgbt":
        imp_tbl = hgbt_permutation_importance(
            final_model,
            X_test_final,
            y_test,
            sample_weight=w_test,
            n_sample=5000,
            n_repeats=5,
        )
        imp_tbl.to_csv(TAB_DIR / "hgbt_permutation_importance.csv", index=False)

        print("\n=== HGBT weighted permutation importance (top 15) ===")
        print(imp_tbl.head(15).to_string(index=False))

        top15 = imp_tbl.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.barh(
            top15["feature"],
            top15["importance_mean"],
            xerr=top15["importance_std"],
            color="#2a7ab0",
        )
        ax.set_xlabel("Permutation importance (weighted delta average_precision)")
        ax.set_title("HGBT top 15 features")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "hgbt_permutation_importance.png", dpi=150)
        plt.close(fig)
    else:
        print("\nSkipping HGBT permutation importance because the final model is logistic regression.")

    runtime = time.perf_counter() - start
    print(f"\nTotal runtime: {runtime:.1f}s")


if __name__ == "__main__":
    main()