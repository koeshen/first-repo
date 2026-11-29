"""Tune gradient-boosting settings while keeping blend choices fixed."""

import argparse
import json
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.train import (
    REVIEW_CAPACITY_RATE,
    TARGET,
    TEMPORAL_COLUMN,
    build_pipeline,
    evaluate_at_capacity,
    load_data,
)
from src.tune_blend_logistic import LOGISTIC_C, LOGISTIC_BLEND_WEIGHT
from src.tune_blends import weighted_blend_scores
from src.tune_gradient_boosting import (
    PARAMETER_CONFIGS,
    build_candidate_pipeline,
    rolling_validation_months,
)


CONSERVATIVE_PARAMETERS = PARAMETER_CONFIGS["conservative"]
# Each candidate changes one setting relative to the conservative reference.
BOOSTING_CANDIDATES = {
    "conservative_reference": dict(CONSERVATIVE_PARAMETERS),
    "max_leaf_nodes_15": {
        **CONSERVATIVE_PARAMETERS,
        "max_leaf_nodes": 15,
    },
    "max_leaf_nodes_63": {
        **CONSERVATIVE_PARAMETERS,
        "max_leaf_nodes": 63,
    },
    "min_samples_leaf_50": {
        **CONSERVATIVE_PARAMETERS,
        "min_samples_leaf": 50,
    },
    "min_samples_leaf_150": {
        **CONSERVATIVE_PARAMETERS,
        "min_samples_leaf": 150,
    },
    "l2_regularization_5": {
        **CONSERVATIVE_PARAMETERS,
        "l2_regularization": 5.0,
    },
    "l2_regularization_20": {
        **CONSERVATIVE_PARAMETERS,
        "l2_regularization": 20.0,
    },
    "learning_rate_0.02": {
        **CONSERVATIVE_PARAMETERS,
        "learning_rate": 0.02,
    },
    "learning_rate_0.04": {
        **CONSERVATIVE_PARAMETERS,
        "learning_rate": 0.04,
    },
    "max_iter_350": {
        **CONSERVATIVE_PARAMETERS,
        "max_iter": 350,
    },
    "max_iter_650": {
        **CONSERVATIVE_PARAMETERS,
        "max_iter": 650,
    },
}
MAX_ITER_CANDIDATES = {
    name: BOOSTING_CANDIDATES[name]
    for name in (
        "conservative_reference",
        "max_iter_350",
        "max_iter_650",
    )
}


def compare_boosting_candidates(
    frame: pd.DataFrame,
    candidate_parameters: Optional[Mapping[str, dict]] = None,
) -> dict:
    """Compare the supplied boosting settings on the same past-to-future folds."""
    if candidate_parameters is None:
        candidate_parameters = BOOSTING_CANDIDATES
    if not candidate_parameters:
        raise ValueError("At least one boosting candidate is required")

    validation_months = rolling_validation_months(frame)
    feature_columns = [
        column
        for column in frame.columns
        if column not in (TARGET, TEMPORAL_COLUMN)
    ]
    results = {candidate_name: [] for candidate_name in candidate_parameters}

    for validation_month in validation_months:
        # Refit the fixed logistic component and each booster on the same fold.
        train = frame[frame[TEMPORAL_COLUMN] < validation_month]
        validation = frame[frame[TEMPORAL_COLUMN] == validation_month]
        X_train = train[feature_columns]
        y_train = train[TARGET]
        X_validation = validation[feature_columns]
        y_validation = validation[TARGET]

        logistic_model = build_pipeline(X_train, "logistic_regression")
        logistic_model.set_params(classifier__C=LOGISTIC_C)
        logistic_model.fit(X_train, y_train)
        logistic_scores = logistic_model.predict_proba(X_validation)[:, 1]

        for candidate_name, parameters in candidate_parameters.items():
            gradient_boosting_model = build_candidate_pipeline(
                X_train,
                parameters,
            )
            gradient_boosting_model.fit(X_train, y_train)
            gradient_boosting_scores = gradient_boosting_model.predict_proba(
                X_validation
            )[:, 1]
            blend_scores = weighted_blend_scores(
                logistic_scores,
                gradient_boosting_scores,
                logistic_weight=LOGISTIC_BLEND_WEIGHT,
            )
            capacity_metrics = evaluate_at_capacity(
                blend_scores,
                y_validation,
                REVIEW_CAPACITY_RATE,
            )
            results[candidate_name].append(
                {
                    "validation_month": int(validation_month),
                    "train_rows": len(X_train),
                    "validation_rows": len(X_validation),
                    "pr_auc": float(
                        average_precision_score(y_validation, blend_scores)
                    ),
                    "roc_auc": float(roc_auc_score(y_validation, blend_scores)),
                    "precision_at_5pct": capacity_metrics[
                        "precision_at_capacity"
                    ],
                    "recall_at_5pct": capacity_metrics["recall_at_capacity"],
                    "alerts_at_5pct": capacity_metrics["alerts_at_capacity"],
                }
            )

    candidates = {}
    for candidate_name, folds in results.items():
        candidates[candidate_name] = {
            "parameters": candidate_parameters[candidate_name],
            "folds": folds,
            "mean_pr_auc": float(np.mean([fold["pr_auc"] for fold in folds])),
            "std_pr_auc": float(np.std([fold["pr_auc"] for fold in folds])),
            "mean_precision_at_5pct": float(
                np.mean([fold["precision_at_5pct"] for fold in folds])
            ),
            "mean_recall_at_5pct": float(
                np.mean([fold["recall_at_5pct"] for fold in folds])
            ),
        }

    months = sorted(frame[TEMPORAL_COLUMN].dropna().unique())
    return {
        "capacity_rate": REVIEW_CAPACITY_RATE,
        "validation_months": [int(month) for month in validation_months],
        "final_month_excluded_from_comparison": int(months[-1]),
        "blend": {
            "logistic_weight": LOGISTIC_BLEND_WEIGHT,
            "gradient_boosting_weight": 1 - LOGISTIC_BLEND_WEIGHT,
        },
        "logistic_C": LOGISTIC_C,
        "logistic_class_weight": "balanced",
        "gradient_boosting_class_weight": "balanced",
        "gradient_boosting_early_stopping": False,
        "ranking_priority": "mean_recall_at_5pct, then mean_pr_auc",
        "candidates": candidates,
    }


def parse_args() -> argparse.Namespace:
    """Define options for the full parameter sweep or iterations-only sweep."""
    parser = argparse.ArgumentParser(
        description="Tune conservative boosting parameters in a fixed blend"
    )
    parser.add_argument(
        "--data",
        default="data/raw/Variant III.csv",
        help="Path to Variant III.csv",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=100_000,
        help="Optional reproducible row sample size; use 1000000 for all rows",
    )
    parser.add_argument(
        "--max-iter-only",
        action="store_true",
        help="Compare 350, 500, and 650 iterations only",
    )
    return parser.parse_args()


def main() -> None:
    """Run the selected sweep and save aggregate plus fold-level metrics."""
    args = parse_args()
    if args.sample <= 0:
        raise ValueError("--sample must be a positive integer")

    frame = load_data(args.data)
    frame = frame.sample(n=min(args.sample, len(frame)), random_state=42)
    candidate_parameters = (
        MAX_ITER_CANDIDATES if args.max_iter_only else BOOSTING_CANDIDATES
    )
    comparison = compare_boosting_candidates(frame, candidate_parameters)

    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_name = (
        "blend_max_iter_tuning.json"
        if args.max_iter_only
        else "blend_boosting_tuning.json"
    )
    report_path = report_dir / report_name
    report_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    summary = pd.DataFrame(
        {
            name: {
                "mean_recall_at_5pct": results["mean_recall_at_5pct"],
                "mean_precision_at_5pct": results["mean_precision_at_5pct"],
                "mean_pr_auc": results["mean_pr_auc"],
                "std_pr_auc": results["std_pr_auc"],
            }
            for name, results in comparison["candidates"].items()
        }
    ).T.sort_values(
        ["mean_recall_at_5pct", "mean_pr_auc"],
        ascending=False,
    )
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nDetailed fold results saved to {report_path}")


if __name__ == "__main__":
    main()
