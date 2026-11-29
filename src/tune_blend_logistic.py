"""Tune logistic regularization while holding the blend and booster fixed."""

import argparse
import json
from pathlib import Path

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
from src.tune_blends import weighted_blend_scores
from src.tune_gradient_boosting import (
    PARAMETER_CONFIGS,
    build_candidate_pipeline,
    rolling_validation_months,
)


LOGISTIC_C_VALUES = (0.01, 0.1, 1.0, 10.0)
LOGISTIC_C = 0.1
LOGISTIC_BLEND_WEIGHT = 0.15


def compare_logistic_c(frame: pd.DataFrame) -> dict:
    """Compare C values on identical rolling folds with one booster per fold."""
    validation_months = rolling_validation_months(frame)
    feature_columns = [
        column
        for column in frame.columns
        if column not in (TARGET, TEMPORAL_COLUMN)
    ]
    results = {
        f"logistic_C_{regularization:g}": []
        for regularization in LOGISTIC_C_VALUES
    }

    for validation_month in validation_months:
        # Train on all earlier months and use the next month only for evaluation.
        train = frame[frame[TEMPORAL_COLUMN] < validation_month]
        validation = frame[frame[TEMPORAL_COLUMN] == validation_month]
        X_train = train[feature_columns]
        y_train = train[TARGET]
        X_validation = validation[feature_columns]
        y_validation = validation[TARGET]

        gradient_boosting_model = build_candidate_pipeline(
            X_train,
            PARAMETER_CONFIGS["conservative"],
        )
        gradient_boosting_model.fit(X_train, y_train)
        gradient_boosting_scores = gradient_boosting_model.predict_proba(
            X_validation
        )[:, 1]

        for regularization in LOGISTIC_C_VALUES:
            logistic_model = build_pipeline(X_train, "logistic_regression")
            logistic_model.set_params(classifier__C=regularization)
            logistic_model.fit(X_train, y_train)
            logistic_scores = logistic_model.predict_proba(X_validation)[:, 1]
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
            results[f"logistic_C_{regularization:g}"].append(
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
    for regularization in LOGISTIC_C_VALUES:
        candidate_name = f"logistic_C_{regularization:g}"
        folds = results[candidate_name]
        candidates[candidate_name] = {
            "C": regularization,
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
        "gradient_boosting_parameters": PARAMETER_CONFIGS["conservative"],
        "logistic_class_weight": "balanced",
        "logistic_C_values": list(LOGISTIC_C_VALUES),
        "ranking_priority": "mean_recall_at_5pct, then mean_pr_auc",
        "candidates": candidates,
    }


def parse_args() -> argparse.Namespace:
    """Define the CSV and sample-size options for the C sweep."""
    parser = argparse.ArgumentParser(
        description="Tune logistic regularization in a fixed logistic/boosting blend"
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
    return parser.parse_args()


def main() -> None:
    """Run the regularization sweep and write the results report."""
    args = parse_args()
    if args.sample <= 0:
        raise ValueError("--sample must be a positive integer")

    frame = load_data(args.data)
    frame = frame.sample(n=min(args.sample, len(frame)), random_state=42)
    comparison = compare_logistic_c(frame)

    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "logistic_blend_c_tuning.json"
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
