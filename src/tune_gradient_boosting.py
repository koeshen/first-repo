"""Compare gradient-boosting settings with forward-in-time validation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.train import (
    REVIEW_CAPACITY_RATE,
    TARGET,
    TEMPORAL_COLUMN,
    build_preprocessor,
    evaluate_at_capacity,
    load_data,
)


PARAMETER_CONFIGS = {
    "baseline": {
        "learning_rate": 0.08,
        "max_iter": 150,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
    },
    "smaller_trees": {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 50,
        "l2_regularization": 5.0,
    },
    "moderate_trees": {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 50,
        "l2_regularization": 5.0,
    },
    "more_complex_trees": {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 50,
        "l2_regularization": 5.0,
    },
    "conservative": {
        "learning_rate": 0.03,
        "max_iter": 500,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 100,
        "l2_regularization": 10.0,
    },
    "strong_regularization": {
        "learning_rate": 0.08,
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 50,
        "l2_regularization": 10.0,
    },
    "faster_learning": {
        "learning_rate": 0.12,
        "max_iter": 150,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 50,
        "l2_regularization": 5.0,
    },
    "l2_comparison": {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 10.0,
    },
}


def rolling_validation_months(frame: pd.DataFrame) -> list:
    """Choose later months for validation and reserve the latest month.

    Starting after three months gives each fold a growing history to train on.
    """
    months = sorted(frame[TEMPORAL_COLUMN].dropna().unique())
    if len(months) < 5:
        raise ValueError("At least five distinct months are required")
    return months[3:-1]


def build_candidate_pipeline(
    features: pd.DataFrame,
    parameters: dict,
) -> Pipeline:
    """Build candidates with shared preprocessing and training behavior."""
    classifier = HistGradientBoostingClassifier(
        **parameters,
        class_weight="balanced",
        early_stopping=False,
        random_state=42,
    )
    return Pipeline(
        [
            (
                "preprocessing",
                build_preprocessor(
                    features,
                    scale_numeric=False,
                    sparse_threshold=0.0,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def compare_candidates(frame: pd.DataFrame) -> dict:
    """Fit every parameter candidate on prior months and score the next month."""
    validation_months = rolling_validation_months(frame)
    feature_columns = [
        column
        for column in frame.columns
        if column not in (TARGET, TEMPORAL_COLUMN)
    ]
    all_fold_results = {}

    for candidate_name, parameters in PARAMETER_CONFIGS.items():
        fold_results = []
        for validation_month in validation_months:
            # Each fold only sees earlier months, mimicking future deployment.
            train = frame[frame[TEMPORAL_COLUMN] < validation_month]
            validation = frame[frame[TEMPORAL_COLUMN] == validation_month]
            X_train = train[feature_columns]
            y_train = train[TARGET]
            X_validation = validation[feature_columns]
            y_validation = validation[TARGET]

            model = build_candidate_pipeline(X_train, parameters)
            model.fit(X_train, y_train)
            scores = model.predict_proba(X_validation)[:, 1]
            capacity_metrics = evaluate_at_capacity(
                scores,
                y_validation,
                REVIEW_CAPACITY_RATE,
            )
            fold_results.append(
                {
                    "validation_month": int(validation_month),
                    "train_rows": len(X_train),
                    "validation_rows": len(X_validation),
                    "pr_auc": float(average_precision_score(y_validation, scores)),
                    "roc_auc": float(roc_auc_score(y_validation, scores)),
                    "precision_at_5pct": capacity_metrics[
                        "precision_at_capacity"
                    ],
                    "recall_at_5pct": capacity_metrics["recall_at_capacity"],
                    "alerts_at_5pct": capacity_metrics["alerts_at_capacity"],
                }
            )

        all_fold_results[candidate_name] = {
            "parameters": parameters,
            "folds": fold_results,
            "mean_pr_auc": float(np.mean([fold["pr_auc"] for fold in fold_results])),
            "std_pr_auc": float(np.std([fold["pr_auc"] for fold in fold_results])),
            "mean_precision_at_5pct": float(
                np.mean([fold["precision_at_5pct"] for fold in fold_results])
            ),
            "mean_recall_at_5pct": float(
                np.mean([fold["recall_at_5pct"] for fold in fold_results])
            ),
        }

    return {
        "capacity_rate": REVIEW_CAPACITY_RATE,
        "validation_months": [int(month) for month in validation_months],
        "final_month_excluded_from_tuning": int(
            sorted(frame[TEMPORAL_COLUMN].dropna().unique())[-1]
        ),
        "class_weight": "balanced",
        "early_stopping": False,
        "ranking_priority": "mean_recall_at_5pct, then mean_pr_auc",
        "candidates": all_fold_results,
    }


def parse_args() -> argparse.Namespace:
    """Define data and sample-size options for the tuning command."""
    parser = argparse.ArgumentParser(
        description="Compare gradient-boosting configurations with rolling validation"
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
    """Run the rolling comparison and save both summary and fold-level results."""
    args = parse_args()
    if args.sample <= 0:
        raise ValueError("--sample must be a positive integer")

    frame = load_data(args.data)
    frame = frame.sample(n=min(args.sample, len(frame)), random_state=42)
    comparison = compare_candidates(frame)

    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "gradient_boosting_tuning.json"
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
