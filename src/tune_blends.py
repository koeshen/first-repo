"""Compare logistic/boosting score blends using rolling monthly validation."""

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
from src.tune_gradient_boosting import (
    PARAMETER_CONFIGS,
    build_candidate_pipeline,
    rolling_validation_months,
)


def _validate_blend_inputs(
    logistic_scores: np.ndarray,
    gradient_boosting_scores: np.ndarray,
) -> None:
    """Reject malformed scores before combining two models' predictions."""
    if logistic_scores.ndim != 1 or gradient_boosting_scores.ndim != 1:
        raise ValueError("Both score arrays must be one-dimensional")
    if logistic_scores.shape != gradient_boosting_scores.shape:
        raise ValueError("Both score arrays must have the same shape")
    if logistic_scores.size == 0:
        raise ValueError("Score arrays must not be empty")
    if not (
        np.isfinite(logistic_scores).all()
        and np.isfinite(gradient_boosting_scores).all()
    ):
        raise ValueError("Score arrays must contain only finite values")


def weighted_blend_scores(
    logistic_scores: np.ndarray,
    gradient_boosting_scores: np.ndarray,
    logistic_weight: float,
) -> np.ndarray:
    """Combine probability-like scores using the requested logistic share."""
    _validate_blend_inputs(logistic_scores, gradient_boosting_scores)
    if not 0 <= logistic_weight <= 1:
        raise ValueError("logistic_weight must be between 0 and 1")
    return (
        logistic_weight * logistic_scores
        + (1 - logistic_weight) * gradient_boosting_scores
    )


def rank_average_scores(
    logistic_scores: np.ndarray,
    gradient_boosting_scores: np.ndarray,
) -> np.ndarray:
    """Average within-model percentiles when score scales may not align.

    Average ranks give tied scores their shared middle rank.
    """
    _validate_blend_inputs(logistic_scores, gradient_boosting_scores)
    logistic_ranks = pd.Series(logistic_scores).rank(
        method="average",
        pct=True,
    ).to_numpy()
    gradient_boosting_ranks = pd.Series(gradient_boosting_scores).rank(
        method="average",
        pct=True,
    ).to_numpy()
    return (logistic_ranks + gradient_boosting_ranks) / 2


def _blend_candidates(
    logistic_scores: np.ndarray,
    gradient_boosting_scores: np.ndarray,
) -> dict:
    """Return component models and the fixed blend recipes under comparison."""
    return {
        "logistic_regression": logistic_scores,
        "conservative_gradient_boosting": gradient_boosting_scores,
        "lr10_gb90_probability": weighted_blend_scores(
            logistic_scores,
            gradient_boosting_scores,
            logistic_weight=0.10,
        ),
        "lr15_gb85_probability": weighted_blend_scores(
            logistic_scores,
            gradient_boosting_scores,
            logistic_weight=0.15,
        ),
        "lr20_gb80_probability": weighted_blend_scores(
            logistic_scores,
            gradient_boosting_scores,
            logistic_weight=0.20,
        ),
        "lr25_gb75_probability": weighted_blend_scores(
            logistic_scores,
            gradient_boosting_scores,
            logistic_weight=0.25,
        ),
        "lr30_gb70_probability": weighted_blend_scores(
            logistic_scores,
            gradient_boosting_scores,
            logistic_weight=0.30,
        ),
        "lr50_gb50_probability": weighted_blend_scores(
            logistic_scores,
            gradient_boosting_scores,
            logistic_weight=0.50,
        ),
        "lr75_gb25_probability": weighted_blend_scores(
            logistic_scores,
            gradient_boosting_scores,
            logistic_weight=0.75,
        ),
        "rank_average": rank_average_scores(
            logistic_scores,
            gradient_boosting_scores,
        ),
    }


def compare_blends(frame: pd.DataFrame) -> dict:
    """Evaluate each blend on forward folds while fitting only on past months."""
    validation_months = rolling_validation_months(frame)
    feature_columns = [
        column
        for column in frame.columns
        if column not in (TARGET, TEMPORAL_COLUMN)
    ]
    results = {}

    for validation_month in validation_months:
        # Keep the same rows and fold boundaries for both component models.
        train = frame[frame[TEMPORAL_COLUMN] < validation_month]
        validation = frame[frame[TEMPORAL_COLUMN] == validation_month]
        X_train = train[feature_columns]
        y_train = train[TARGET]
        X_validation = validation[feature_columns]
        y_validation = validation[TARGET]

        logistic_model = build_pipeline(X_train, "logistic_regression")
        logistic_model.fit(X_train, y_train)
        logistic_scores = logistic_model.predict_proba(X_validation)[:, 1]

        gradient_boosting_model = build_candidate_pipeline(
            X_train,
            PARAMETER_CONFIGS["conservative"],
        )
        gradient_boosting_model.fit(X_train, y_train)
        gradient_boosting_scores = gradient_boosting_model.predict_proba(
            X_validation
        )[:, 1]

        for candidate_name, scores in _blend_candidates(
            logistic_scores,
            gradient_boosting_scores,
        ).items():
            capacity_metrics = evaluate_at_capacity(
                scores,
                y_validation,
                REVIEW_CAPACITY_RATE,
            )
            fold = {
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
            results.setdefault(candidate_name, []).append(fold)

    candidates = {}
    for candidate_name, folds in results.items():
        candidates[candidate_name] = {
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
        "gradient_boosting_parameters": PARAMETER_CONFIGS["conservative"],
        "logistic_regression_class_weight": "balanced",
        "blend_definitions": {
            "lr10_gb90_probability": "10% logistic + 90% gradient-boosting scores",
            "lr15_gb85_probability": "15% logistic + 85% gradient-boosting scores",
            "lr20_gb80_probability": "20% logistic + 80% gradient-boosting scores",
            "lr25_gb75_probability": "25% logistic + 75% gradient-boosting scores",
            "lr30_gb70_probability": "30% logistic + 70% gradient-boosting scores",
            "lr50_gb50_probability": "50% logistic + 50% gradient-boosting scores",
            "lr75_gb25_probability": "75% logistic + 25% gradient-boosting scores",
            "rank_average": "Mean of within-month percentile ranks",
        },
        "ranking_priority": "mean_recall_at_5pct, then mean_pr_auc",
        "candidates": candidates,
    }


def parse_args() -> argparse.Namespace:
    """Define the input CSV and reproducible sample size for this sweep."""
    parser = argparse.ArgumentParser(
        description="Compare logistic and gradient-boosting blends with rolling validation"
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
    """Run the blend sweep and save aggregate and per-month metrics."""
    args = parse_args()
    if args.sample <= 0:
        raise ValueError("--sample must be a positive integer")

    frame = load_data(args.data)
    frame = frame.sample(n=min(args.sample, len(frame)), random_state=42)
    comparison = compare_blends(frame)

    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "logistic_gradient_blend_tuning.json"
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
