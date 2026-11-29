"""Compare conservative boosting with its fixed 15/85 logistic blend."""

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
from src.tune_blend_logistic import LOGISTIC_C, LOGISTIC_BLEND_WEIGHT
from src.tune_blends import weighted_blend_scores
from src.tune_gradient_boosting import (
    PARAMETER_CONFIGS,
    build_candidate_pipeline,
    rolling_validation_months,
)


BOOSTING_MODEL_NAME = "conservative_gradient_boosting"
BLEND_MODEL_NAME = "logistic_C_0.1_blend_15_85"


def _evaluate_fold(
    scores: np.ndarray,
    labels: pd.Series,
) -> dict:
    """Calculate ranking and fixed-review-capacity metrics for one fold."""
    capacity_metrics = evaluate_at_capacity(
        scores,
        labels,
        REVIEW_CAPACITY_RATE,
    )
    return {
        "pr_auc": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "precision_at_5pct": capacity_metrics["precision_at_capacity"],
        "recall_at_5pct": capacity_metrics["recall_at_capacity"],
        "alerts_at_5pct": capacity_metrics["alerts_at_capacity"],
    }


def compare_models(frame: pd.DataFrame) -> dict:
    """Evaluate both model choices on identical forward-in-time validation folds."""
    validation_months = rolling_validation_months(frame)
    feature_columns = [
        column
        for column in frame.columns
        if column not in (TARGET, TEMPORAL_COLUMN)
    ]
    folds = []

    for validation_month in validation_months:
        # Fit both options only on earlier months to avoid future-data leakage.
        train = frame[frame[TEMPORAL_COLUMN] < validation_month]
        validation = frame[frame[TEMPORAL_COLUMN] == validation_month]
        X_train = train[feature_columns]
        y_train = train[TARGET]
        X_validation = validation[feature_columns]
        y_validation = validation[TARGET]

        boosting_model = build_candidate_pipeline(
            X_train,
            PARAMETER_CONFIGS["conservative"],
        )
        boosting_model.fit(X_train, y_train)
        boosting_scores = boosting_model.predict_proba(X_validation)[:, 1]

        logistic_model = build_pipeline(X_train, "logistic_regression")
        logistic_model.set_params(classifier__C=LOGISTIC_C)
        logistic_model.fit(X_train, y_train)
        logistic_scores = logistic_model.predict_proba(X_validation)[:, 1]
        blend_scores = weighted_blend_scores(
            logistic_scores,
            boosting_scores,
            logistic_weight=LOGISTIC_BLEND_WEIGHT,
        )

        boosting_metrics = _evaluate_fold(boosting_scores, y_validation)
        blend_metrics = _evaluate_fold(blend_scores, y_validation)
        folds.append(
            {
                "validation_month": int(validation_month),
                "train_rows": len(X_train),
                "validation_rows": len(X_validation),
                "fraud_rows": int(y_validation.sum()),
                BOOSTING_MODEL_NAME: boosting_metrics,
                BLEND_MODEL_NAME: blend_metrics,
                # Positive deltas favor the blend; negative deltas favor boosting.
                "blend_minus_boosting": {
                    metric: blend_metrics[metric] - boosting_metrics[metric]
                    for metric in (
                        "pr_auc",
                        "roc_auc",
                        "precision_at_5pct",
                        "recall_at_5pct",
                    )
                },
            }
        )

    model_names = (BOOSTING_MODEL_NAME, BLEND_MODEL_NAME)
    summary = {}
    for model_name in model_names:
        summary[model_name] = {
            f"mean_{metric}": float(
                np.mean([fold[model_name][metric] for fold in folds])
            )
            for metric in (
                "pr_auc",
                "roc_auc",
                "precision_at_5pct",
                "recall_at_5pct",
            )
        }
        summary[model_name]["std_pr_auc"] = float(
            np.std([fold[model_name]["pr_auc"] for fold in folds])
        )

    months = sorted(frame[TEMPORAL_COLUMN].dropna().unique())
    return {
        "input_rows": len(frame),
        "capacity_rate": REVIEW_CAPACITY_RATE,
        "validation_months": [int(month) for month in validation_months],
        "final_month_excluded_from_comparison": int(months[-1]),
        "gradient_boosting_parameters": PARAMETER_CONFIGS["conservative"],
        "logistic_C": LOGISTIC_C,
        "blend_weights": {
            "logistic": LOGISTIC_BLEND_WEIGHT,
            "gradient_boosting": 1 - LOGISTIC_BLEND_WEIGHT,
        },
        "summary": summary,
        "folds": folds,
    }


def parse_args() -> argparse.Namespace:
    """Define the data path and optional reproducible sample size."""
    parser = argparse.ArgumentParser(
        description="Compare conservative gradient boosting with its logistic blend"
    )
    parser.add_argument(
        "--data",
        default="data/raw/Variant III.csv",
        help="Path to Variant III.csv",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Optional reproducible row sample size; omit to use all rows",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full-data comparison and save its summary and fold details."""
    args = parse_args()
    frame = load_data(args.data)
    if args.sample is not None:
        if args.sample <= 0:
            raise ValueError("--sample must be a positive integer")
        frame = frame.sample(n=min(args.sample, len(frame)), random_state=42)

    comparison = compare_models(frame)
    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "full_data_blend_vs_gradient_boosting.json"
    report_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    summary = pd.DataFrame(comparison["summary"]).T
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nFull fold results saved to {report_path}")


if __name__ == "__main__":
    main()
