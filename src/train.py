"""Build, train, and evaluate the project's baseline fraud models.

Preprocessing and evaluation helpers are shared by the experiment runners so
model comparisons use consistent feature handling and review-capacity metrics.
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "fraud_bool"
TEMPORAL_COLUMN = "month"
REVIEW_CAPACITY_RATE = 0.05
MODEL_NAMES = (
    "logistic_regression",
    "gradient_boosting",
    "catboost",
    "isolation_forest",
)


def load_data(path: str) -> pd.DataFrame:
    """Load the CSV and validate the target and time columns."""
    frame = pd.read_csv(path)
    if TARGET not in frame.columns:
        raise ValueError(f"Expected target column '{TARGET}' in {path}")
    if TEMPORAL_COLUMN not in frame.columns:
        raise ValueError(f"Expected temporal column '{TEMPORAL_COLUMN}' in {path}")
    if frame[TARGET].dropna().nunique() != 2:
        raise ValueError("The target must contain exactly two classes")
    return frame


def chronological_split(frame: pd.DataFrame):
    """Use earlier months for training, then one validation and one test month.

    The month column controls the split but is excluded from model features.
    """
    months = sorted(frame[TEMPORAL_COLUMN].dropna().unique())
    if len(months) < 3:
        raise ValueError("At least three distinct months are required")

    train_months = months[:-2]
    validation_month = months[-2]
    test_month = months[-1]
    train = frame[frame[TEMPORAL_COLUMN].isin(train_months)].copy()
    validation = frame[frame[TEMPORAL_COLUMN] == validation_month].copy()
    test = frame[frame[TEMPORAL_COLUMN] == test_month].copy()
    feature_columns = [
        column
        for column in frame.columns
        if column not in (TARGET, TEMPORAL_COLUMN)
    ]
    return (
        train[feature_columns],
        train[TARGET],
        validation[feature_columns],
        validation[TARGET],
        test[feature_columns],
        test[TARGET],
        train_months,
        validation_month,
        test_month,
    )


def build_pipeline(
    features: pd.DataFrame,
    model_name: str = "logistic_regression",
) -> Pipeline:
    """Create a preprocessing-and-model pipeline for a supported classifier.

    Logistic regression scales numeric features; tree-based boosting does not
    need that scaling.
    """
    if model_name not in ("logistic_regression", "gradient_boosting"):
        raise ValueError(f"Unknown model: {model_name}")

    preprocessing = build_preprocessor(
        features,
        scale_numeric=model_name == "logistic_regression",
        sparse_threshold=0.3 if model_name == "logistic_regression" else 0.0,
    )

    if model_name == "logistic_regression":
        classifier = LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            solver="lbfgs",
        )
    else:
        classifier = HistGradientBoostingClassifier(
            class_weight="balanced",
            learning_rate=0.08,
            max_iter=150,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        )

    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("classifier", classifier),
        ]
    )


def build_preprocessor(
    features: pd.DataFrame,
    scale_numeric: bool,
    sparse_threshold: float,
) -> ColumnTransformer:
    """Impute missing values and encode categories using training features.

    Unknown categories at prediction time are ignored by the one-hot encoder.
    """
    numeric_columns = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]

    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric_columns),
            ("categorical", Pipeline(categorical_steps), categorical_columns),
        ],
        sparse_threshold=sparse_threshold,
    )


def build_isolation_forest_pipeline(features: pd.DataFrame) -> Pipeline:
    """Build the preprocessing and anomaly detector used as a negative baseline."""
    return Pipeline(
        [
            (
                "preprocessing",
                build_preprocessor(
                    features,
                    scale_numeric=False,
                    sparse_threshold=0.3,
                ),
            ),
            (
                "classifier",
                IsolationForest(
                    n_estimators=300,
                    max_samples="auto",
                    contamination="auto",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def prepare_catboost_features(features: pd.DataFrame) -> pd.DataFrame:
    """Convert categorical columns to strings and give missing values a label."""
    prepared = features.copy()
    categorical_columns = prepared.select_dtypes(
        include=["object", "category", "string"]
    ).columns
    for column in categorical_columns:
        prepared[column] = (
            prepared[column].astype("string").fillna("__MISSING__").astype(str)
        )
    return prepared


def build_catboost_model(features: pd.DataFrame) -> CatBoostClassifier:
    """Create CatBoost with native categorical handling and balanced weights."""
    categorical_columns = features.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    classifier = CatBoostClassifier(
        iterations=400,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        cat_features=categorical_columns,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    return classifier


def blend_scores(first_scores: np.ndarray, second_scores: np.ndarray) -> np.ndarray:
    """Average two same-shaped score arrays for the baseline 50/50 blend."""
    if first_scores.shape != second_scores.shape:
        raise ValueError("Both score arrays must have the same shape")
    return (first_scores + second_scores) / 2


def predict_scores(
    model_name: str,
    model,
    features: pd.DataFrame,
) -> np.ndarray:
    """Return one fraud-oriented score per row for any supported model."""
    if model_name == "catboost":
        return model.predict_proba(prepare_catboost_features(features))[:, 1]
    if model_name == "isolation_forest":
        transformed = model.named_steps["preprocessing"].transform(features)
        # Isolation Forest gives lower scores to more anomalous rows; flip the
        # sign so every model's larger score means "rank this for review".
        return -model.named_steps["classifier"].score_samples(transformed)
    return model.predict_proba(features)[:, 1]


def evaluate(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> dict:
    """Score test rows and evaluate them at a caller-selected cutoff."""
    probabilities = model.predict_proba(X_test)[:, 1]
    return evaluate_scores(probabilities, y_test, threshold)


def evaluate_scores(
    probabilities: np.ndarray,
    y_test: pd.Series,
    threshold: float,
) -> dict:
    """Compute threshold metrics and ranking metrics from fraud scores."""
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "alerts": int(predictions.sum()),
        "review_rate": float(predictions.mean()),
        "accuracy": float((predictions == y_test.to_numpy()).mean()),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }


def threshold_for_capacity(scores: np.ndarray, capacity_rate: float) -> float:
    """Find a validation-score cutoff corresponding to a target review share.

    This cutoff is useful when carrying a threshold to a later period; ties at
    the cutoff can make the resulting alert count differ slightly from target.
    """
    if not 0 < capacity_rate <= 1:
        raise ValueError("capacity_rate must be greater than 0 and at most 1")
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("scores must be a non-empty array of finite values")

    alert_count = max(1, int(np.ceil(scores.size * capacity_rate)))
    return float(np.partition(scores, scores.size - alert_count)[scores.size - alert_count])


def evaluate_at_capacity(
    scores: np.ndarray,
    y_true: pd.Series,
    capacity_rate: float,
) -> dict:
    """Evaluate the exact highest-scoring fraction of rows as the review queue."""
    if not 0 < capacity_rate <= 1:
        raise ValueError("capacity_rate must be greater than 0 and at most 1")
    if scores.size != len(y_true) or scores.size == 0:
        raise ValueError("scores and labels must have the same non-zero length")
    if not np.isfinite(scores).all():
        raise ValueError("scores must contain only finite values")

    alert_count = max(1, int(np.ceil(scores.size * capacity_rate)))
    # Select exactly the capacity limit instead of applying a threshold that
    # could select extra rows when multiple scores are tied.
    selected_rows = np.argsort(-scores, kind="stable")[:alert_count]
    predictions = np.zeros(scores.size, dtype=int)
    predictions[selected_rows] = 1
    labels = y_true.to_numpy()

    return {
        "alerts_at_capacity": int(alert_count),
        "review_rate_at_capacity": float(alert_count / scores.size),
        "precision_at_capacity": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall_at_capacity": float(
            recall_score(labels, predictions, zero_division=0)
        ),
    }


def save_outputs(
    models: dict,
    metrics_by_model: dict,
    scores_by_model: dict,
    y_test: pd.Series,
) -> None:
    """Persist fitted models, metric JSON, and test-set confusion matrices."""
    model_dir = Path("models")
    report_dir = Path("reports")
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    for model_name, model in models.items():
        joblib.dump(model, model_dir / f"fraud_{model_name}.joblib")

    for model_name, probabilities in scores_by_model.items():
        threshold = metrics_by_model[model_name]["threshold"]
        predictions = (probabilities >= threshold).astype(int)
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            display_labels=["Legitimate", "Fraud"],
        )
        plt.title(f"{model_name.replace('_', ' ').title()} confusion matrix")
        plt.tight_layout()
        matrix_name = "confusion_matrix.png" if model_name == "logistic_regression" else f"confusion_matrix_{model_name}.png"
        plt.savefig(report_dir / matrix_name, dpi=150)
        plt.close()

    if "logistic_regression" in metrics_by_model:
        (report_dir / "metrics.json").write_text(
            json.dumps(metrics_by_model["logistic_regression"], indent=2),
            encoding="utf-8",
        )
    (report_dir / "comparison.json").write_text(
        json.dumps(metrics_by_model, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    """Define input and explicit model-selection options for the training run."""
    parser = argparse.ArgumentParser(description="Train a fraud classifier")
    parser.add_argument(
        "--data",
        default="data/raw/Variant III.csv",
        help="Path to Variant III.csv",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Optional number of rows to sample for a faster experiment",
    )
    parser.add_argument(
        "--models",
        "--model",
        dest="models",
        nargs="+",
        required=True,
        choices=MODEL_NAMES,
        help="One or more models to train (required)",
    )
    return parser.parse_args()


def main() -> None:
    """Train only selected models and report their validation/test results."""
    args = parse_args()
    frame = load_data(args.data)

    if args.sample is not None:
        if args.sample <= 0:
            raise ValueError("--sample must be a positive integer")
        frame = frame.sample(n=min(args.sample, len(frame)), random_state=42)

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
        train_months,
        validation_month,
        test_month,
    ) = chronological_split(frame)
    models = {}
    validation_scores_by_model = {}
    test_scores_by_model = {}
    metrics_by_model = {}
    for model_name in args.models:
        if model_name == "catboost":
            model = build_catboost_model(X_train)
            model.fit(prepare_catboost_features(X_train), y_train)
        elif model_name == "isolation_forest":
            model = build_isolation_forest_pipeline(X_train)
            # Fit only on legitimate applications so the detector learns
            # normal behavior rather than the known fraud examples.
            model.fit(X_train.loc[y_train == 0])
        else:
            model = build_pipeline(X_train, model_name)
            model.fit(X_train, y_train)
        models[model_name] = model

        validation_scores = predict_scores(model_name, model, X_validation)
        validation_scores_by_model[model_name] = validation_scores
        test_scores_by_model[model_name] = predict_scores(model_name, model, X_test)
        threshold = threshold_for_capacity(
            validation_scores,
            REVIEW_CAPACITY_RATE,
        )
        # The validation-selected cutoff is reused on the test month; separate
        # exact-capacity metrics below compare ranking at a fixed queue size.
        validation_alerts = int((validation_scores >= threshold).sum())
        metrics = evaluate_scores(
            test_scores_by_model[model_name],
            y_test,
            threshold,
        )
        metrics.update(
            evaluate_at_capacity(
                test_scores_by_model[model_name],
                y_test,
                REVIEW_CAPACITY_RATE,
            )
        )
        metrics["trial_capacity_rate"] = REVIEW_CAPACITY_RATE
        metrics["validation_alerts"] = validation_alerts
        metrics["validation_rows"] = len(X_validation)
        metrics["validation_review_rate"] = validation_alerts / len(X_validation)
        metrics["train_months"] = [int(month) for month in train_months]
        metrics["validation_month"] = int(validation_month)
        metrics["test_month"] = int(test_month)
        metrics["train_rows"] = len(X_train)
        metrics["test_rows"] = len(X_test)
        metrics_by_model[model_name] = metrics

    if {
        "logistic_regression",
        "gradient_boosting",
    }.issubset(args.models):
        blend_name = "logistic_gradient_blend"
        blend_validation_scores = blend_scores(
            validation_scores_by_model["logistic_regression"],
            validation_scores_by_model["gradient_boosting"],
        )
        blend_test_scores = blend_scores(
            test_scores_by_model["logistic_regression"],
            test_scores_by_model["gradient_boosting"],
        )
        blend_threshold = threshold_for_capacity(
            blend_validation_scores,
            REVIEW_CAPACITY_RATE,
        )
        validation_alerts = int((blend_validation_scores >= blend_threshold).sum())
        blend_metrics = evaluate_scores(blend_test_scores, y_test, blend_threshold)
        blend_metrics.update(
            evaluate_at_capacity(
                blend_test_scores,
                y_test,
                REVIEW_CAPACITY_RATE,
            )
        )
        blend_metrics["trial_capacity_rate"] = REVIEW_CAPACITY_RATE
        blend_metrics["validation_alerts"] = validation_alerts
        blend_metrics["validation_rows"] = len(X_validation)
        blend_metrics["validation_review_rate"] = validation_alerts / len(X_validation)
        blend_metrics["train_months"] = [int(month) for month in train_months]
        blend_metrics["validation_month"] = int(validation_month)
        blend_metrics["test_month"] = int(test_month)
        blend_metrics["train_rows"] = len(X_train)
        blend_metrics["test_rows"] = len(X_test)
        blend_metrics["blend_method"] = "Arithmetic mean of positive-class scores"
        blend_metrics["components"] = ["logistic_regression", "gradient_boosting"]
        metrics_by_model[blend_name] = blend_metrics
        test_scores_by_model[blend_name] = blend_test_scores

    save_outputs(models, metrics_by_model, test_scores_by_model, y_test)
    print(json.dumps(metrics_by_model, indent=2))


if __name__ == "__main__":
    main()
