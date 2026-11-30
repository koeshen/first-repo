"""Verify data handling, model pipelines, metrics, and tuning workflows."""

import sys
from argparse import Namespace

import joblib
import pandas as pd
import pytest

from src import train as training
from src.train import (
    build_catboost_model,
    build_isolation_forest_pipeline,
    build_pipeline,
    blend_scores,
    chronological_split,
    evaluate,
    evaluate_at_capacity,
    evaluate_scores,
    load_data,
    prepare_catboost_features,
    predict_scores,
    threshold_for_capacity,
)
from src.tune_gradient_boosting import rolling_validation_months
from src.tune_blends import (
    _blend_candidates,
    compare_blends,
    rank_average_scores,
    weighted_blend_scores,
)
from src.tune_blend_logistic import compare_logistic_c
from src.tune_blend_boosting import (
    BOOSTING_CANDIDATES,
    MAX_ITER_CANDIDATES,
    compare_boosting_candidates,
)
from src.compare_blend_to_boosting import compare_models


@pytest.fixture
def fraud_frame():
    """Provide a tiny three-month dataset with numeric and categorical inputs."""
    return pd.DataFrame(
        {
            "fraud_bool": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "month": [0] * 4 + [1] * 4 + [2] * 4,
            "amount": [
                10.0, 80.0, 12.0, 90.0,
                11.0, 85.0, 14.0, 95.0,
                13.0, 88.0, 15.0, 98.0,
            ],
            "device": [
                "linux", "windows", "linux", "mac",
                "linux", "windows", "linux", "mac",
                "linux", "windows", "linux", "mac",
            ],
        }
    )


def test_load_data_requires_target(tmp_path):
    """Reject input data that does not contain the fraud label."""
    path = tmp_path / "missing.csv"
    pd.DataFrame({"month": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="fraud_bool"):
        load_data(str(path))


def test_parse_args_requires_explicit_model_selection(monkeypatch):
    """Require the caller to choose at least one model before training."""
    monkeypatch.setattr(sys, "argv", ["train.py"])
    with pytest.raises(SystemExit) as error:
        training.parse_args()

    assert error.value.code == 2


def test_parse_args_accepts_one_or_more_models(monkeypatch):
    """Allow a caller to request one model or a set of models."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--models",
            "logistic_regression",
            "gradient_boosting",
        ],
    )

    assert training.parse_args().models == [
        "logistic_regression",
        "gradient_boosting",
    ]


@pytest.mark.parametrize(
    ("selected_models", "expected_results"),
    [
        (["gradient_boosting"], {"gradient_boosting"}),
        (
            ["logistic_regression", "gradient_boosting"],
            {
                "logistic_regression",
                "gradient_boosting",
                "logistic_gradient_blend",
            },
        ),
    ],
)
def test_main_trains_only_selected_models(
    fraud_frame,
    monkeypatch,
    selected_models,
    expected_results,
):
    """Train only requested models and blend only when both components exist."""
    monkeypatch.setattr(
        training,
        "parse_args",
        lambda: Namespace(
            data="unused.csv",
            sample=None,
            models=selected_models,
        ),
    )
    monkeypatch.setattr(training, "load_data", lambda path: fraud_frame)
    saved_results = {}

    def capture_outputs(models, metrics, scores, labels):
        saved_results["models"] = set(models)
        saved_results["metrics"] = set(metrics)

    monkeypatch.setattr(training, "save_outputs", capture_outputs)

    trained_models = []

    class StubModel:
        def fit(self, features, labels):
            return self

    def build_selected_pipeline(features, model_name):
        trained_models.append(model_name)
        return StubModel()

    monkeypatch.setattr(training, "build_pipeline", build_selected_pipeline)
    monkeypatch.setattr(
        training,
        "predict_scores",
        lambda model_name, model, features: pd.Series(
            range(len(features)),
            dtype=float,
        ).to_numpy(),
    )

    training.main()

    assert trained_models == selected_models
    assert saved_results["models"] == set(selected_models)
    assert saved_results["metrics"] == expected_results


def test_chronological_split_is_not_random(fraud_frame):
    """Keep entire months together and leave time metadata out of features."""
    X_train, y_train, X_validation, y_validation, X_test, y_test, train_months, validation_month, test_month = chronological_split(fraud_frame)
    assert train_months == [0]
    assert validation_month == 1
    assert test_month == 2
    assert list(X_train.columns) == ["amount", "device"]
    assert len(X_train) == 4
    assert len(X_validation) == 4
    assert len(X_test) == 4
    assert y_train.tolist() == [0, 1, 0, 1]
    assert y_validation.tolist() == [0, 1, 0, 1]
    assert y_test.tolist() == [0, 1, 0, 1]


def test_pipeline_and_evaluation(fraud_frame):
    """Check that the default pipeline trains and returns the metric contract."""
    X_train, y_train, _, _, X_test, y_test, _, _, _ = chronological_split(fraud_frame)
    model = build_pipeline(X_train)
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)

    assert set(metrics) == {
        "threshold",
        "alerts",
        "review_rate",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
    }


@pytest.mark.parametrize("model_name", ["logistic_regression", "gradient_boosting"])
def test_model_pipelines_fit_and_predict(fraud_frame, model_name):
    """Ensure each supported sklearn pipeline returns valid probabilities."""
    X_train, y_train, _, _, X_test, _, _, _, _ = chronological_split(fraud_frame)
    model = build_pipeline(X_train, model_name)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    assert len(probabilities) == len(X_test)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_catboost_model_fits_and_reloads_with_native_categorical_features(
    fraud_frame,
    tmp_path,
):
    """Preserve native category handling and predictions after serialization."""
    X_train, y_train, _, _, X_test, _, _, _, _ = chronological_split(fraud_frame)
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train.loc[X_train.index[0], "device"] = None
    X_test.loc[X_test.index[0], "device"] = None
    model = build_catboost_model(X_train)
    model.set_params(iterations=20)
    model.fit(prepare_catboost_features(X_train), y_train)

    model_path = tmp_path / "catboost.joblib"
    joblib.dump(model, model_path)
    reloaded_model = joblib.load(model_path)
    probabilities = reloaded_model.predict_proba(
        prepare_catboost_features(X_test)
    )[:, 1]
    assert len(probabilities) == len(X_test)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_isolation_forest_trains_only_on_legitimate_rows(fraud_frame):
    """Check anomaly scores can be generated after fitting legitimate rows only."""
    X_train, y_train, _, _, X_test, _, _, _, _ = chronological_split(fraud_frame)
    model = build_isolation_forest_pipeline(X_train)
    model.set_params(classifier__n_estimators=20)
    legitimate_rows = X_train.loc[y_train == 0]
    model.fit(legitimate_rows)

    anomaly_scores = predict_scores("isolation_forest", model, X_test)
    assert len(anomaly_scores) == len(X_test)
    assert all(score == score for score in anomaly_scores)


def test_blend_scores_averages_and_checks_shapes():
    """Average equal-weight scores and reject arrays with incompatible shapes."""
    first = pd.Series([0.2, 0.8]).to_numpy()
    second = pd.Series([0.6, 0.4]).to_numpy()
    assert blend_scores(first, second).tolist() == pytest.approx([0.4, 0.6])

    with pytest.raises(ValueError, match="same shape"):
        blend_scores(first, second[:1])


def test_weighted_and_rank_average_blends():
    """Check weighted blends, percentile-rank averaging, and invalid weights."""
    logistic_scores = pd.Series([0.1, 0.9, 0.4]).to_numpy()
    gradient_boosting_scores = pd.Series([0.4, 0.9, 0.3]).to_numpy()

    weighted_scores = weighted_blend_scores(
        logistic_scores,
        gradient_boosting_scores,
        logistic_weight=0.25,
    )
    rank_scores = rank_average_scores(
        logistic_scores,
        gradient_boosting_scores,
    )

    assert weighted_scores.tolist() == pytest.approx([0.325, 0.9, 0.325])
    assert rank_scores.tolist() == pytest.approx([0.5, 1.0, 0.5])
    assert _blend_candidates(
        logistic_scores,
        gradient_boosting_scores,
    )["lr10_gb90_probability"].tolist() == pytest.approx([0.37, 0.9, 0.31])
    assert _blend_candidates(
        logistic_scores,
        gradient_boosting_scores,
    )["lr15_gb85_probability"].tolist() == pytest.approx([0.355, 0.9, 0.315])
    assert _blend_candidates(
        logistic_scores,
        gradient_boosting_scores,
    )["lr20_gb80_probability"].tolist() == pytest.approx([0.34, 0.9, 0.32])
    assert _blend_candidates(
        logistic_scores,
        gradient_boosting_scores,
    )["lr30_gb70_probability"].tolist() == pytest.approx([0.31, 0.9, 0.33])
    with pytest.raises(ValueError, match="between 0 and 1"):
        weighted_blend_scores(
            logistic_scores,
            gradient_boosting_scores,
            logistic_weight=1.1,
        )


def test_blend_comparison_uses_forward_month_folds_and_excludes_last_month():
    """Keep all tuning workflows on forward folds and exclude the latest month."""
    rows = []
    for month in range(8):
        for row in range(24):
            fraud = int(row % 6 == 0)
            rows.append(
                {
                    "fraud_bool": fraud,
                    "month": month,
                    "signal": float(fraud * 2 + row / 24),
                    "device": "mobile" if row % 2 else "desktop",
                }
            )
    frame = pd.DataFrame(rows)

    results = compare_blends(frame)

    assert results["validation_months"] == [3, 4, 5, 6]
    assert results["final_month_excluded_from_comparison"] == 7
    assert set(results["candidates"]) == {
        "logistic_regression",
        "conservative_gradient_boosting",
        "lr10_gb90_probability",
        "lr15_gb85_probability",
        "lr20_gb80_probability",
        "lr25_gb75_probability",
        "lr30_gb70_probability",
        "lr50_gb50_probability",
        "lr75_gb25_probability",
        "rank_average",
    }
    assert all(
        len(candidate["folds"]) == 4
        for candidate in results["candidates"].values()
    )

    c_results = compare_logistic_c(frame)
    assert c_results["validation_months"] == [3, 4, 5, 6]
    assert c_results["blend"] == {
        "logistic_weight": 0.15,
        "gradient_boosting_weight": 0.85,
    }
    assert set(c_results["candidates"]) == {
        "logistic_C_0.01",
        "logistic_C_0.1",
        "logistic_C_1",
        "logistic_C_10",
    }

    boosting_results = compare_boosting_candidates(frame, MAX_ITER_CANDIDATES)
    assert boosting_results["validation_months"] == [3, 4, 5, 6]
    assert boosting_results["blend"] == {
        "logistic_weight": 0.15,
        "gradient_boosting_weight": 0.85,
    }
    assert boosting_results["logistic_C"] == 0.1
    assert set(boosting_results["candidates"]) == {
        "conservative_reference",
        "max_iter_350",
        "max_iter_650",
    }
    reference = BOOSTING_CANDIDATES["conservative_reference"]
    for candidate in boosting_results["candidates"].values():
        assert {
            key: value
            for key, value in candidate["parameters"].items()
            if key != "max_iter"
        } == {
            key: value
            for key, value in reference.items()
            if key != "max_iter"
        }

    model_comparison = compare_models(frame)
    assert model_comparison["input_rows"] == len(frame)
    assert model_comparison["validation_months"] == [3, 4, 5, 6]
    assert model_comparison["blend_weights"] == {
        "logistic": 0.15,
        "gradient_boosting": 0.85,
    }
    assert len(model_comparison["folds"]) == 4
    for fold in model_comparison["folds"]:
        assert fold["blend_minus_boosting"]["recall_at_5pct"] == pytest.approx(
            fold["logistic_C_0.1_blend_15_85"]["recall_at_5pct"]
            - fold["conservative_gradient_boosting"]["recall_at_5pct"]
        )


def test_evaluate_scores_uses_the_selected_threshold_for_accuracy():
    """Ensure threshold-based predictions, alerts, and accuracy agree."""
    scores = pd.Series([0.8, 0.4, 0.7, 0.1]).to_numpy()
    labels = pd.Series([1, 0, 0, 1])
    metrics = evaluate_scores(scores, labels, threshold=0.5)

    assert metrics["alerts"] == 2
    assert metrics["accuracy"] == 0.5


def test_evaluate_at_capacity_selects_exact_top_fraction():
    """Select exactly the highest-scoring rows allowed by review capacity."""
    scores = pd.Series([0.1, 0.9, 0.3, 0.8, 0.2, 0.7, 0.4, 0.6, 0.5, 0.0]).to_numpy()
    labels = pd.Series([0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
    metrics = evaluate_at_capacity(scores, labels, 0.2)

    assert metrics["alerts_at_capacity"] == 2
    assert metrics["review_rate_at_capacity"] == 0.2
    assert metrics["precision_at_capacity"] == 1.0
    assert metrics["recall_at_capacity"] == 0.5


def test_threshold_matches_review_capacity():
    """Use a validation-score cutoff that yields the requested alert count."""
    scores = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]).to_numpy()
    threshold = threshold_for_capacity(scores, 0.2)
    assert threshold == 0.9
    assert int((scores >= threshold).sum()) == 2


def test_rolling_validation_folds_exclude_final_month():
    """Use historical months for validation while reserving the newest month."""
    frame = pd.DataFrame({"month": list(range(8))})
    assert rolling_validation_months(frame) == [3, 4, 5, 6]
