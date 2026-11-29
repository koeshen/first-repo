"""Rebuild report figures from saved experiment results and the source CSV."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = ROOT / "docs" / "figures"
DATA_PATH = ROOT / "data" / "raw" / "Variant III.csv"


def load_report(filename: str) -> dict:
    """Read a saved experiment report, with an actionable missing-file error."""
    path = REPORT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run the corresponding experiment first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(figure, filename: str) -> None:
    """Apply consistent layout, save a high-resolution image, and close it."""
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_monthly_fraud_rate() -> None:
    """Show how the share of fraud-labeled applications varies by month."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    frame = pd.read_csv(DATA_PATH, usecols=["month", "fraud_bool"])
    monthly = frame.groupby("month")["fraud_bool"].agg(["size", "sum", "mean"])
    overall_rate = frame["fraud_bool"].mean() * 100

    figure, axis = plt.subplots(figsize=(9, 5))
    bars = axis.bar(
        monthly.index.astype(str),
        monthly["mean"] * 100,
        color="#386cb0",
    )
    axis.axhline(
        overall_rate,
        color="#e6550d",
        linestyle="--",
        label=f"Overall rate: {overall_rate:.2f}%",
    )
    for bar, row in zip(bars, monthly.itertuples()):
        axis.annotate(
            f"{row.sum:,} fraud\nof {row.size:,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axis.set(
        title="Fraud rate changes from month to month",
        xlabel="Dataset month",
        ylabel="Applications labeled fraud (%)",
    )
    axis.set_ylim(0, monthly["mean"].max() * 100 * 1.3)
    axis.legend()
    save_figure(figure, "monthly_fraud_rate.png")


def plot_initial_models() -> None:
    """Compare initial models by fraud caught in the top five percent."""
    report = load_report("comparison.json")
    model_names = [
        ("logistic_regression", "Logistic regression"),
        ("gradient_boosting", "Gradient boosting"),
        ("catboost", "CatBoost"),
        ("logistic_gradient_blend", "50/50 blend"),
        ("isolation_forest", "Isolation Forest"),
    ]
    labels = [label for name, label in model_names]
    recalls = [
        report[name]["recall_at_capacity"] * 100 for name, _ in model_names
    ]

    figure, axis = plt.subplots(figsize=(9, 5))
    bars = axis.bar(labels, recalls, color="#4c78a8")
    for bar, recall in zip(bars, recalls):
        axis.annotate(
            f"{recall:.1f}%",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    axis.set(
        title="Initial models: fraud found in the top 5% of test applications",
        xlabel="Model",
        ylabel="Fraud cases found (%)",
    )
    axis.tick_params(axis="x", labelrotation=15)
    axis.set_ylim(0, max(recalls) * 1.2)
    save_figure(figure, "initial_model_comparison.png")


def plot_gradient_boosting_tuning() -> None:
    """Plot recall and PR-AUC together to compare boosting candidates."""
    report = load_report("gradient_boosting_tuning.json")
    candidates = report["candidates"]
    figure, axis = plt.subplots(figsize=(9, 6))
    for name, result in candidates.items():
        is_leader = name == "conservative"
        axis.scatter(
            result["mean_recall_at_5pct"] * 100,
            result["mean_pr_auc"],
            s=100 if is_leader else 65,
            color="#d62728" if is_leader else "#4c78a8",
            zorder=3,
        )
        axis.annotate(
            name.replace("_", " "),
            (
                result["mean_recall_at_5pct"] * 100,
                result["mean_pr_auc"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set(
        title="Gradient-boosting candidates on rolling validation",
        xlabel="Mean fraud found in top 5% reviewed (%)",
        ylabel="Mean PR-AUC (higher is better)",
    )
    axis.grid(alpha=0.25)
    save_figure(figure, "gradient_boosting_tuning.png")


def plot_blend_weights() -> None:
    """Show how the logistic share relates to recall and ranking quality."""
    report = load_report("logistic_gradient_blend_tuning.json")
    candidates = report["candidates"]
    weight_candidates = {
        "conservative_gradient_boosting": 0,
        "lr10_gb90_probability": 10,
        "lr15_gb85_probability": 15,
        "lr20_gb80_probability": 20,
        "lr25_gb75_probability": 25,
        "lr30_gb70_probability": 30,
        "lr50_gb50_probability": 50,
        "lr75_gb25_probability": 75,
        "logistic_regression": 100,
    }
    ordered = sorted(
        (
            (weight, candidates[name])
            for name, weight in weight_candidates.items()
        ),
        key=lambda item: item[0],
    )
    weights = [item[0] for item in ordered]
    recall = [item[1]["mean_recall_at_5pct"] * 100 for item in ordered]
    average_precision = [item[1]["mean_pr_auc"] for item in ordered]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(weights, recall, marker="o", color="#386cb0")
    axes[0].set(
        title="Fraud found at 5% review capacity",
        xlabel="Logistic-regression share of blend (%)",
        ylabel="Mean recall (%)",
    )
    axes[1].plot(weights, average_precision, marker="o", color="#e6550d")
    axes[1].set(
        title="Ranking quality",
        xlabel="Logistic-regression share of blend (%)",
        ylabel="Mean PR-AUC",
    )
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.suptitle("Changing the blend weight (logistic C=1 in this sweep)")
    save_figure(figure, "blend_weight_sweep.png")


def plot_logistic_c_sweep() -> None:
    """Compare regularization strengths on the fixed 15/85 blend."""
    report = load_report("logistic_blend_c_tuning.json")
    ordered = sorted(
        report["candidates"].values(),
        key=lambda candidate: candidate["C"],
    )
    c_values = [candidate["C"] for candidate in ordered]
    recall = [candidate["mean_recall_at_5pct"] * 100 for candidate in ordered]
    average_precision = [candidate["mean_pr_auc"] for candidate in ordered]

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].plot(c_values, recall, marker="o", color="#386cb0")
    axes[0].set(
        title="Recall at 5% capacity",
        xlabel="Logistic C (smaller means stronger regularization)",
        ylabel="Mean recall (%)",
    )
    axes[0].set_ylim(71.9, 72.1)
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axes[1].plot(c_values, average_precision, marker="o", color="#e6550d")
    axes[1].set(
        title="Ranking quality",
        xlabel="Logistic C (log scale)",
        ylabel="Mean PR-AUC",
    )
    axes[1].set_ylim(0.519, 0.523)
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    for axis in axes:
        axis.set_xscale("log")
        axis.grid(alpha=0.25)
    figure.suptitle(
        "Logistic regularization in the fixed 15/85 blend "
        "(zoomed axes; differences are tiny)"
    )
    save_figure(figure, "logistic_c_sweep.png")


def plot_boosting_parameter_sweeps() -> None:
    """Plot the one-at-a-time boosting experiments against their reference."""
    parameter_report = load_report("blend_boosting_tuning.json")
    iteration_report = load_report("blend_max_iter_tuning.json")
    candidates = dict(parameter_report["candidates"])
    candidates.update(iteration_report["candidates"])
    candidate_order = [
        ("conservative_reference", "Reference"),
        ("max_leaf_nodes_15", "Leaves 15"),
        ("max_leaf_nodes_63", "Leaves 63"),
        ("min_samples_leaf_50", "Min leaf 50"),
        ("min_samples_leaf_150", "Min leaf 150"),
        ("l2_regularization_5", "L2 5"),
        ("l2_regularization_20", "L2 20"),
        ("learning_rate_0.02", "Rate 0.02"),
        ("learning_rate_0.04", "Rate 0.04"),
        ("max_iter_350", "350 iterations"),
        ("max_iter_650", "650 iterations"),
    ]
    labels = [label for _, label in candidate_order]
    recall = [
        candidates[name]["mean_recall_at_5pct"] * 100
        for name, _ in candidate_order
    ]
    average_precision = [
        candidates[name]["mean_pr_auc"] for name, _ in candidate_order
    ]
    positions = np.arange(len(labels))

    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for axis, values, title, ylabel, color in (
        (
            axes[0],
            recall,
            "Fraud found at 5% review capacity",
            "Mean recall (%)",
            "#386cb0",
        ),
        (
            axes[1],
            average_precision,
            "Ranking quality",
            "Mean PR-AUC",
            "#e6550d",
        ),
    ):
        axis.scatter(positions, values, color=color, s=60)
        axis.axhline(values[0], color="#555555", linestyle="--", linewidth=1)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
    axes[1].set_xticks(positions, labels, rotation=30, ha="right")
    figure.suptitle(
        "One-at-a-time changes to the conservative boosting setup "
        "(logistic C=0.1; 15/85 blend)"
    )
    save_figure(figure, "boosting_parameter_sweeps.png")


def plot_full_data_comparison() -> None:
    """Show fold-by-fold performance for boosting and the fixed blend."""
    report = load_report("full_data_blend_vs_gradient_boosting.json")
    folds = report["folds"]
    months = [fold["validation_month"] for fold in folds]
    metrics = (
        ("recall_at_5pct", "Fraud found at 5% review capacity", "Recall (%)", True),
        (
            "precision_at_5pct",
            "Share of reviewed cases that were fraud",
            "Precision (%)",
            True,
        ),
        ("pr_auc", "Ranking quality", "PR-AUC", False),
    )
    model_styles = (
        (BOOSTING_NAME, "Conservative boosting", "#386cb0"),
        (BLEND_NAME, "15/85 blend", "#e6550d"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for axis, (metric, title, ylabel, as_percent) in zip(axes, metrics):
        for model_name, label, color in model_styles:
            values = [fold[model_name][metric] for fold in folds]
            if as_percent:
                values = [value * 100 for value in values]
            axis.plot(months, values, marker="o", label=label, color=color)
        axis.set_title(title)
        axis.set_xlabel("Validation month")
        axis.set_ylabel(ylabel)
        axis.set_xticks(months)
        axis.grid(alpha=0.25)
    axes[0].legend()
    figure.suptitle("Full-data rolling comparison (one million applications)")
    save_figure(figure, "full_data_model_comparison.png")


BOOSTING_NAME = "conservative_gradient_boosting"
BLEND_NAME = "logistic_C_0.1_blend_15_85"


def main() -> None:
    """Generate all report figures from the expected saved inputs."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_monthly_fraud_rate()
    plot_initial_models()
    plot_gradient_boosting_tuning()
    plot_blend_weights()
    plot_logistic_c_sweep()
    plot_boosting_parameter_sweeps()
    plot_full_data_comparison()
    print(f"Experiment plots saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
