# Bank Account Fraud Detection

A beginner-friendly machine learning engineering project using the
[Bank Account Fraud Dataset (NeurIPS 2022)](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022).
It predicts `fraud_bool` and demonstrates reproducible data preparation, training,
evaluation, model serialization, and automated tests.

For a plain-language history of the EDA, modeling experiments, results, and
limitations, see the [fraud model experiments report](docs/fraud_model_experiments.md)
or its [results-first notebook companion](docs/fraud_model_experiments.ipynb).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Download the data

Configure the [Kaggle API](https://www.kaggle.com/docs/api), then run:

```bash
python src/download_data.py
```

Alternatively, download `Variant III.csv` manually and place it at
`data/raw/Variant III.csv`.

The dataset is large. Only the raw and generated artifact directories are ignored
by Git; Kaggle credentials should never be added to this repository.

## Train

```bash
python src/train.py \
  --data "data/raw/Variant III.csv" \
  --models gradient_boosting
```

Useful options:

```bash
python src/train.py --help
python src/train.py --data "data/raw/Variant III.csv" --sample 100000 --models logistic_regression
python src/train.py --data "data/raw/Variant III.csv" --models logistic_regression gradient_boosting
```

Choose one or more models with the required `--models` option:
`logistic_regression`, `gradient_boosting`, `catboost`, and `isolation_forest`.
Only the selected models are trained. When both logistic regression and
gradient boosting are selected, the script also evaluates their 50/50 score
blend; the blend itself is not a separately trained model.

The training script reserves the final month as a test set and the previous
month as a validation set, excluding the month column from features. It trains
each selected model on the same chronological split. CatBoost receives
categorical columns as native categorical features. For each selected model, it
chooses a score threshold on the validation month that targets a trial review
capacity of 5%, then evaluates that threshold on the held-out test month. When
both blend components are selected, it also evaluates their arithmetic mean
with a threshold selected on the same validation month. The test
review rate at a validation-selected threshold can differ from 5% if score
distributions shift. Reports also include precision and recall at an exact
5%-of-test-rows review capacity, giving a same-capacity comparison across
models. The Isolation Forest is fit only on legitimate training rows; anomaly
scores are oriented so more unusual examples receive higher scores. Reports
include alert count, review rate, precision, recall, F1, ROC-AUC, PR-AUC, and
confusion matrices.

The side-by-side metrics, including each selected model's
validation-selected threshold, are written to `reports/comparison.json`.
Logistic-regression metrics are also written to `reports/metrics.json` when
logistic regression is selected. Individual models and confusion matrices are
written to `models/` and `reports/`. The blend is a scoring recipe over the two
saved component models. Artifacts for unselected models are not regenerated.

## Tune gradient boosting

Compare a small set of gradient-boosting configurations with rolling
month-based validation:

```bash
python -m src.tune_gradient_boosting --data "data/raw/Variant III.csv"
```

By default this uses a reproducible 100,000-row sample and validates on months
3 through 6, leaving the final month out of tuning. Pass `--sample 1000000` to
use all rows. Candidates keep preprocessing and balanced class weights fixed
and disable internal early stopping for consistent manual iteration
comparisons. Results, including per-month precision/recall at 5% review
capacity, are written to `reports/gradient_boosting_tuning.json`.

## Compare logistic/gradient-boosting blends

Compare logistic regression and the conservative tuned gradient-boosting model
with fixed logistic/boosting probability weights (10/90, 15/85, 20/80, 25/75,
30/70, 50/50, and 75/25), and an equal-weight rank average:

```bash
python -m src.tune_blends --data "data/raw/Variant III.csv"
```

By default, this uses a reproducible 100,000-row sample and rolling validation
months 3 through 6; the final month is excluded. Pass `--sample 1000000` to use
all rows. Results, including standalone component metrics and each blend's
precision/recall at 5% review capacity, are written to
`reports/logistic_gradient_blend_tuning.json`. The conservative boosting
configuration was selected using these same validation months, so treat this
comparison as exploratory rather than an unbiased final estimate.

## Tune logistic regularization in the blend

Compare logistic-regression regularization strengths while holding the blend
weight at 15% logistic / 85% gradient boosting and keeping the conservative
boosting configuration fixed:

```bash
python -m src.tune_blend_logistic --data "data/raw/Variant III.csv"
```

The sweep tests `C` values of 0.01, 0.1, 1, and 10; smaller `C` means stronger
regularization. By default, it uses a reproducible 100,000-row sample and
rolling validation months 3 through 6. Pass `--sample 1000000` to use all rows.
Results are written to `reports/logistic_blend_c_tuning.json`. As with the
weight comparison, these validation results are exploratory because the
boosting configuration was selected using these same months.

## Tune boosting in the fixed blend

Compare small one-parameter-at-a-time changes around the conservative
gradient-boosting configuration while holding logistic `C=0.1` and the blend
weight at 15% logistic / 85% boosting:

```bash
python -m src.tune_blend_boosting --data "data/raw/Variant III.csv"
```

The sweep varies one parameter at a time, including `max_leaf_nodes`,
`min_samples_leaf`, `l2_regularization`, and `learning_rate`, while leaving the
other boosting parameters fixed. By default, it uses a reproducible 100,000-row
sample and rolling validation months 3 through 6. Pass `--sample 1000000` to
use all rows. Results are written to `reports/blend_boosting_tuning.json`.
Treat these results as exploratory because the conservative configuration was
selected using these same validation months.

To compare only the conservative reference with 350 and 650 iterations, run:

```bash
python -m src.tune_blend_boosting \
  --data "data/raw/Variant III.csv" \
  --max-iter-only
```

This focused comparison writes to `reports/blend_max_iter_tuning.json`.

## Compare the selected blend with boosting alone

Compare conservative gradient boosting with the fixed 15/85 blend using all
rows and the same rolling validation months:

```bash
python -m src.compare_blend_to_boosting --data "data/raw/Variant III.csv"
```

The blend uses logistic `C=0.1`; both models use the same forward-in-time
training folds. Pass `--sample 100000` for a faster exploratory run. Results,
including fold-level differences, are written to
`reports/full_data_blend_vs_gradient_boosting.json`.

## Explore the data

Open [`notebooks/fraud_eda.ipynb`](notebooks/fraud_eda.ipynb) in Jupyter or VS
Code and run the cells from top to bottom for guided data-quality, fraud-rate,
feature, temporal, missingness/sentinel, outlier, and correlation analysis. It
also includes a feature-availability review and a modeling decision log. The
notebook reads the CSV from `data/raw/`; the dataset is not copied into it.

## Test

```bash
pytest -q
```
