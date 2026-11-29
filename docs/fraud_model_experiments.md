# Bank Account Fraud: Experiments and Findings

This report tells the story of the modeling work on the Bank Account Fraud
Dataset, Variant III. It is written for readers who may not work with machine
learning every day. It explains what we tried, why we tried it, what the
measurements mean, and what conclusions the evidence supports.

For a cell-by-cell, results-first walkthrough with the same saved charts, see
the [notebook companion](fraud_model_experiments.ipynb).

## Executive summary

- The dataset contains **1,000,000 applications**, of which **11,030 (1.10%)**
  are labeled fraud. Fraud is rare, so a model can look accurate while missing
  most fraud.
- We evaluated models with a practical review limit: look at only the **5% of
  applications with the highest scores**. This resembles a team that can
  investigate only a limited number of cases.
- In an early, sampled test-month comparison, gradient boosting found **70 of
  107** fraud cases in that review queue. A simple logistic/boosting blend found
  **71**. This one-case difference was encouraging, but too small to establish
  that blending was better.
- Rolling validation on a 100,000-row sample suggested a **15% logistic /
  85% gradient-boosting blend**. Small changes to its weights and logistic
  regularization made little difference.
- On the full one-million-row dataset, **conservative gradient boosting alone
  performed slightly better than the blend** in all four validation months for
  recall and precision at the 5% review capacity. It is currently the simpler
  candidate to carry forward.
- These are educational experiments, **not proof of production performance**.
  The validation months informed model choices, and month 7 was used in earlier
  comparisons. A fresh future period is needed for an unbiased final assessment.

## 1. The dataset and what the EDA taught us

The [EDA notebook](../notebooks/fraud_eda.ipynb) examines the full dataset
before modeling.

![Fraud prevalence by dataset month](figures/monthly_fraud_rate.png)

The overall fraud rate is **1.103%**, but monthly rates vary from about **0.73%
to 1.57%**. That variation matters: a random train/test split can mix examples
from every period and make future performance look easier than it is. We
therefore favored time-ordered evaluation: train on earlier months, validate
on a later month.

Other EDA findings that shaped the experiments:

- The CSV has 34 columns. The EDA found no literal missing cells or exact
  duplicate rows.
- `device_fraud_count` is always zero in this dataset, so it cannot help
  distinguish fraud from legitimate applications.
- Some fields use `-1` as a special value. It may mean “unknown” or “not
  applicable”; it should not automatically be treated as an ordinary number or
  changed without checking the field definition.
- Some numeric features have extreme values or long tails. Those can be valid
  fraud signals, so we did not clip them blindly.
- `x1` and `x2` have strong apparent predictive signal, but their names do not
  explain what they represent. Their provenance and availability at the time of
  scoring need to be verified before relying on them.

The EDA helps us ask better questions; it does not prove that a feature causes
fraud or that a model will work in a real bank's systems.

## 2. How to read the model results

### The review-capacity question

Imagine that investigators can review only 5 out of every 100 applications.
The model ranks applications by its fraud score, and the top 5% form the review
queue. We measure:

- **Recall at 5% capacity:** Of all fraud cases in that month, what share made
  it into the review queue? A recall of 73% means the queue found about 73 out
  of every 100 fraud cases.
- **Precision at 5% capacity:** Of the applications in the queue, what share
  were actually fraud? A precision of 18% means about 18 out of every 100
  reviewed applications were fraud.
- **PR-AUC (average precision):** How well the model ranks fraud above
  legitimate applications across many possible queue sizes. It is useful for a
  rare outcome, but a higher PR-AUC does not guarantee better results at the
  particular 5% capacity we care about.

Accuracy is not a useful headline measure here. A model that called every
application legitimate would be correct about 98.9% of the time and still find
no fraud.

### What a “fold” means here

A rolling-validation fold is one forward-in-time practice round. For example,
to validate on month 4, the model trains only on earlier months. The folds in
the later tuning experiments validate on months **3, 4, 5, and 6**. Each month
has its own top-5% queue, so the results show how rankings perform across
different periods.

Unless noted otherwise, tuning experiments use a reproducible 100,000-row
sample. The final comparison uses all one million rows. Values averaged across
folds are simple averages of the four monthly results, not averages weighted by
month size.

## 3. First model comparison: simple baselines and alternatives

We started with logistic regression as a simple baseline, then compared it with
a histogram-based gradient-boosted tree. We also tried CatBoost, a 50/50
logistic/boosting blend, and Isolation Forest, an unsupervised anomaly detector.
The comparison used a 100,000-row sample: months 0–5 for training, month 6 for
validation, and month 7 for testing.

![Initial models ranked by fraud found in the test-month review queue](figures/initial_model_comparison.png)

The test month had **10,568 applications**, including **107 fraud cases**. A
5% queue contained **529 applications**.

| Model | Fraud found in top 5% | Recall | Precision | PR-AUC |
|---|---:|---:|---:|---:|
| Logistic regression | 59 / 107 | 55.1% | 11.2% | 0.254 |
| Gradient boosting | 70 / 107 | 65.4% | 13.2% | 0.486 |
| CatBoost | 68 / 107 | 63.6% | 12.9% | 0.461 |
| 50/50 logistic/boosting blend | 71 / 107 | 66.4% | 13.4% | 0.412 |
| Isolation Forest | 5 / 107 | 4.7% | 0.9% | 0.012 |

**What we learned**

- Gradient boosting was a clear improvement over logistic regression on this
  split. Its tree structure can capture nonlinear patterns and combinations of
  features that a linear model may miss.
- CatBoost was competitive, but did not beat gradient boosting in this test.
- The 50/50 blend found one more fraud case than gradient boosting in the
  529-case queue, but its overall PR-AUC was lower. This illustrates why we
  tracked both ranking quality and the operational 5% queue.
- Isolation Forest was a useful negative baseline: unusual applications were
  not necessarily fraudulent. Its results were close to what a poor ranking
  would achieve.

These are exploratory test-month results. Month 7 was examined repeatedly
during model comparisons, so it is no longer an untouched final test set.

## 4. Tuning gradient boosting

Next, we compared eight gradient-boosting parameter combinations on the
100,000-row sample using rolling validation on months 3–6. All candidates used
the same preprocessing, balanced class weights, and disabled internal early
stopping. The primary ranking rule was recall at 5% capacity, then PR-AUC.

![Gradient-boosting configurations compared on rolling validation](figures/gradient_boosting_tuning.png)

| Configuration | Learning rate | Iterations | Leaf limit | Minimum rows per leaf | L2 setting | Recall@5% | Precision@5% | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.08 | 150 | 31 | 20 | 1 | 68.7% | 16.9% | 0.4998 |
| Smaller trees | 0.05 | 300 | 15 | 50 | 5 | 69.6% | 17.0% | 0.5093 |
| Moderate trees | 0.05 | 300 | 31 | 50 | 5 | 69.9% | 17.1% | 0.5118 |
| More complex trees | 0.05 | 300 | 63 | 50 | 5 | 69.9% | 17.1% | 0.5081 |
| **Conservative** | **0.03** | **500** | **31** | **100** | **10** | **71.1%** | **17.4%** | **0.5165** |
| Strong regularization | 0.08 | 200 | 31 | 50 | 10 | 70.3% | 17.2% | **0.5169** |
| Faster learning | 0.12 | 150 | 31 | 50 | 5 | 70.5% | 17.3% | 0.5097 |
| L2 comparison | 0.05 | 300 | 31 | 20 | 10 | 70.7% | 17.3% | 0.5114 |

The conservative setup led on the main operational metric. Strong regularization
had the highest mean PR-AUC, but by a very small margin. The conservative
configuration improved average recall by about **2.4 percentage points** over
the tuning baseline while reviewing the same share of applications.

This led us to use the conservative configuration as the reference for later
blend experiments. This was a provisional selection on these validation
months, not a universal best setting.

## 5. Blending logistic regression and gradient boosting

A blend combines two models' scores. We tested fixed weights, where “15/85”
means 15% logistic-regression score and 85% gradient-boosting score. This
weight sweep used the default logistic `C=1`; later we tuned `C` separately.

![Blend weight results for recall and PR-AUC](figures/blend_weight_sweep.png)

| Logistic / boosting weight | Recall@5% | Precision@5% | PR-AUC |
|---|---:|---:|---:|
| Boosting alone (0/100) | 71.1% | 17.4% | 0.5165 |
| 10/90 | 71.5% | 17.5% | **0.5214** |
| **15/85** | **72.0%** | **17.6%** | 0.5210 |
| 20/80 | 71.8% | 17.6% | 0.5200 |
| 25/75 | 71.8% | 17.6% | 0.5186 |
| 30/70 | 71.7% | 17.6% | 0.5161 |
| 50/50 | 71.0% | 17.4% | 0.5011 |
| 75/25 | 67.8% | 16.6% | 0.4643 |
| Logistic regression alone (100/0) | 61.6% | 15.0% | 0.3186 |
| Rank-average blend | 69.1% | 16.9% | 0.4506 |

The 15/85 blend had the highest average recall among the probability blends in
this sweep, though neighboring weights were nearly tied. The rank-average blend
did not help. This was enough to nominate 15/85 for more testing, not enough to
conclude that it was better than boosting alone.

The first test-month comparison had also shown 71 fraud cases found by the
50/50 blend versus 70 by boosting. Because that test month had already been
used repeatedly, and the difference was one case, we treated it as a lead to
investigate rather than a final result.

## 6. Tuning logistic regularization

Logistic regression has a setting called `C`. Smaller `C` means stronger
regularization: the model is pushed toward simpler, less extreme coefficients.
We tested `C=0.01`, `0.1`, `1`, and `10` while holding the blend at 15/85 and
keeping the conservative boosting model fixed.

![Logistic C sweep; axes are zoomed to show tiny differences](figures/logistic_c_sweep.png)

| Logistic C | Recall@5% | Precision@5% | PR-AUC |
|---:|---:|---:|---:|
| 0.01 | 71.97% | 17.60% | 0.52098 |
| **0.1** | **72.01%** | **17.61%** | **0.52107** |
| 1 | 72.01% | 17.61% | 0.52100 |
| 10 | 72.01% | 17.61% | 0.52101 |

The results were almost identical. `C=0.1` was selected as the blend setting
for subsequent comparisons because it had a trivially higher PR-AUC, but the
observed difference is too small to be practically meaningful.

## 7. One-parameter-at-a-time boosting experiments

We then held the blend fixed at 15/85 and logistic `C=0.1`, changing one
boosting setting at a time around the conservative reference. The reference
parameters were learning rate 0.03, 500 iterations, 31 leaves, minimum leaf
size 100, and L2 regularization 10.

![Recall and PR-AUC for one-at-a-time boosting changes](figures/boosting_parameter_sweeps.png)

| One change from reference | Recall@5% | Precision@5% | PR-AUC |
|---|---:|---:|---:|
| **Conservative reference** | **72.01%** | **17.61%** | 0.5211 |
| Leaf limit 15 | 71.51% | 17.55% | 0.5097 |
| Leaf limit 63 | 69.83% | 17.06% | 0.5195 |
| Minimum leaf size 50 | 70.93% | 17.37% | 0.5202 |
| Minimum leaf size 150 | 71.30% | 17.48% | **0.5231** |
| L2 regularization 5 | 70.21% | 17.20% | 0.5194 |
| L2 regularization 20 | 71.57% | 17.52% | 0.5209 |
| Learning rate 0.02 | 70.58% | 17.31% | 0.5173 |
| Learning rate 0.04 | 70.47% | 17.26% | 0.5208 |
| 350 iterations | 71.07% | 17.37% | 0.5180 |
| 650 iterations | 71.03% | 17.38% | 0.5215 |

No tested change improved the reference's recall at 5% capacity. A minimum leaf
size of 150 and 650 iterations had slightly higher PR-AUC, but lower recall.
This is a good example of metrics answering different questions: a model can
rank well overall but still miss more fraud in the queue size the team can
actually review.

## 8. Full-data comparison: boosting alone versus the 15/85 blend

Because previous tuning used a 100,000-row sample, we reran the key head-to-head
comparison on **all one million applications**. Both models used the same
forward-in-time folds for months 3–6. The blend used logistic `C=0.1` and
weights of 15/85. The boosting model used the conservative parameters.

![Full-data fold comparison of boosting and the 15/85 blend](figures/full_data_model_comparison.png)

| Model | Mean recall@5% | Mean precision@5% | Mean PR-AUC |
|---|---:|---:|---:|
| **Conservative gradient boosting** | **73.42%** | **18.54%** | **0.5527** |
| 15/85 logistic/boosting blend | 73.18% | 18.48% | 0.5482 |

Boosting alone had higher recall and precision in **all four** validation
months. The blend had higher PR-AUC only in month 3; boosting had higher PR-AUC
in months 4, 5, and 6. The differences are modest, but there is no consistent
evidence here that the blend adds value. The simpler conservative boosting
model is the current leading candidate.

“Full data” means the full CSV was used to form these forward-in-time training
and validation folds. It does **not** mean we have an untouched test set.
Months 3–6 informed previous tuning choices, and month 7 was inspected in
earlier experiments.

## 9. Overall lessons

1. **Start from the real operating limit.** A model is useful only if it helps
   the review team find more fraud within its capacity. That is why recall and
   precision at 5% capacity matter more here than accuracy.
2. **Time matters.** Fraud prevalence and model performance change by month.
   Forward-in-time validation is more informative than a random split for this
   use case.
3. **Gradient boosting was a strong baseline.** It substantially outperformed
   logistic regression and the unsupervised anomaly detector in the initial
   comparison.
4. **More complexity did not reliably help.** The conservative tree setup
   remained strongest for the main capacity metric in the small parameter
   experiments.
5. **The blend was not confirmed by the larger-data comparison.** Small
   validation-sample gains did not persist when compared with boosting alone on
   the full dataset.
6. **A model score is not automatically a trustworthy probability.** Balanced
   class weights and blending affect score meaning. The experiments primarily
   evaluate ranking; probability calibration and operational thresholds would
   need separate, time-safe evaluation.
7. **Feature validity is part of model validity.** In particular, verify what
   `x1` and `x2` represent and whether they are available when a real decision
   would be made.

## 10. What remains unproven

- Month 7 was used as a test month early in the project, then viewed in
  subsequent model comparisons. It is not a pristine final holdout.
- Months 3–6 were reused for several tuning decisions. The best observed
  configuration may partly fit those periods.
- The full-data comparison uses more examples, which reduces sampling noise,
  but it does not remove selection bias from repeatedly using the same months.
- These results do not measure financial loss prevented, investigation cost,
  customer impact, or the accuracy of fraud labels.
- The feature meanings and scoring-time availability must be checked against a
  trusted data dictionary and a real scoring workflow.

The next step for a credible final claim is an untouched, later time period
(or a genuinely new dataset), with the model and review policy fixed before
that period is scored.

## Reproducing the figures

The plot script reads the experiment JSON files in `reports/` and the raw CSV
for monthly prevalence, then writes the images into `docs/figures/`:

```bash
python -m src.plot_experiment_results
```

The original CSV and generated JSON reports are not committed by default. To
rebuild a missing report, use the corresponding experiment runner described in
the [README](../README.md). For example:

```bash
python -m src.compare_blend_to_boosting --data "data/raw/Variant III.csv"
```
