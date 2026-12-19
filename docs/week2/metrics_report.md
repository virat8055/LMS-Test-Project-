# Metrics Report - Week 2 TF-IDF Baselines

**Project 1:** AI Powered IT Support Ticket Classification and Resolution System | **Author:** Virat Singh Chauhan | **Date:** 19-12-2026

**Setup.**

- **Input:** cleaned ticket text (`docs/week2/cleaning_log.md`), with TF-IDF on word 1-2 grams fitted on training text only.
- **Models:**
  - Logistic Regression (C = 1)
  - Multinomial Naive Bayes (alpha = 0.1)
  - Linear SVM (C = 1)
  - Each trained without and with balanced class weights.
- **Reference baselines:**
  - the most frequent class
  - a "text lookup", which predicts the majority label each cleaned text had in training
- **Data:**
  - train: 2022-2023, 878,376 tickets
  - validation: 2024 H1, 41,508 tickets
  - test: 2024 H2, 30,169 tickets
  - Validation and test contain only wording never seen in an earlier period.
- **Seed:** 42.

**Where things are:**

- All numbers come from `python -m src.train_baselines` or `notebooks/03_baseline_classifiers.ipynb`.
- Raw tables: `reports/week2/metrics_summary.csv`, `per_class_test.csv` and `threshold_analysis.csv`.
- Figures: `reports/figures/week2/`.

## 1. Headline results (test set)

| Target | Best text model | Accuracy | Macro-F1 | Most-frequent baseline (accuracy / macro-F1) | Week 1 bar |
|---|---|---|---|---|---|
| Category | any model | 1.000 | 1.000 | 0.089 / 0.015 | Macro-F1 >= 0.95 on test (met) and >= 0.85 on reworded tickets (**not met: 0.29-0.33**) |
| Priority | Logistic Regression, Urgent threshold 0.25 | 0.452 | 0.414 | 0.334 / 0.125 | Beat the issue-type lookup (met: 0.414 vs 0.392 macro-F1) |
| Department | Logistic Regression or NB, balanced | 0.793 | 0.775 | 0.325 / 0.098 | Accuracy >= 0.78 (met), Security recall >= 0.95 (met: 1.00) |

Validation and test agree to within 0.005 macro-F1 for every model and threshold, so the choices made on validation carried over to test. Adding back the 2024 tickets with already-seen wording changes macro-F1 by less than 0.005.

## 2. Full comparison (test set)

| Target | Model | Weights | Accuracy | Balanced acc. | Macro-F1 | Weighted F1 | Extra |
|---|---|---|---|---|---|---|---|
| Category | Most frequent class | - | 0.089 | 0.091 | 0.015 | 0.015 | |
| Category | LR / NB / SVM | none or balanced | 1.000 | 1.000 | 1.000 | 1.000 | 0.35-0.36 accuracy on reworded tickets |
| Priority | Most frequent class | - | 0.334 | 0.250 | 0.125 | 0.167 | Urgent recall 0.00 |
| Priority | Text lookup | - | 0.491 | 0.422 | 0.392 | 0.457 | Urgent recall 0.00, QWK 0.488 |
| Priority | Logistic Regression | none | 0.491 | 0.422 | 0.392 | 0.457 | Urgent recall 0.00, under-prioritised 35.0% |
| Priority | Naive Bayes | none | 0.489 | 0.424 | 0.401 | 0.460 | Urgent recall 0.02 |
| Priority | Linear SVM | none | 0.491 | 0.422 | 0.392 | 0.457 | same as LR |
| Priority | LR / NB / SVM | balanced | 0.427 | 0.446 | 0.358 | 0.370 | Urgent recall 0.62, under-prioritised 27.6%, QWK 0.500 |
| Department | Most frequent class | - | 0.325 | 0.200 | 0.098 | 0.159 | Security recall 0.00 |
| Department | Text lookup | - | 0.769 | 0.782 | 0.701 | 0.686 | Tier 2 recall 0.00 |
| Department | Logistic Regression / SVM | none | 0.769 | 0.782 | 0.701 | 0.686 | Tier 2 recall 0.00 |
| Department | Naive Bayes | none | 0.793 | 0.813 | 0.771 | 0.759 | Tier 2 recall 0.21 |
| Department | LR / NB / SVM | balanced | 0.793 | 0.814 | 0.775 | 0.763 | Tier 2 recall 0.23, Security recall 1.00 |

QWK is quadratic weighted kappa, which counts how far off a priority prediction is. Under-prioritised is the share of tickets given a lower priority than their true one.

**The three algorithms give the same predictions.** The cleaned text has only 100 distinct values, so each model learns one decision per text. Differences come from the class weights, not from the algorithm.

## 3. Per-class results (test set, Logistic Regression)

**Category:** precision, recall and F1 are 1.000 for all 11 classes, with or without weights. The support per class is 2,659 to 2,972.

**Priority**

| Class | Support | Precision (none / balanced) | Recall (none / balanced) | F1 (none / balanced) |
|---|---|---|---|---|
| Low | 8,438 | 0.558 / 0.558 | 0.701 / 0.701 | 0.621 / 0.621 |
| Medium | 10,080 | 0.452 / 0.452 | 0.469 / 0.469 | 0.460 / 0.460 |
| High | 8,016 | 0.457 / 0.000 | 0.520 / 0.000 | 0.486 / 0.000 |
| Urgent | 3,635 | 0.000 / 0.245 | 0.000 / 0.616 | 0.000 / 0.351 |

**Department**

| Class | Support | Precision (none / balanced) | Recall (none / balanced) | F1 (none / balanced) |
|---|---|---|---|---|
| Billing | 4,917 | 0.885 / 0.885 | 1.000 / 1.000 | 0.939 / 0.939 |
| Engineering | 6,927 | 0.644 / 0.644 | 1.000 / 1.000 | 0.783 / 0.783 |
| Security | 2,442 | 0.870 / 0.870 | 1.000 / 1.000 | 0.931 / 0.931 |
| Tier 1 Support | 9,803 | 0.806 / 0.918 | 0.908 / 0.839 | 0.854 / 0.877 |
| Tier 2 Support | 6,080 | 0.000 / 0.675 | 0.000 / 0.232 | 0.000 / 0.345 |

## 4. Confusion matrices (test, Logistic Regression, balanced)

Figures with the three models side by side, normalised by true class:

- `reports/figures/week2/cm_category.png`
- `reports/figures/week2/cm_priority.png`
- `reports/figures/week2/cm_assigned_team.png`

The counts below are for the two targets that have errors.

**Priority** (rows = true, columns = predicted)

| | Low | Medium | High | Urgent |
|---|---|---|---|---|
| Low | 5,912 | 2,070 | 0 | 456 |
| Medium | 3,087 | 4,725 | 0 | 2,268 |
| High | 1,279 | 2,566 | 0 | 4,171 |
| Urgent | 313 | 1,082 | 0 | 2,240 |

**Department** (rows = true, columns = predicted)

| | Billing | Engineering | Security | Tier 1 | Tier 2 |
|---|---|---|---|---|---|
| Billing | 4,917 | 0 | 0 | 0 | 0 |
| Engineering | 0 | 6,927 | 0 | 0 | 0 |
| Security | 0 | 0 | 2,442 | 0 | 0 |
| Tier 1 Support | 0 | 900 | 0 | 8,225 | 678 |
| Tier 2 Support | 641 | 2,936 | 364 | 731 | 1,408 |

**Category:** the confusion matrix is diagonal; there are no errors.

## 5. Class imbalance

**Class weights.** Balanced weights are n / (k x n_class), computed from ticket counts. The effect is different for each target:

- **Priority:** Urgent recall goes from 0.00 to 0.62 and under-prioritised tickets fall from 35.0% to 27.6%. But macro-F1 drops from 0.392 to 0.358, because every High prediction becomes Urgent. The texts most likely to be Urgent are the same texts whose most common label is High.
- **Department:** macro-F1 rises from 0.701 to 0.775. Tier 2 Support is predicted at all (recall 0.23 instead of 0).
- **Category:** no change; the classes are already balanced.

**Threshold analysis (priority, Urgent).** Thresholds were chosen on validation and applied to test, using the unweighted Logistic Regression:

| Rule chosen on validation | Threshold | Urgent precision | Urgent recall | Tickets flagged Urgent | Macro-F1 | Accuracy |
|---|---|---|---|---|---|---|
| Urgent recall >= 0.90 | 0.09 | 0.170 | 0.914 | 64.9% | 0.227 | 0.306 |
| Maximum Urgent F1 | 0.11 | 0.245 | 0.616 | 30.3% | 0.358 | 0.427 |
| Maximum macro-F1 | 0.25 | 0.237 | 0.341 | 17.3% | **0.414** | **0.452** |
| Default (argmax) | - | 0.000 | 0.000 | 0.0% | 0.392 | 0.491 |

The balanced model gives the same three points at thresholds 0.20, 0.23 and 0.44. The curve is in `reports/figures/week2/threshold_urgent.png`.

**Threshold analysis (department, Security).** Security recall is 1.00 for every threshold from 0.02 to 0.90, with precision 0.870 at the default. Above 0.90, recall falls quickly (0.67 at 0.91). A Security threshold is not needed.

## 6. Why accuracy can mislead

| Case | Accuracy | What it hides |
|---|---|---|
| Priority, always predict Medium | 0.334 | Three of four classes are never predicted; macro-F1 is 0.125 |
| Priority, unweighted LR | 0.491 (highest) | It never predicts Urgent, the class that matters most. The balanced model has lower accuracy (0.427) but catches 62% of Urgent tickets |
| Department, always predict Tier 1 | 0.325 | Security, which must not be missed, has recall 0 |
| Department, unweighted LR | 0.769 | Tier 2 Support, 20% of tickets, is never predicted |
| Category, any model | 1.000 | On 55 reworded tickets the same models score 0.35-0.36. The 1.000 measures memorised template sentences |

With imbalanced classes, accuracy is dominated by the large classes. Macro-F1, per-class recall and a check on unseen wording are needed alongside it.

## 7. Other experiments

| Experiment (Logistic Regression, balanced, 300k training rows) | Target | Macro-F1 |
|---|---|---|
| Text only | Priority | 0.358 |
| Text + creation-time metadata (product, channel, region, plan, segment, tenure, previous tickets, hour, weekday) | Priority | 0.360 |
| Text + `issue_complexity_score` (timing unconfirmed) | Priority | 0.360 |
| Text only | Department | 0.775 |
| Text + creation-time metadata | Department | 0.775 |
| Train on 2023 only (after Tier 2 started), no weights | Department | 0.771 (vs 0.701 on 2022-2023) |
| Leakage demo: + `sla_target_hours` | Priority | 1.000 |
| Leakage demo: + agent code prefix | Department | 1.000 |
