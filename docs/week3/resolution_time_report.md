# Resolution Time Prediction - Week 3

**Project 1:** AI Powered IT Support Ticket Classification and Resolution System | **Author:** Virat Singh Chauhan | **Date:** 25-12-2026

**Where things are:**

- Code: `src/resolution_time.py`. Notebook: `notebooks/04_resolution_time_and_confidence.ipynb`.
- Tables: `reports/week3/resolution_time_*.csv`. Figure: `reports/figures/week3/resolution_time.png`.
- Seed 42.

## 1. Task

| Item | Definition |
|---|---|
| Target | `resolution_time_hours` |
| Rows used | Closed or Resolved tickets with 0 <= hours <= 720 and `resolved_at` >= `created_at` (Week 1 rule): 1,342,592 tickets |
| Split | Same dates as Weeks 1-2: train 2022-2023 (798,264), validation 2024 H1 (293,232), test 2024 H2 (251,096). Also reported on the test tickets with unseen wording (Week 2 split) |
| Features (known at creation or triage) | priority, category, product, channel, region, subscription type, customer segment, tenure, previous tickets, hour, weekday, month, ticket length in words and characters, text embedding of the cleaned text |
| Not used | Everything set during or after handling (`docs/week2/leakage_risk_log.md`), and `issue_complexity_score` (its timing is still unconfirmed) |
| Skewed target | Median 1.8 h, p90 34 h, p99 92 h. Models learn log1p(hours); predictions are mapped back with expm1 and clipped at 0 |
| Metrics | MAE (hours), median absolute error (hours), MAE on the log scale, and accuracy of three time buckets |
| Buckets | fast <= 1 h (30% of tickets), medium 1-8 h (42%), slow > 8 h (28%) |

**Text embedding.** This run uses a 32-dimension LSA embedding (TF-IDF + SVD fitted on train), because the workspace could not download a Sentence Transformer. Notebook 05 on Colab writes `data/week3/text_embeddings_minilm.csv`, and `src/resolution_time.py` uses it automatically when it is present. Since each cleaned text is one of 100 issue sentences, any embedding that tells the sentences apart carries the same information, so the result should change very little.

## 2. Results (test, 2024 H2, 251,096 tickets)

| Model | MAE (h) | Median AE (h) | MAE log | Bucket accuracy | Bucket macro-F1 |
|---|---|---|---|---|---|
| Global median | 10.745 | 1.570 | 1.000 | 0.418 | 0.197 |
| Median by priority (Week 1 baseline) | 10.623 | 2.160 | 0.960 | 0.418 | 0.197 |
| Median by priority x category | 10.293 | 1.925 | 0.883 | 0.511 | 0.459 |
| Median by issue text x priority (lookup) | 6.820 | 1.190 | 0.469 | 0.802 | 0.800 |
| Ridge regression, log target | 9.598 | 2.539 | 0.762 | 0.562 | 0.549 |
| Gradient boosting L2, log target, no text | 9.807 | 2.652 | 0.853 | 0.498 | 0.425 |
| Gradient boosting L2, log target, with text embedding | 6.577 | 1.424 | 0.454 | 0.810 | 0.808 |
| **Gradient boosting L1, log target, with text embedding** | **6.434** | 1.234 | **0.446** | **0.809** | **0.808** |

- **Against the Week 1 bar:** the bar was an MAE at least 10% below the median-by-priority baseline. The best model is 39% below it (6.43 h vs 10.62 h). **Met.**
- **Stability:** validation MAE is 6.41 h and test MAE is 6.43 h. On the test tickets with unseen wording, MAE is 6.16 h.
- **Gradient boosting** uses scikit-learn `HistGradientBoostingRegressor`:
  - 63 leaves, at least 200 rows per leaf, learning rate 0.08
  - early stopping on 10% of train, which gave 159 trees
  - training time about 30 s on 2 CPU cores
- **L1 vs L2 loss:** L1 (absolute error) predicts the median, which is what MAE rewards. It beats L2 on every metric except a slightly lower bucket accuracy (0.809 vs 0.810).

## 3. By priority (best model, test)

| Priority | Tickets | MAE (h) | Median AE (h) | Bucket accuracy |
|---|---|---|---|---|
| Low | 70,419 | 4.69 | 0.43 | 0.78 |
| Medium | 83,666 | 7.50 | 1.84 | 0.82 |
| High | 66,703 | 7.64 | 1.83 | 0.84 |
| Urgent | 30,308 | 4.92 | 1.16 | 0.76 |

## 4. Time buckets (best model, test, % of true bucket)

| True \ predicted | fast <= 1 h | medium 1-8 h | slow > 8 h |
|---|---|---|---|
| fast <= 1 h | **92.2** | 7.5 | 0.3 |
| medium 1-8 h | 9.7 | **84.3** | 6.0 |
| slow > 8 h | 0.5 | 35.3 | **64.2** |

Fast tickets are found reliably. A third of slow tickets are predicted as medium, because the long tail is hard to see in advance. Fast and slow are almost never swapped (0.3% and 0.5%).

## 5. Which features matter

Each feature group was shuffled on the test set and the increase in MAE on the log scale measured:

| Feature group shuffled | MAE-log increase |
|---|---|
| Text embedding | +0.847 |
| Category | +0.138 |
| Priority | +0.110 |
| Ticket length | +0.033 |
| Hour, weekday, month | 0.000 |
| Customer and channel fields | 0.000 |

The text decides most of the prediction, because it identifies which of the 100 issues the ticket is. The issue-text lookup alone gets 6.82 h MAE, and gradient boosting adds 0.39 h (6%) on top by combining text with priority and length. Customer, channel and time-of-day fields carry no signal.

## 6. Leakage checks for this task

| Risk | Decision |
|---|---|
| Priority as a feature | The brief asks for it. It is known once the ticket is triaged, before work starts. In production, use the agent's priority or the predicted one. With predicted priority (about 49% accurate) the result would lie between the model without priority and this one |
| Embedding or vectoriser fitted on all data | LSA fitted on training texts only; the Sentence Transformer is pretrained and frozen |
| Lookup medians computed on test | All medians come from training rows only |
| Invalid target values | Negative values, values over 720 h, and resolution before creation are removed by the Week 1 rule; no imputation |
| `resolution_time_hours` definition | Still unconfirmed: it is often much shorter than wall-clock time minus paused time (Week 1). The model predicts this field as recorded |
