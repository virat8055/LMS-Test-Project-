# Model Comparison and Confidence Threshold - Week 3

**Project 1:** AI Powered IT Support Ticket Classification and Resolution System | **Author:** Virat Singh Chauhan | **Date:** 25-12-2026

> **Status.** The transformer runs need a GPU and a Hugging Face download, which this workspace does not have. They are in `notebooks/05_transformers_colab.ipynb`, ready to run on a free Colab T4. Sections 1 and 3 hold the TF-IDF numbers now. The transformer rows will be filled from `reports/week3/model_comparison_*.csv` once the notebook has run.

## 1. Setup: same split, same rules for every model

| Item | Value |
|---|---|
| Data | `data/week3/text_label_counts.csv`: the Week 2 split (train 878,376 / valid 41,508 / test 30,169 tickets) as cleaned, PII-masked text, labels and counts. Metrics are computed on rows expanded by their counts, so they equal row-level metrics |
| Class weighting | Chosen on validation in Week 2: category none, priority none, department balanced |
| Families | (1) TF-IDF word 1-2 grams + Logistic Regression; (2) `all-MiniLM-L6-v2` sentence embeddings (frozen, 384 dims) + Logistic Regression, with C chosen on validation from 0.1 / 1 / 10 / 100; (3) fine-tuned `distilbert-base-uncased`, one model per target, trained on 30,000 tickets sampled by frequency, 2 epochs, learning rate 5e-5, batch 64, max length 48, class-weighted loss for department |
| Extra test | 55 hand-reworded tickets (`data/stress/reworded_tickets_v1.csv`) for category |
| Cost | Training time for all 3 targets, prediction time per ticket on 220 new texts, number of parameters, GPU need |

## 2. Results (test macro-F1)

| Family | Category | Priority | Department | Category on reworded tickets (accuracy) | Training time | ms per ticket | Parameters |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 1.000 | 0.392 | 0.775 | 0.345 | < 1 s (CPU) | < 0.1 | 911 features, about 0.01 M weights |
| MiniLM embeddings + LR | *from notebook 05* | | | | | | 22.7 M (frozen) |
| Fine-tuned DistilBERT | *from notebook 05* | | | | | | 66 M |

**What to expect, and how to read the gain.**

- **Category on the normal test split:** there is no room to gain (TF-IDF already scores 1.000). The comparison that matters is the reworded set, where TF-IDF gets 0.345. Pretrained embeddings know that "card was hit two times" is close to "charged twice", so this is where a gain should show.
- **Priority and department:** both are capped by the labels, not by the text model. The same text carries every priority, and the same issue goes to several teams (Week 2 error analysis). Each model can only choose one answer per issue sentence, so all three families should land near 0.39 and 0.77.
- **The decision rule:** a gain counts only if it is larger than about 0.01 macro-F1 on test, or a clear rise on the reworded set. It also has to justify the cost:
  - **Embeddings:** a 90 MB model, but no GPU needed to serve.
  - **Fine-tuning:** a GPU to train, a 260 MB model per target, and 3 models to maintain.

## 3. Confidence threshold: low confidence goes to manual triage

**Rule.**

- Confidence is the highest class probability.
- A ticket is routed automatically when its confidence is at or above the threshold. Otherwise it goes to a person.
- The threshold is the lowest one whose accuracy on auto-routed **validation** tickets reaches the target: category 0.95, department 0.90, priority 0.60. It is then applied to test.
- Code: `src/confidence.py`. The notebook 05 rule is the same.

**TF-IDF + Logistic Regression (test)**

| Target | Threshold | Auto-routed | Accuracy on auto-routed (no threshold) | Sent to a person | Share of all errors sent to a person |
|---|---|---|---|---|---|
| Department | 0.67 (from validation) | 63.5% | **0.901** (0.793) | 36.5% | 69.6% |
| Priority | none reaches 0.60 | 0% | - (0.491) | 100% | - |
| Category, test split | 0.00 (from validation) | 100% | 1.000 (1.000) | 0% | - |
| Category, reworded tickets, same rule | 0.00 | 100% | 0.364 | 0% | 0% |
| Category, reworded tickets, **fixed 0.90** | 0.90 | 7.3% | 0.50 | 92.7% | 94.3% |
| Category, test split, fixed 0.90 | 0.90 | 100% | 1.000 | 0% | - |

**Department trade-off** (test; choose the row that matches the support team's capacity)

| Threshold | Auto-routed | Accuracy on auto-routed | Errors sent to a person |
|---|---|---|---|
| 0.00 | 100% | 0.793 | 0% |
| 0.52 | 93.0% | 0.817 | 18% |
| 0.58 | 79.2% | 0.856 | 45% |
| **0.67** | **63.5%** | **0.901** | **70%** |
| 0.83 | 45.5% | 0.941 | 87% |
| 0.91 | 34.3% | 0.960 | 93% |
| 0.95 | 18.1% | 0.986 | 99% |

**Recommendations**

1. **Department: use 0.67.** It sends a third of tickets to a person but catches 70% of the mistakes. Most tickets sent to a person are ones the model would give to Engineering when Tier 2 may also handle them.
2. **Priority: do not auto-set.** No ticket gets above 0.57 confidence, so priority should be shown to the agent as a suggestion with its probability.
3. **Category: use a fixed 0.90, not the validation threshold.**
   - Validation never contains unfamiliar wording, so it picks "route everything".
   - Reworded tickets have clearly lower confidence: 0.58 when correct and 0.46 when wrong, against 0.999 on the test split. A 0.90 threshold keeps every normal ticket automatic and sends 93% of reworded ones to a person.
   - In production this is the most useful guard against new kinds of tickets.

## 4. After notebook 05 has run

1. Unzip `week3_results.zip` into the repository folder. It adds:
   - `reports/week3/model_comparison_*.csv`
   - the confidence curve figure
   - `data/week3/text_embeddings_minilm.csv`
2. Fill section 2 from `model_comparison_metrics.csv`, `model_comparison_stress.csv` and `model_comparison_costs.csv`, and section 3 from `model_comparison_confidence.csv`.
3. Re-run `python -m src.resolution_time`, so resolution time uses the MiniLM embedding instead of LSA.
