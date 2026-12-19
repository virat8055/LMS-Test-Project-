# AI Powered IT Support Ticket Classification and Resolution System

Project 1 of the 6-week hands-on project and training internship.
**Author:** Virat Singh Chauhan | **Mentor:** Tanmay Bhatia

When a ticket is created, the system will:

- predict its **category**, **priority** and **department**
- estimate its **resolution time**
- retrieve **similar past tickets**
- draft a **suggested response** for the agent

## Week 1 status: problem framing, data audit and text EDA

| Deliverable | File |
|---|---|
| Problem statement with metric plan (1 page) | [`docs/problem_statement.md`](docs/problem_statement.md) |
| Data dictionary | [`docs/data_dictionary.md`](docs/data_dictionary.md) |
| SQL query file | [`sql/week1_queries.sql`](sql/week1_queries.sql) (results in `reports/sql_outputs/`) |
| EDA notebook | [`notebooks/01_text_eda.ipynb`](notebooks/01_text_eda.ipynb) (figures in `reports/figures/`) |
| Data quality and privacy report (with PII handling plan) | [`docs/data_quality_privacy_report.md`](docs/data_quality_privacy_report.md) |
| Repository skeleton with fixed seeds | this repository (`config/config.yaml`, `src/config.py`) |

## Week 2 status: text preprocessing and classical baselines

| Deliverable | File |
|---|---|
| Preprocessing pipeline (reusable code) | [`src/preprocess.py`](src/preprocess.py), [`src/split.py`](src/split.py), [`src/build_dataset.py`](src/build_dataset.py); record of every cleaning decision in [`docs/week2/cleaning_log.md`](docs/week2/cleaning_log.md) |
| Baseline classification notebooks | [`notebooks/02_preprocessing_and_split.ipynb`](notebooks/02_preprocessing_and_split.ipynb), [`notebooks/03_baseline_classifiers.ipynb`](notebooks/03_baseline_classifiers.ipynb) (code in [`src/train_baselines.py`](src/train_baselines.py)) |
| Metrics report with per-class results and confusion matrices | [`docs/week2/metrics_report.md`](docs/week2/metrics_report.md) (figures in `reports/figures/week2/`, tables in `reports/week2/`) |
| Leakage risk log | [`docs/week2/leakage_risk_log.md`](docs/week2/leakage_risk_log.md) |
| Error analysis note | [`docs/week2/error_analysis.md`](docs/week2/error_analysis.md) |

**Week 2 results on the test set (2024 H2, unseen wording):**

| Target | Result | Detail |
|---|---|---|
| Category | macro-F1 1.000 | But 0.29-0.33 macro-F1 (0.35-0.36 accuracy) on 55 hand-reworded tickets: the models memorise the 100 template sentences |
| Priority | best macro-F1 0.414 (threshold chosen on validation) | The same text carries every priority, and no other field explains the rest |
| Department | macro-F1 0.775 with balanced weights | Billing, Engineering and Security recall 1.00. Errors are between Engineering, Tier 1 and Tier 2. Tier 2 Support only exists from 2023 |

## Repository layout

```
.
|-- config/
|   `-- config.yaml            seed (42), paths, cleaning rules, split dates
|-- data/                      raw/interim/processed are NOT in git (see .gitignore)
|   |-- raw/                   put IT_Support_Tickets_csv.bz2 here
|   |-- interim/               tickets.db (SQLite) built by the loader
|   |-- processed/             tickets_week2.pkl built by src.build_dataset
|   `-- stress/                reworded_tickets_v1.csv (55 hand-written test tickets, in git)
|-- docs/                      Week 1 documents
|   `-- week2/                 cleaning log, metrics report, leakage risk log, error analysis
|-- models/                    saved models (not in git)
|-- notebooks/
|   |-- 01_text_eda.ipynb
|   |-- 02_preprocessing_and_split.ipynb
|   `-- 03_baseline_classifiers.ipynb
|-- reports/
|   |-- audit/                 audit_summary.json, rule_checks.csv, pii_text_scan.csv, field_availability.csv
|   |-- figures/               EDA charts (week2/ = confusion matrices, threshold curve, split charts)
|   |-- sql_outputs/           one CSV per SQL query
|   `-- week2/                 metrics, per-class results, thresholds, cleaning and split counts
|-- sql/
|   `-- week1_queries.sql
|-- src/
|   |-- config.py              loads config, set_seed()
|   |-- data_io.py             reads the raw export with proper types
|   |-- text_utils.py          normalisation, boilerplate stripping, language check
|   |-- pii.py                 PII scan, masking, hashing, age bands
|   |-- load_to_sqlite.py      builds the SQLite star schema (PII removed)
|   |-- run_sql.py             runs every query in sql/week1_queries.sql
|   |-- data_audit.py          duplicates, label checks, PII scan, leakage table
|   |-- preprocess.py          Week 2 text cleaner (logged steps, sklearn transformer)
|   |-- split.py               near-duplicate clusters and time-based hold-out
|   |-- build_dataset.py       builds data/processed/tickets_week2.pkl
|   |-- evaluate.py            metrics, confusion matrices, threshold analysis
|   `-- train_baselines.py     TF-IDF + LogReg / Naive Bayes / Linear SVM
|-- tests/
|   |-- test_week1.py
|   `-- test_week2.py
|-- requirements.txt
`-- README.md
```

## How to reproduce Week 1

```bash
git clone https://github.com/virat8055/LMS-Test-Project-.git
cd LMS-Test-Project-
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. put the raw file in data/raw/  (IT_Support_Tickets_csv.bz2, or the decompressed CSV)
# 2. optional: set a private salt for hashing customer e-mails
export TICKETS_PII_SALT="choose-a-long-random-string"   # Windows: set TICKETS_PII_SALT=...

python -m src.load_to_sqlite     # about 1 minute, creates data/interim/tickets.db
python -m src.run_sql            # runs the 14 queries, saves reports/sql_outputs/*.csv
python -m src.data_audit         # writes reports/audit/*
jupyter notebook notebooks/01_text_eda.ipynb
python -m pytest -q tests        # quick checks on the helper functions
```

## How to reproduce Week 2

```bash
python -m src.build_dataset      # about 30 s: clean text, flag duplicates, split -> data/processed/
python -m src.train_baselines    # about 3 min: all baselines, thresholds, experiments -> reports/week2/
jupyter notebook notebooks/02_preprocessing_and_split.ipynb
jupyter notebook notebooks/03_baseline_classifiers.ipynb
```

All randomness goes through `src.config.set_seed()` with seed 42. This covers Python `random`, NumPy, `PYTHONHASHSEED`, and PyTorch when it is installed. Sampling in the notebook and the audit uses `random_state=42`.

## Dataset

- **Size:** 1,500,000 tickets and 38 columns, created 2022-01-01 to 2024-12-30.
- **Text:** a short English description, 5 to 33 words.
- **Labels:**
  - category: 11 classes
  - issue type: 100 classes
  - priority: 4 levels
  - department (assigned team): 5 classes
  - resolution time
  - resolution notes
- **Customer and handling fields:** customer profile fields, plus handling and SLA fields.

See the data dictionary for every column.

## Key Week 1 findings

- The ticket text is generated from templates. Only 100 distinct core issues remain after removing greetings and closers, exactly one per issue type. Category is therefore close to trivially predictable, so a reworded stress test is planned.
- Priority is weakly tied to the text: knowing the exact issue type gives at most 48.4% accuracy. Department is capped at 81% from the text.
- The `language` column does not match the text: every ticket is English.
- 4,663 tickets have invalid resolution times. There are SLA flag inconsistencies and timestamp order errors.
- No PII was found in the free text. Names and e-mails exist only in structured columns, and they are removed or hashed at load time.

## Data and privacy

Raw data, the SQLite database and models are never committed. Customer names and e-mails are dropped at ingestion, and a salted hash keeps per-customer history. Free text passes through `src/pii.py` masking. Details are in the data quality and privacy report.
