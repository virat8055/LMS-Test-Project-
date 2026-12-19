# Leakage Risk Log - Week 2

**Project 1:** AI Powered IT Support Ticket Classification and Resolution System | **Author:** Virat Singh Chauhan | **Date:** 19-12-2026

Leakage means a model sees information during training or evaluation that it will not have when it triages a real new ticket. This log lists every field and every pipeline step that could leak, the decision taken, and how it was checked.

Status values:

- **Blocked:** prevented in code.
- **Checked:** tested, and no leak was found.
- **Open:** a decision is still pending.

## 1. Fields

| # | Field | Risk | Decision | Evidence / check | Status |
|---|---|---|---|---|---|
| F1 | `sla_target_hours` | Fixed 1-to-1 function of priority (Urgent 4 h, High 24 h, Medium 72 h, Low 120 h) | Never a feature | Adding it gives priority macro-F1 = **1.000** (vs 0.358 text only) | Blocked |
| F2 | `assigned_to`, `resolved_by` | The agent code prefix (T1-, T2-, ENG-, BIL-, SEC-) is the department | Never a feature | Adding the prefix gives department macro-F1 = **1.000** (vs 0.775) | Blocked |
| F3 | `issue_complexity_score` | When it is filled in is unknown; it is linked to priority (r = 0.37) and to resolution time | Excluded until the mentor confirms when it is set | Within an issue type its link to priority is almost zero (mean r = 0.02). Adding it moves macro-F1 from 0.358 to 0.360, so it adds nothing beyond the text | Open (timing) |
| F4 | `status`, `escalated`, `escalation_reason`, `reopen_count` | Set while the ticket is handled | Never features | Not loaded as features | Blocked |
| F5 | `first_response_time_hours`, `paused_hours`, `resolution_time_hours`, `resolution_wallclock_hours` | Exist only after handling or resolution | Never features for triage; resolution time is a target in Week 3+ | Not loaded as features | Blocked |
| F6 | `first_resolved_at`, `resolved_at`, `closed_at` | Exist only after resolution | Never features | Not loaded | Blocked |
| F7 | `sla_breached`, `sla_breach_margin` | Derived from resolution time | Never features | Not loaded | Blocked |
| F8 | `customer_satisfaction_score` | Exists only after closure | Never a feature | Not loaded | Blocked |
| F9 | `resolution_notes` | Written at resolution | Target for the suggested-response task only | Not loaded in Week 2 | Blocked |
| F10 | `issue_type_id` | Set at triage; the fine-grained label | Not a feature for category, priority or department (it would hand over the category directly) | Used only to explain errors | Blocked |
| F11 | Other targets as features | Category, priority and department are all predicted at the same moment | One target is never an input for another | Each model uses text (plus metadata in the metadata test) only | Blocked |
| F12 | `customer_tenure_months`, `previous_tickets` | Could be measured after the ticket (for example, a count that includes this ticket or later ones) | Allowed, but must be the value at creation time | No measurable effect on any target (macro-F1 unchanged), so the risk is low. The definition will be confirmed with the data owner | Checked |
| F13 | `language` | Not a leak, but wrong (does not match the text) | Dropped | Week 1 audit | Blocked |
| F14 | `customer_name`, `customer_email`, `customer_age`, `customer_gender` | Privacy; a name or e-mail could also identify repeat customers in train and test | Never loaded into the Week 2 data | `USECOLS` in `src/build_dataset.py` | Blocked |
| F15 | `created_at` (hour, weekday) | Safe: known at creation. The calendar date itself is not used as a feature | Hour and weekday only, in the metadata test | Macro-F1 unchanged | Checked |

## 2. Pipeline steps

| # | Step | Risk | Decision | Check | Status |
|---|---|---|---|---|---|
| S1 | Train/test split | A random split puts the same wording in train and test | Time-based hold-out: train 2022-2023, validation 2024 H1, test 2024 H2 | Date ranges do not overlap (notebook 02, section 4) | Blocked |
| S2 | Near-duplicates across splits | 81.5% of tickets repeat earlier wording | Clusters (same text after lower-casing and punctuation removal) are assigned to the period of their first ticket. Later repeats are flagged `seen_text` and left out of validation and test | 0 clusters cross splits; 0 validation or test texts appear in train | Blocked |
| S3 | Cleaned core issues across splits | After cleaning there are only 100 sentences, and all appear in every split | Accepted: grouping on them would put whole issue types on one side and make training impossible | Measured separately with 55 reworded tickets: category accuracy 0.35-0.36 against 1.00 on test | Open (data limit) |
| S4 | TF-IDF vocabulary and IDF | Fitting on all data lets test words shape the features | Vectoriser fitted on training texts only | `run_text_baselines` | Blocked |
| S5 | Class weights | Computing weights on all data uses test label counts | Weights computed from training labels only | `balanced_weights(y_train, counts)` | Blocked |
| S6 | Threshold choice | Picking the threshold on test overstates results | Every threshold is chosen on validation and then applied to test | Validation and test macro-F1 differ by at most 0.005 | Blocked |
| S7 | Model choice and settings | Comparing many settings on test and reporting the best | Settings fixed in advance (C = 1, alpha = 0.1). Comparisons are read on validation; test is reported once | Validation tables in `metrics_summary.csv` | Blocked |
| S8 | Training on collapsed duplicates | Counts in the weights could carry information from other splits | Counts come only from training rows | `aggregate(train, target)` | Blocked |
| S9 | Text cleaning | Cleaning rules written by looking at test tickets | Rules come from the Week 1 EDA of all text, but they only remove wrapper phrases and contain no label information. The cleaner works row by row and does not learn anything | Same rules for every split | Checked |
| S10 | PII masking | Raw PII reaching models, logs or saved files | Masking runs before vectorising; PII columns are never loaded | Unit tests in `tests/test_week2.py` | Blocked |
| S11 | Organisational drift (Tier 2 created in 2023) | Not leakage, but training on 2022 teaches a routing that no longer exists | Report both windows; use balanced weights or 2023+ training for department | Department macro-F1 0.701 (2022-2023, no weights) vs 0.771 (2023 only) | Checked |
| S12 | Future features in later weeks (embeddings, similar tickets) | Retrieving a similar ticket from the future, or one already labelled with the answer | Index only tickets created before the query ticket | To build in Week 3/4 | Open |
