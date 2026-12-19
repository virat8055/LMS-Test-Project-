# Data Quality and Privacy Report - Week 1

**Project 1:** AI Powered IT Support Ticket Classification and Resolution System
**Data:** `IT_Support_Tickets_csv.bz2`, 1,500,000 tickets, 38 columns, Jan 2022 to Dec 2024
**Prepared by:** Virat Singh Chauhan | **Date:** 11-12-2026

**Reproduce the numbers:** every figure in this report comes from the following, all run with seed 42:

- `python -m src.data_audit` (outputs go to `reports/audit/`)
- query `q13_data_quality_checks` and query `q14_department_routing_outside_domain` in `sql/week1_queries.sql`
- `notebooks/01_text_eda.ipynb`

## 1. Summary

| # | Issue | Rows affected | Severity | Action |
|---|---|---|---|---|
| 1 | Ticket text comes from templates: 100 core issues, one per issue type | all | High | Do not trust random-split scores for category; add a reworded stress test set |
| 2 | Exact text repeats across train and test periods | 87.2% of test-period rows | High | Time-based split; deduplicate training text with counts as weights |
| 3 | Same text carries different priority labels | 129,096 unique texts (1,319,150 rows) | High | Priority needs features other than the text; set a realistic target (48.4% ceiling from issue type) |
| 4 | Same text carries different departments | 74,809 unique texts (950,381 rows) | Medium | Expected Tier 1 vs Tier 2 split; report top-2 accuracy as well |
| 5 | Declared `language` does not match the text | 83.3% of rows | Medium | Drop the column as a feature |
| 6 | Invalid resolution time (negative, over 720 h, or resolved before created) | 4,663 | Medium | Exclude from the resolution-time target |
| 7 | `sla_breach_margin` is not equal to target minus resolution time | 19,810 | Medium | Recompute from clean fields; never a feature |
| 8 | `sla_breached` flag disagrees with resolution time vs target | 11,052 | Medium | Recompute the flag from clean fields |
| 9 | Reopen count disagrees with the timestamps | 17,642 | Low | Not a feature; note for the data owner |
| 10 | Timestamp order broken (closed before resolved; first resolution after final) | 4,356; 6,445 | Low | Not used as features; report to the data owner |
| 11 | Satisfaction score on unresolved tickets | 587 | Low | Set to missing |
| 12 | Ticket sent to a specialist team outside its domain | 4,184 (0.28%) | Low | Keep, but list as possible misroutes |
| 13 | E-mail written as `name at domain` | 2,000 | Low | Normalise before hashing |
| 14 | Same customer, same issue, same day | 15 | Low | Possible double submission; flag |
| 15 | PII in free text | 0 hits | - | Masking still runs at ingestion |

There are no duplicate ticket ids and no fully duplicated rows (ignoring the id).

## 2. Exact and near-duplicate tickets

| Check | Result |
|---|---|
| Duplicate `ticket_id` | 0 |
| Rows identical on all fields except the id | 0 |
| Unique raw texts | 277,373 of 1,500,000. **1,222,627 rows (81.5%) repeat an earlier text exactly** |
| Unique texts after lower-casing and whitespace clean-up | 277,373 (no extra duplicates from case or spacing) |
| Unique core issues (greeting, opener, product mention and closer removed) | **100**, exactly one per `issue_type_id` |
| Near duplicates: TF-IDF (word 1-2 grams), cosine >= 0.8, 20,000 unique texts sampled | 96.8% have a near duplicate; median similarity to the nearest neighbour 0.887; **100% of near-duplicate pairs share the same issue type** |
| Test-period tickets (after 30-06-2024) whose exact text already appears in train (up to 31-12-2023) | 87.2% |
| Same customer, same core issue, same day | 15 rows |

**What this means.** Each ticket is a template: [greeting] + [opener] + core issue + [(on the product)] + [closer]. The wrappers make up 54% of all words and carry no information about the issue. Because each issue type is written as a single core sentence, any classifier can reach close to 100% on category and issue type by memorising 100 sentences. A random or time-based split cannot show how the model handles new wording, because almost every test text, or a near copy of it, is already in training.

**Actions**

- Use a time-based split: train up to Dec 2023, validation Jan-Jun 2024, test Jul-Dec 2024. This mirrors real use and is already in `config/config.yaml`.
- Train text models on unique texts with their counts as sample weights, so frequent templates do not dominate.
- Hold out some templates (openers and closers) to measure robustness to new wrappers.
- Build a small reworded stress set of about 300 tickets, written in different words, and report category accuracy on it separately.
- Flag the 15 same-customer, same-issue, same-day pairs as possible double submissions. They are too few to change any result.

## 3. Inconsistent labels

| Check | Result | Comment |
|---|---|---|
| Same text with more than one category | 0 | Category is consistent |
| Same text with more than one issue type | 0 | Issue type is consistent |
| Issue type belonging to more than one category | 0 | Clean hierarchy (100 types in 11 categories) |
| Same text with more than one priority | 129,096 unique texts (46.5%), 1,319,150 rows | The text does not decide priority |
| Best possible priority accuracy if the exact issue type is known | 48.4% | Hard ceiling for a text-only priority model |
| Same text with more than one department | 74,809 unique texts, 950,381 rows | Mostly the Tier 1 vs Tier 2 choice |
| Best possible department accuracy from issue type | 81.0% | Ceiling for a text-only department model |
| Specialist team outside its domain (e.g. Billing ticket to Security) | 4,184 (0.28%); worst is Subscription with 2,581 (1.8% of that category) | Likely misroutes; keep, but do not count as "correct" behaviour |
| Agent code prefix vs team (e.g. `T1-` vs Tier 1 Support) | 0 mismatches | Consistent |
| Declared language vs text language | 83.3% mismatch; every text is English and ASCII; declared language is spread evenly over regions | The column is not a real language field |
| `priority` to `sla_target_hours` | Exact 1-to-1 mapping (Urgent 4 h, High 24 h, Medium 72 h, Low 120 h) | `sla_target_hours` leaks priority |

**Rule checks on time and SLA fields** (from `q13_data_quality_checks` and the audit script):

| Rule | Rows failing |
|---|---|
| `resolution_time_hours` < 0 | 1,797 |
| `resolution_time_hours` > 720 (30 days) | 1,064 |
| `resolved_at` earlier than `created_at` | 1,802 |
| Any of the three above (excluded from the resolution-time target) | 4,663 |
| `closed_at` earlier than `resolved_at` | 4,356 |
| `first_resolved_at` later than `resolved_at` | 6,445 |
| `reopen_count` > 0 but only one resolution time | 8,018 |
| `reopen_count` = 0 but two different resolution times | 9,624 |
| First response later than resolution | 1,799 |
| `resolution_time_hours` greater than wall-clock hours | 30,880 |
| `sla_breached` disagrees with resolution time vs target | 11,052 |
| `sla_breached` = Yes on a ticket with no resolution | 587 |
| `sla_breach_margin` not equal to target minus resolution time | 19,810 |
| Satisfaction score on a ticket that is not Closed/Resolved | 587 |

`resolution_time_hours` is usually much smaller than the wall-clock time minus paused hours (median gap 15 h). It looks like business-hours or active-work time rather than calendar time. I will confirm the definition with the mentor before Week 3.

## 4. Personal information (PII)

### 4.1 Inventory

| Field | Kind | Distinct values | Risk |
|---|---|---|---|
| `customer_name` | direct identifier | 400 | High |
| `customer_email` | direct identifier | 1,055,202 | High |
| `customer_age` | personal attribute | 57 | Medium (re-identification when combined with other fields) |
| `customer_gender` | sensitive attribute | 3 | Medium (fairness and legal risk if used as a feature) |
| `assigned_to`, `resolved_by` | employee identifier (first name and initial) | 44 | Low to medium (staff performance data) |
| `issue_description` | free text | 277,373 | Scanned: no PII found |
| `resolution_notes` | free text | 10 | Scanned: no PII found |

### 4.2 Free-text scan

Every unique `issue_description` and `resolution_notes` value was scanned with these patterns (`src/pii.py`):

- e-mail
- e-mail written as "at"
- IPv4 and IPv6 address
- phone number
- card number
- credentials (password, API key, token or secret followed by a value)
- URL
- any first name or last name from the customer list

**There were 0 hits in both columns** (`reports/audit/pii_text_scan.csv`). The word "ip" does appear in Security tickets, but only as a phrase ("restrict access to certain ip addresses"), never with an actual address. New data may contain PII even though this file does not, so masking stays switched on at ingestion.

### 4.3 PII handling plan

1. **Raw data stays outside Git.** `data/raw/` and `data/interim/` are in `.gitignore`. The raw file is kept only on the project machine.
2. **Minimise at ingestion.** `src/load_to_sqlite.py` drops `customer_name` and `customer_email` before anything is written. The e-mail is first normalised (lower case, "at" replaced by "@") and then replaced by `customer_key`, a salted SHA-256 hash. The salt is read from the environment variable `TICKETS_PII_SALT`, never from code. Ticket history per customer still works through the key.
3. **Generalise attributes.** Age is stored only as a band (18-24 ... 65+). Gender is not loaded into the analysis database.
4. **Mask free text.** Every text passes through `mask_text()` before storage, training, embedding or prompting a language model. Matches become typed placeholders such as `<EMAIL>`, `<IPV4>`, `<PHONE>`, `<CREDENTIAL>` and `<NAME>` (angle-bracket format adopted in Week 2). The same function will run in the serving API on incoming tickets.
5. **Keep sensitive fields out of the models.** Gender and age are not model features. They are used only to check whether errors differ between groups (fairness check, Week 4/5).
6. **Pseudonymise staff.** Agent codes are not features. In reports they are shown as team-level aggregates only.
7. **No PII in outputs.** Notebooks never print names or e-mails, logs record ticket ids only, and suggested responses are checked with the same masker before they are shown.
8. **Access and retention.** Only project members get read access to the raw file, and it is deleted at the end of the internship. The hash salt is rotated if it is ever exposed.

## 5. Fields not known when a ticket is created

A model that triages a new ticket can only use what exists at submission time. Using anything else is leakage and inflates scores.

| When the value appears | Fields | Decision |
|---|---|---|
| At creation (allowed as inputs) | `issue_description`, `created_at`, `product`, `channel`, `region`, `subscription_type`, `customer_tenure_months`, `previous_tickets`, `customer_segment` | Features. Tenure and previous tickets must be the values at creation time |
| At creation but excluded | `language` (wrong), `customer_name`, `customer_email` (PII), `customer_age`, `customer_gender` (personal) | Not features |
| Set at triage (targets) | `category`, `issue_type_id`, `priority`, `assigned_team` | Targets only. One target is never a feature for another, since all four are predicted at the same moment |
| Derived from a target | `sla_target_hours` (from priority), `sla_breached` and `sla_breach_margin` (from resolution time) | Leakage; drop |
| Unclear | `issue_complexity_score` | It is strongly linked to resolution time (median 0.4 h at score 1, 24.5 h at score 10) and to priority. It is excluded until I confirm when it is filled in |
| During or after handling | `assigned_to`, `status`, `escalated`, `escalation_reason`, `reopen_count`, `first_response_time_hours`, `paused_hours`, `resolution_wallclock_hours`, `first_resolved_at`, `resolved_at`, `closed_at`, `resolved_by`, `customer_satisfaction_score` | Leakage; drop (`status` is used only to choose rows) |
| After resolution (targets) | `resolution_time_hours`, `resolution_notes` | Targets only |

The full list, with a reason for each field, is in `reports/audit/field_availability.csv`.

## 6. Cleaning rules adopted for Week 2

1. Resolution-time target: use only Closed or Resolved tickets with 0 <= hours <= 720 and resolved_at >= created_at, which gives 1,342,592 tickets. Model the target on a log scale.
2. Set the satisfaction score to missing on unresolved tickets, and recompute the SLA flag and margin from the cleaned fields.
3. Drop `language` and every leakage field listed in Section 5.
4. Normalise e-mails before hashing, and mask all text at ingestion.
5. Use a time-based split (seed 42), deduplicate training texts with counts as weights, and add a reworded stress set.
