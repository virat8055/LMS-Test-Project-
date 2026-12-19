# Cleaning Log - Week 2

**Project 1:** AI Powered IT Support Ticket Classification and Resolution System | **Author:** Virat Singh Chauhan | **Date:** 19-12-2026

This is the record of every cleaning decision in the Week 2 preprocessing pipeline: what was done, why, and how many tickets it touched.

**Where things are:**

- Code: `src/preprocess.py` (text), `src/split.py` (duplicates and split) and `src/build_dataset.py` (puts it all together).
- Counts: `reports/week2/cleaning_counts.csv`, `reports/week2/duplicate_summary.csv` and `reports/week2/split_summary.csv`.
- Rebuild everything with `python -m src.build_dataset`.

## 1. Text cleaning steps (applied in this order)

| # | Step | Decision | Why | Rows changed (of 1,500,000) |
|---|---|---|---|---|
| 1 | ascii | Convert Unicode to plain ASCII (accents dropped, smart quotes replaced) | One spelling per word, so the vectoriser sees one token | 0 (no non-ASCII text in this data) |
| 2 | pii | Replace e-mails, IPs, phone numbers, card numbers, credentials and URLs with `<EMAIL>`, `<IPV4>`, `<IPV6>`, `<PHONE>`, `<CARD>`, `<CREDENTIAL>`, `<URL>` | Models, logs and later language-model prompts must never see personal data. The placeholder keeps the fact that, for example, an address was mentioned | 0 (no PII in the text; checked again in Week 1) |
| 3 | signature | Remove a trailing sign-off with a name ("Regards, Priya S."), "--" signature blocks and "Sent from my iPhone" | A signature is not part of the issue and often contains a name | 0 (no signatures in this data) |
| 4 | lowercase | Lower-case everything except the placeholders | "Login" and "login" mean the same; upper-case placeholders stay distinct from normal words | 1,500,000 (100%) |
| 5 | greeting | Remove a leading greeting (hello, hi, hi there, hi team, hey, good morning/afternoon, dear support/team, team) | The same greetings appear in every category and carry no signal | 1,269,853 (84.7%) |
| 6 | opener | Remove a stock opener (7 phrases, e.g. "quick question -", "hoping you can help:", "not sure this is the right place, but") | Same reason | 1,295,389 (86.4%) |
| 7 | product | Remove "(on the <product>)" | Product is already a structured field, and keeping it would let the text model learn product instead of issue | 369,923 (24.7%) |
| 8 | closer | Remove a stock closing sentence (9 phrases, e.g. "please advise.", "thanks in advance.") | Same reason as greetings | 1,332,896 (88.9%) |
| 9 | whitespace | Collapse spaces and repeated punctuation, trim edge punctuation | Tidy tokens | 928,480 (61.9%) |
| - | check | Rows left empty after cleaning | Each needs a decision if it appears | 0 |

**Order matters.** PII and signatures are handled before lower-casing, because the name and signature patterns rely on capital letters.

**Result.** The 277,373 different raw texts become 100 cleaned texts, exactly one per issue type.

## 2. Things deliberately NOT done

| Decision | Why |
|---|---|
| No stop-word removal | Words like "not", "never" and "no" change meaning ("is not syncing"). TF-IDF already down-weights very common words |
| No stemming or lemmatising | With 100 distinct sentences it would make no difference. It can be revisited for real free text |
| Digits kept | Codes such as 404, 500, 429 and "2fa" are strong signals |
| Labels not edited | Same text with different priorities is kept as it is. It is a property of the data (see the error analysis), not something to "fix" by hand |
| No rows dropped for classification | Every ticket has a category, priority and department at creation, including Cancelled ones. The Week 1 rules for invalid resolution times apply only to the resolution-time task |

## 3. Columns used and dropped

| Kept for Week 2 | Dropped |
|---|---|
| `ticket_id`, `created_at`, `issue_description` -> `clean_text` | `customer_name`, `customer_email`, `customer_age`, `customer_gender` (personal data; never loaded) |
| Targets: `category`, `priority`, `assigned_team` | `language` (does not match the text, Week 1) |
| Creation-time metadata for the feature test: `product`, `channel`, `region`, `subscription_type`, `customer_segment`, `customer_tenure_months`, `previous_tickets`, hour and weekday of `created_at` | Everything set after triage. These are listed in `docs/week2/leakage_risk_log.md`. `sla_target_hours`, `assigned_to` and `issue_complexity_score` are loaded only to demonstrate leakage, never as features |

## 4. Duplicates

| Decision | Detail | Count |
|---|---|---|
| Near-duplicate definition | Same text after lower-casing and removing punctuation and extra spaces (`cluster_key`) | 277,373 clusters |
| Flag, do not delete | Duplicates are separate tickets from different customers; their labels count | 1,222,627 rows repeat an earlier ticket in their cluster (`is_first_in_cluster = False`) |
| Collapse in training | Training rows with the same cleaned text and label become one row with the count as sample weight. This gives the same loss as using every row, and training runs in seconds | 878,376 training rows -> at most 100 texts x labels |
| Exclude from evaluation | A validation or test ticket whose cluster first appeared in an earlier period is flagged `seen_text` and left out | 549,947 rows |

## 5. Split

| Decision | Detail |
|---|---|
| Type | Time-based hold-out (dates in `config/config.yaml`) |
| Train | 2022-01-01 to 2023-12-31: 878,376 tickets |
| Validation | 2024-01-01 to 2024-06-30, wording never seen before: 41,508 tickets |
| Test | 2024-07-01 to 2024-12-30, wording never seen before: 30,169 tickets |
| Near-duplicates | Each cluster belongs to the period of its first ticket, so no cluster spans two splits. Checked: 0 clusters cross, and 0 valid/test texts appear in train |
| Known limit | The 100 cleaned core issues appear in every split. Grouping on them would put whole issue types on one side. This is why a separate reworded stress set was added (`data/stress/reworded_tickets_v1.csv`, 55 tickets) |
| Seed | 42 for every sample and model (`src/config.set_seed`) |

## 6. Changes and fixes made during Week 2

| Change | Reason |
|---|---|
| PII placeholder format changed from `[EMAIL]` to `<EMAIL>` | Matches the project brief |
| Credential pattern tightened: the value must contain a digit or symbol and be at least 4 characters | A reworded test ticket, "Password is right but the site still says login failed", was wrongly masked as `<CREDENTIAL>`. Real secrets such as "password: hunter2" are still masked. A unit test covers both cases |
| Linear SVM `max_iter` raised from 1,000 to 50,000 | The first run stopped before converging, because the count weights are large. After the change it matches the other models |
