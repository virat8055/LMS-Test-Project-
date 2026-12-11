# Data Dictionary - IT Support Tickets

**Project 1:** AI Powered IT Support Ticket Classification and Resolution System
**Source file:** `IT_Support_Tickets_csv.bz2` (1,500,000 rows, 38 columns, one row per ticket)
**Period covered:** 2022-01-01 to 2024-12-30
**Grain:** one ticket. `ticket_id` is unique, and no row repeats another apart from its id.

How to read the columns:

- **Known at creation?** says whether the value exists when the customer submits the ticket. Only those fields can be model inputs. Anything set later is leakage.
- **Use in modelling** gives the decision taken in Week 1.
- **Missing %** is measured on the full file. Almost all missing values belong to tickets that are not resolved yet (see `docs/data_quality_privacy_report.md`).

## 1. Raw columns

| # | Field | Type | Description | Example | Missing % | Known at creation? | Use in modelling |
|---|---|---|---|---|---|---|---|
| 1 | `ticket_id` | integer | Unique ticket number assigned by the help desk. | 2 | 0.00 | at creation | identifier - never a feature |
| 2 | `created_at` | datetime | When the customer raised the ticket (YYYY-MM-DD HH:MM). | 2024-09-03 15:58:00 | 0.00 | at creation | feature (time of day, weekday, month) |
| 3 | `issue_description` | text | Customer's message describing the problem. | "Two-factor authentication codes are not being delivered..." | 0.00 | at creation | main text input |
| 4 | `category` | categorical (11) | Top-level issue category. | Integrations & API | 0.00 | after triage | TARGET |
| 5 | `issue_type_id` | categorical (100) | Fine-grained issue type; prefix matches the category (e.g. billing_*). | integrations_api_docs_request | 0.00 | after triage | fine-grained TARGET / relevance label for similar tickets |
| 6 | `product` | categorical (6) | Product the ticket is about. | Desktop Client | 0.00 | at creation | feature |
| 7 | `channel` | categorical (5) | Channel the ticket came in through. | Self-Service | 0.00 | at creation | feature |
| 8 | `region` | categorical (6) | Customer's region. | North America | 0.00 | at creation | feature |
| 9 | `language` | categorical (6) | Declared customer language. Does not match the text, which is always English. | English | 0.00 | at creation | unreliable - does not match the text; do not use |
| 10 | `customer_name` | text | Customer's full name. | (masked) | 0.00 | at creation | PII - drop |
| 11 | `customer_email` | text | Customer's e-mail address; 2,000 rows written as 'name at domain'. | (masked) | 0.00 | at creation | PII - hash to customer_key, never a feature |
| 12 | `customer_age` | integer | Customer age in years (18-74). | 34 | 0.00 | at creation | personal data - band only, fairness checks only |
| 13 | `customer_gender` | categorical (3) | Customer gender: Female, Male, Other. | Male | 0.00 | at creation | sensitive - exclude from models, fairness checks only |
| 14 | `subscription_type` | categorical (4) | Plan: Free, Basic, Premium, Enterprise. | Premium | 0.00 | at creation | feature |
| 15 | `customer_tenure_months` | integer | Months since the customer joined (0-71). | 7 | 0.00 | at creation | feature (must be as of creation date) |
| 16 | `previous_tickets` | integer | Number of tickets the customer raised before (0-15). | 3 | 0.00 | at creation | feature (must count only earlier tickets) |
| 17 | `customer_segment` | categorical (4) | Individual, Small Business, Corporate, Enterprise. | Enterprise | 0.00 | at creation | feature |
| 18 | `priority` | ordinal (4) | Low < Medium < High < Urgent. | Low | 0.00 | after triage | TARGET |
| 19 | `issue_complexity_score` | integer 1-10 | Complexity rating of the issue. | 1 | 0.00 | unclear - likely after triage | exclude until provenance is confirmed |
| 20 | `assigned_team` | categorical (5) | Department handling the ticket: Tier 1 Support, Tier 2 Support, Engineering, Billing, Security. | Engineering | 0.00 | after triage | TARGET (department) |
| 21 | `assigned_to` | categorical (44) | Agent code, team prefix plus name and initial (e.g. T1-Ana R.). | ENG-Ade A. | 0.00 | after triage | leakage - exclude |
| 22 | `status` | categorical (7) | Current state: New, Open, Pending, On-Hold, Resolved, Closed, Cancelled. | Closed | 0.00 | after creation, changes over time | leakage - used only to filter rows |
| 23 | `escalated` | Yes/No | Whether the ticket was escalated. | No | 10.18 | during handling | leakage - exclude |
| 24 | `escalation_reason` | categorical (3) | Why it was escalated; set only when escalated = Yes. | Requires specialist / policy decision | 72.61 | during handling | leakage - exclude |
| 25 | `reopen_count` | integer 0-8 | How many times the ticket was reopened. | 0 | 0.00 | after resolution | leakage - exclude |
| 26 | `first_response_time_hours` | float | Hours until the first agent response. | 0.09 | 0.00 | during handling | leakage - exclude |
| 27 | `resolution_time_hours` | float | Hours to resolve. Contains negative and extreme values (see audit). | 0.31 | 10.18 | after resolution | TARGET (resolution time) |
| 28 | `paused_hours` | float | Hours the SLA clock was paused (waiting on customer). | 0.0 | 0.00 | during handling | leakage - exclude |
| 29 | `resolution_wallclock_hours` | float | Calendar hours from creation to final resolution. | 0.3 | 10.18 | after resolution | leakage - alternative target only |
| 30 | `first_resolved_at` | datetime | First time the ticket was marked resolved. | 2024-09-03 16:16:00 | 10.18 | after resolution | leakage - exclude |
| 31 | `resolved_at` | datetime | Final resolution time (later than first_resolved_at if reopened). | 2024-09-03 16:16:00 | 10.18 | after resolution | leakage - exclude |
| 32 | `closed_at` | datetime | When the ticket was closed or cancelled. | 2024-09-03 17:28:00 | 6.85 | after resolution | leakage - exclude |
| 33 | `resolved_by` | categorical (44) | Agent who resolved the ticket. | ENG-Ade A. | 10.18 | after resolution | leakage - exclude |
| 34 | `resolution_notes` | categorical text (10) | Agent closing note: 9 fixed resolution templates plus 1 cancellation note. | "Provided the relevant setting/steps; customer confirmed it worked." | 6.43 | after resolution | TARGET (suggested response) |
| 35 | `sla_target_hours` | integer | SLA target: 4 (Urgent), 24 (High), 72 (Medium), 120 (Low). | 120 | 0.00 | after triage | leakage - fixed function of priority |
| 36 | `sla_breached` | Yes/No | Whether the SLA target was missed. | No | 0.00 | after resolution | leakage - derived from resolution time |
| 37 | `sla_breach_margin` | float | sla_target_hours minus resolution_time_hours (negative = breached). | 119.69 | 10.18 | after resolution | leakage - derived from resolution time |
| 38 | `customer_satisfaction_score` | float 1-5 | Customer rating after closure. | 4.0 | 10.26 | after closure | leakage - exclude |

## 2. Targets at a glance

| Task | Target column | Type | Classes / unit |
|---|---|---|---|
| Category | `category` | multi-class | 11 classes, near-balanced (8.2% to 9.7%) |
| Priority | `priority` | ordinal multi-class | Low 28.0%, Medium 33.4%, High 26.4%, Urgent 12.1% |
| Department | `assigned_team` | multi-class | Tier 1 36.3%, Engineering 25.2%, Billing 15.8%, Tier 2 15.0%, Security 7.7% |
| Resolution time | `resolution_time_hours` | regression | hours; only Closed/Resolved tickets with 0 to 720 h |
| Similar tickets | `issue_type_id` (relevance label) | retrieval | 100 issue types |
| Suggested response | `resolution_notes` | template selection / generation | 9 resolution templates + 1 cancellation note |

## 3. Derived fields (created by the project code)

| Field | Created in | Definition |
|---|---|---|
| `customer_key` | `src/load_to_sqlite.py` | Salted SHA-256 hash (16 hex characters) of the normalised e-mail. Replaces name and e-mail everywhere downstream. |
| `customer_age_band` | `src/load_to_sqlite.py` | Age bands 18-24, 25-34, 35-44, 45-54, 55-64, 65+. |
| `declared_language` | `src/load_to_sqlite.py` | The raw `language` column under a clearer name. |
| `core_issue` | `src/text_utils.py` | `issue_description` lower-cased, with the greeting, opener, product mention and closer removed. Used for near-duplicate checks and grouped splits. |
| `detected_language` | `notebooks/01_text_eda.ipynb` | Language guessed from the text with a stop-word vote. |
| `n_chars`, `n_words` | `notebooks/01_text_eda.ipynb` | Ticket length in characters and words. |

## 4. SQLite tables (data/interim/tickets.db)

| Table | Key | Content |
|---|---|---|
| `tickets` | `ticket_id` | Fact table. All raw columns except `customer_name`, `customer_email`, `customer_age`, `customer_gender` and `sla_target_hours`; adds `customer_key` and `customer_age_band`. |
| `dim_category` | `category_id` | 11 categories |
| `dim_issue_type` | `issue_type_id` | 100 issue types and their category |
| `dim_team` | `team_id` | 5 departments |
| `dim_priority` | `priority_id` | 4 priorities with rank and SLA target hours |
| `dim_product`, `dim_channel`, `dim_region` | `*_id` | lookups |
| `dim_agent` | `agent_code` | 44 agent codes and their team |
