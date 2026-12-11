# Problem Statement and Metric Plan

**Project 1:** AI Powered IT Support Ticket Classification and Resolution System | **Author:** Virat Singh Chauhan | **Mentor:** Tanmay Bhatia | **Date:** 11-12-2026

**Business problem.** The help desk received 1.5 million tickets between 2022 and 2024, and monthly volume nearly doubled over that time (28k to 55k). Each ticket is read and routed by hand before work starts. 12% of tickets are Urgent with a 4-hour SLA, and 37% of those already miss it, so slow or wrong triage costs time where it matters most. This project builds a system that, the moment a ticket is created, predicts its category, priority and department, estimates its resolution time, retrieves similar past tickets and drafts a reply for the agent. Inputs are limited to what is known at creation: the ticket text, product, channel, region, plan, segment, tenure and previous tickets.

| Task | Target (definition) | Metric | What "good" means for the business | Initial bar |
|---|---|---|---|---|
| Category | `category`, 11 near-balanced classes | Macro-F1; accuracy on a reworded stress set | Ticket lands in the right queue first time, with no manual re-tagging | Macro-F1 >= 0.95 on the test split and >= 0.85 on the stress set |
| Priority | `priority` (Low < Medium < High < Urgent) | Macro-F1, quadratic weighted kappa, Urgent recall | Urgent work is not left waiting; marking a Low ticket as High costs less than the reverse | Beat the issue-type lookup (48.4% accuracy); report Urgent recall and the under-prioritisation rate |
| Department | `assigned_team`, 5 teams | Macro-F1, accuracy, Security recall | Fewer hand-offs between teams; security issues always reach Security | Accuracy >= 0.78 (ceiling 0.81); Security recall >= 0.95 |
| Resolution time | `resolution_time_hours`; Closed/Resolved tickets, 0-720 h | MAE in hours; MAE on log scale; SLA-breach AUC-PR | Reliable time promise to the customer; early flag for tickets likely to breach SLA | MAE at least 10% below the median-by-priority baseline |
| Similar tickets | Past tickets with the same `issue_type_id`, created earlier | Precision@5, MRR, latency | Agent finds a solved case in seconds instead of searching | Precision@5 >= 0.90; under 200 ms per query |
| Suggested response | `resolution_notes` (9 templates + cancel) and a drafted reply | Top-1/top-3 template accuracy; mentor rating 1-5 on 50 drafts | Agent sends the draft with small edits; handling time goes down | Beat the issue-type lookup (32.2%); mean rating >= 4 |

**Evaluation protocol.**

- Time-based split: train up to Dec 2023, validation Jan-Jun 2024, test Jul-Dec 2024.
- Training texts are deduplicated, with their counts kept as weights.
- A reworded stress set measures how the models handle new wording.
- All randomness uses seed 42.
- Every result is compared with simple baselines: the most frequent class, an issue-type lookup and the median per priority.

**Known constraints from Week 1.**

- The text comes from templates (100 core issues), so category scores on the normal test split will be very high.
- Priority depends only partly on the text (46.5% of identical texts carry different priorities).
- Fields set after triage (SLA target, escalation, timestamps, CSAT, agent) are excluded as leakage.
- Customer names and e-mails are removed or hashed before any modelling.
