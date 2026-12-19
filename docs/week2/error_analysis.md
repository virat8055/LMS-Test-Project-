# Error Analysis Note - Week 2

**Project 1:** AI Powered IT Support Ticket Classification and Resolution System | **Author:** Virat Singh Chauhan | **Date:** 19-12-2026

This note covers which classes the Week 2 baselines confuse, and why. It is based on the test set (2024 H2, wording not seen in training) and the 55 reworded stress tickets. Tables and examples come from `notebooks/03_baseline_classifiers.ipynb`. The model is Logistic Regression unless stated.

## 1. Category: no errors on test, many on new wording

**What happens.** On the test set, all 11 categories score 1.000. On 55 tickets that describe known issues in different words, accuracy is 0.35-0.36.

| Category (5 reworded tickets each) | Correct | Category | Correct |
|---|---|---|---|
| Performance | 4 | Security | 2 |
| Refunds | 4 | Billing | 1 |
| Account Management | 3 | Data Sync | 1 |
| Bugs & Errors | 3 | Integrations & API | 0 |
| Authentication & Access | 2 | Onboarding & How-To | 0 |
| | | Subscription | 0 |

**Why.**

1. **The model learned 100 sentences, not a vocabulary.** After cleaning, the training data holds one sentence per issue type, so the model only knows those words. For example, "my card was hit two times for this month" shares no key word with "i was charged twice for the same billing period", so the model guesses (it predicted Subscription).
2. **Words that point to the wrong category.** Everyday words become strong signals when they appear in only one template:
   - "login" and "password" pull Security tickets into Authentication & Access ("someone else seems to be using my login").
   - "update" pulls a Data Sync ticket into Performance ("all the times are off ... after the update came through").
   - "money" and "payment" pull a Billing ticket into Refunds.
3. **Close categories.** Some pairs are near each other in meaning:
   - Billing, Refunds and Subscription (all about money and plans)
   - Security and Authentication & Access (account takeover vs. login problems)
   - Bugs & Errors and Data Sync ("edits are lost after refresh")

   With more varied training text these would still be the hardest pairs.

**What to do.** Week 3 should test methods that understand meaning beyond exact words, such as pretrained sentence embeddings, and report the stress-set score next to the test score. Writing more reworded tickets, or collecting real ones, would also make the stress set more reliable than 55 examples.

## 2. Priority: ambiguous tickets and label noise

**What happens.** The best macro-F1 is 0.414. Unweighted models never predict Urgent. Balanced weights predict Urgent but never High.

**Why: the same text carries every priority.**

| Measure (over the 100 cleaned texts, training data) | Value |
|---|---|
| Share of the most common priority within a text | mean 0.48 (range 0.40-0.56) |
| Texts whose most common priority is below 50% | 66 of 100 |
| Share of Urgent within a text | 2.9% to 25.8% (median 9.9%) |
| Texts where Urgent is the most common priority | 0 |

The highest Urgent shares are about 25-26%:

- "api responses are much slower than usual"
- "i am unable to access my account after entering correct credentials"
- "some of my records appear corrupted after a sync"
- "my subscription was cancelled without my request"
- "a calculated field is showing the wrong result"

The lowest, about 3%, include "how do i create custom fields?" and "i want to downgrade my plan". So the text does carry some signal: problems are more urgent than how-to questions. But no ticket text is mostly Urgent. Even the most urgent-looking text is High or Urgent only about 71% of the time.

**Which classes are confused.**

- 80% of the unweighted model's errors are off by one level. The main mix-ups are Low with Medium and High with Urgent. Most Urgent tickets are predicted as High (62%).
- With balanced weights, the confusion moves rather than disappears. 52% of High tickets become Urgent, and High is never predicted, because the texts most likely to be Urgent are the same texts whose most common label is High.

**Other signals checked.**

- Creation-time metadata (plan, segment, channel, product, region, tenure, previous tickets, hour, weekday) changes macro-F1 by less than 0.002.
- `issue_complexity_score` is linked to priority only through the issue type.
- None of the available fields explains the remaining variation.

**Conclusion.** Priority here behaves like label noise around a per-issue-type tendency, so text models cannot get past about 0.49 accuracy. The useful outputs are:

- a probability of Urgent, with a threshold set by the support team's tolerance for false alarms (section 5 of the metrics report)
- a question for the mentor: is priority assigned by a rule we can see (customer contract, impact, number of users affected), or set by hand?

## 3. Department: overlapping departments and a new team

**What happens.**

- Billing, Engineering and Security have recall 1.00.
- Tier 1 Support has recall 0.84 and Tier 2 Support only 0.23.
- Engineering precision is only 0.64.

**Why 1: the departments overlap.** The same issue goes to a specialist or to a generalist team. Share of each category's test tickets handled by each team:

| Category | Specialist team | Tier 1 | Tier 2 |
|---|---|---|---|
| Bugs & Errors | Engineering 62.7% | 7.4% | 29.9% |
| Data Sync | Engineering 64.3% | 9.2% | 26.4% |
| Integrations & API | Engineering 71.2% | 7.7% | 21.1% |
| Performance | Engineering 59.2% | 9.1% | 31.7% |
| Billing | Billing 90.6% | - | 9.4% |
| Refunds | Billing 86.3% | - | 13.7% |
| Security | Security 87.0% | - | 13.0% |
| Account Management | - | 78.6% | 21.4% |
| Authentication & Access | - | 72.7% | 27.3% |
| Onboarding & How-To | - | 93.2% | 6.8% |
| Subscription | - | 78.4% | 21.6% |

A text model can only pick the most likely team for each issue. Everything routed to the second team counts as an error.

**Which classes are confused.**

- **True Tier 2 tickets:**
  - 48% predicted Engineering
  - 12% predicted Tier 1
  - 11% predicted Billing
  - 6% predicted Security
  - 23% correct
- **Engineering predictions:** 27% are actually Tier 2 tickets and 8% Tier 1, which is why Engineering precision is 0.64.
- **Tier 1 tickets:** 9% are predicted Engineering and 7% Tier 2.

**Why 2: Tier 2 Support did not exist before 2023.**

- It handled 0% of tickets in 2022 and a steady 20% from 2023 Q1.
- Training data that includes 2022 has only 11.4% Tier 2, against 20.2% in test.
- An unweighted model trained on 2022-2023 never predicts Tier 2 (macro-F1 0.701). Trained on 2023 only, the same model reaches 0.771.
- Even so, Tier 2 is never the majority team for any text (its highest share within a text is 44.7%). Tier 2 recall therefore stays around 0.2 to 0.23 whatever the training data.

**Why 3: no other field explains Tier 1 vs Tier 2.** The Tier 2 share is the same, 11.4-11.5% of training tickets, for every customer segment and every channel. Plan, product and region do not move department macro-F1 either.

**Misroutes.** The Week 1 audit found 4,184 tickets sent to a specialist outside its domain. None fall in the test set, so they do not affect these scores. They remain label noise in the training data.

**What to do.**

- Train department models on 2023+ data, or use balanced weights.
- Report top-2 accuracy, since a specialist plus Tier 2 suggestion covers most tickets.
- Ask the mentor how tickets are split between Tier 1, Tier 2 and Engineering. If the rule depends on something not in the data (agent workload, escalation after a first attempt), the department target should probably be "specialist vs generalist" rather than five teams.

## 4. Summary

| Target | Main confusion | Main cause | Type |
|---|---|---|---|
| Category | None on test; many on reworded text (Billing / Refunds / Subscription, Security / Authentication) | Model memorised 100 template sentences | Data limitation (templated text) |
| Priority | Low with Medium, High with Urgent | Same text carries all four priorities | Ambiguous tickets / label noise |
| Department | Tier 2 vs Engineering and Tier 1 | Same issue handled by several teams, and Tier 2 is new since 2023 | Overlapping departments + drift |
