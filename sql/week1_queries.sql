-- =====================================================================
-- Week 1 SQL analysis - IT support tickets
-- Engine : SQLite 3.25+ (window functions). Database built by
--          python -m src.load_to_sqlite  ->  data/interim/tickets.db
-- Run all: python -m src.run_sql   (each result is saved to reports/sql_outputs/)
--
-- Schema (star):
--   tickets (fact, 1 row per ticket)
--   dim_category, dim_issue_type, dim_team (= department), dim_priority,
--   dim_product, dim_channel, dim_region, dim_agent
--
-- Each query starts with a line "-- name: <id>" so the runner can split them.
-- "Valid resolution time" everywhere means: status Closed or Resolved,
-- resolution_time_hours between 0 and 720 (30 days), resolved_at not earlier
-- than created_at. Negative values, impossible timestamps and
-- extreme outliers are data errors (see the data quality report).
-- =====================================================================


-- name: q01_volume_by_category
-- Ticket volume and share by category (join + aggregate + window total).
SELECT c.category_name,
       COUNT(*)                                             AS tickets,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)   AS pct_of_all,
       RANK() OVER (ORDER BY COUNT(*) DESC)                 AS volume_rank
FROM tickets t
JOIN dim_category c ON c.category_id = t.category_id
GROUP BY c.category_name
ORDER BY tickets DESC;


-- name: q02_volume_by_department
-- Ticket volume by department (assigned team) with share and cumulative share.
SELECT tm.team_name                                          AS department,
       COUNT(*)                                              AS tickets,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)    AS pct_of_all,
       ROUND(100.0 * SUM(COUNT(*)) OVER (ORDER BY COUNT(*) DESC
                                         ROWS UNBOUNDED PRECEDING)
                   / SUM(COUNT(*)) OVER (), 2)               AS cumulative_pct
FROM tickets t
JOIN dim_team tm ON tm.team_id = t.team_id
GROUP BY tm.team_name
ORDER BY tickets DESC;


-- name: q03_volume_by_priority
-- Ticket volume by priority, ordered by severity, with the SLA target from the lookup.
SELECT p.priority_name,
       p.sla_target_hours,
       COUNT(*)                                             AS tickets,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)   AS pct_of_all
FROM tickets t
JOIN dim_priority p ON p.priority_id = t.priority_id
GROUP BY p.priority_name, p.sla_target_hours, p.priority_rank
ORDER BY p.priority_rank;


-- name: q04_category_by_priority
-- Priority mix inside each category (share within the category partition).
SELECT c.category_name,
       p.priority_name,
       COUNT(*) AS tickets,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY c.category_name), 2)
                AS pct_within_category
FROM tickets t
JOIN dim_category c ON c.category_id = t.category_id
JOIN dim_priority p ON p.priority_id = t.priority_id
GROUP BY c.category_name, p.priority_name, p.priority_rank
ORDER BY c.category_name, p.priority_rank;


-- name: q05_department_by_category
-- Which categories each department receives; ROW_NUMBER picks the top 3 per department.
WITH dc AS (
    SELECT tm.team_name AS department, c.category_name, COUNT(*) AS tickets
    FROM tickets t
    JOIN dim_team tm     ON tm.team_id = t.team_id
    JOIN dim_category c  ON c.category_id = t.category_id
    GROUP BY tm.team_name, c.category_name
), ranked AS (
    SELECT dc.*,
           ROUND(100.0 * tickets / SUM(tickets) OVER (PARTITION BY department), 2) AS pct_of_department,
           ROW_NUMBER() OVER (PARTITION BY department ORDER BY tickets DESC)       AS rn
    FROM dc
)
SELECT department, rn AS rank_in_department, category_name, tickets, pct_of_department
FROM ranked
WHERE rn <= 3
ORDER BY department, rn;


-- name: q06_monthly_volume_trend
-- Volume over time: monthly count, month-on-month change (LAG),
-- 3-month moving average and running total.
WITH m AS (
    SELECT strftime('%Y-%m', created_at) AS month, COUNT(*) AS tickets
    FROM tickets
    GROUP BY month
)
SELECT month,
       tickets,
       LAG(tickets) OVER (ORDER BY month)                                   AS prev_month,
       ROUND(100.0 * (tickets - LAG(tickets) OVER (ORDER BY month))
             / LAG(tickets) OVER (ORDER BY month), 2)                       AS mom_change_pct,
       ROUND(AVG(tickets) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 0)
                                                                            AS moving_avg_3m,
       SUM(tickets) OVER (ORDER BY month ROWS UNBOUNDED PRECEDING)          AS running_total
FROM m
ORDER BY month;


-- name: q07_monthly_volume_by_category
-- Monthly volume per category with the category's rank in that month.
WITH mc AS (
    SELECT strftime('%Y-%m', t.created_at) AS month, c.category_name, COUNT(*) AS tickets
    FROM tickets t
    JOIN dim_category c ON c.category_id = t.category_id
    GROUP BY month, c.category_name
)
SELECT month, category_name, tickets,
       RANK() OVER (PARTITION BY month ORDER BY tickets DESC) AS rank_in_month,
       ROUND(100.0 * tickets / SUM(tickets) OVER (PARTITION BY month), 2) AS pct_of_month
FROM mc
ORDER BY month, rank_in_month;


-- name: q08_volume_by_weekday_hour
-- When tickets arrive: weekday x hour-of-day counts (0 = Sunday).
SELECT CAST(strftime('%w', created_at) AS INTEGER) AS weekday,
       CAST(strftime('%H', created_at) AS INTEGER) AS hour,
       COUNT(*) AS tickets
FROM tickets
GROUP BY weekday, hour
ORDER BY weekday, hour;


-- name: q09_resolution_time_by_priority
-- Resolution time by priority: mean, median, p90 (nearest-rank via ROW_NUMBER),
-- SLA target and breach rate. Valid resolved tickets only.
WITH v AS (
    SELECT p.priority_name, p.priority_rank, p.sla_target_hours,
           t.resolution_time_hours AS h,
           t.sla_breached,
           ROW_NUMBER() OVER (PARTITION BY p.priority_name ORDER BY t.resolution_time_hours) AS rn,
           COUNT(*)     OVER (PARTITION BY p.priority_name)                                  AS n
    FROM tickets t
    JOIN dim_priority p ON p.priority_id = t.priority_id
    WHERE t.status IN ('Closed', 'Resolved')
      AND t.resolution_time_hours BETWEEN 0 AND 720
      AND t.resolved_at >= t.created_at
)
SELECT priority_name,
       sla_target_hours,
       COUNT(*)                                         AS resolved_tickets,
       ROUND(AVG(h), 2)                                 AS mean_hours,
       MIN(CASE WHEN rn >= 0.50 * n THEN h END)         AS median_hours,
       MIN(CASE WHEN rn >= 0.90 * n THEN h END)         AS p90_hours,
       ROUND(100.0 * AVG(h > sla_target_hours), 2)      AS pct_over_sla_target,
       ROUND(100.0 * AVG(sla_breached = 'Yes'), 2)      AS pct_flagged_breached
FROM v
GROUP BY priority_name, priority_rank, sla_target_hours
ORDER BY priority_rank;


-- name: q10_resolution_time_by_priority_department
-- Median resolution time for every priority x department pair, and how each
-- department ranks within the priority (1 = fastest).
WITH v AS (
    SELECT p.priority_name, p.priority_rank, tm.team_name AS department,
           t.resolution_time_hours AS h,
           ROW_NUMBER() OVER (PARTITION BY p.priority_name, tm.team_name
                              ORDER BY t.resolution_time_hours) AS rn,
           COUNT(*)     OVER (PARTITION BY p.priority_name, tm.team_name) AS n
    FROM tickets t
    JOIN dim_priority p ON p.priority_id = t.priority_id
    JOIN dim_team tm    ON tm.team_id = t.team_id
    WHERE t.status IN ('Closed', 'Resolved')
      AND t.resolution_time_hours BETWEEN 0 AND 720
      AND t.resolved_at >= t.created_at
), agg AS (
    SELECT priority_name, priority_rank, department, COUNT(*) AS resolved_tickets,
           ROUND(AVG(h), 2) AS mean_hours,
           MIN(CASE WHEN rn >= 0.5 * n THEN h END) AS median_hours
    FROM v
    GROUP BY priority_name, priority_rank, department
)
SELECT priority_name, department, resolved_tickets, mean_hours, median_hours,
       RANK() OVER (PARTITION BY priority_name ORDER BY median_hours) AS speed_rank
FROM agg
ORDER BY priority_rank, speed_rank;


-- name: q11_quarterly_sla_breach_by_priority
-- SLA breach rate per quarter and priority, with change versus the previous quarter.
WITH q AS (
    SELECT strftime('%Y', t.created_at) || '-Q' ||
           ((CAST(strftime('%m', t.created_at) AS INTEGER) + 2) / 3) AS quarter,
           p.priority_name, p.priority_rank,
           COUNT(*) AS resolved_tickets,
           ROUND(100.0 * AVG(t.sla_breached = 'Yes'), 2) AS breach_pct
    FROM tickets t
    JOIN dim_priority p ON p.priority_id = t.priority_id
    WHERE t.status IN ('Closed', 'Resolved')
    GROUP BY quarter, p.priority_name, p.priority_rank
)
SELECT quarter, priority_name, resolved_tickets, breach_pct,
       ROUND(breach_pct - LAG(breach_pct) OVER (PARTITION BY priority_name ORDER BY quarter), 2)
           AS change_vs_prev_quarter
FROM q
ORDER BY quarter, priority_rank;


-- name: q12_status_mix
-- Ticket status distribution (open work vs finished work).
SELECT status,
       COUNT(*) AS tickets,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_all
FROM tickets
GROUP BY status
ORDER BY tickets DESC;


-- name: q13_data_quality_checks
-- Rule-based data quality counts used in the data quality report.
SELECT 'negative resolution_time_hours'           AS check_name,
       SUM(resolution_time_hours < 0)             AS rows_failing FROM tickets
UNION ALL
SELECT 'resolution_time_hours > 720 (30 days)',   SUM(resolution_time_hours > 720) FROM tickets
UNION ALL
SELECT 'resolved_at earlier than created_at',     SUM(resolved_at < created_at) FROM tickets
UNION ALL
SELECT 'closed_at earlier than resolved_at',      SUM(closed_at < resolved_at) FROM tickets
UNION ALL
SELECT 'first_resolved_at later than resolved_at', SUM(first_resolved_at > resolved_at) FROM tickets
UNION ALL
SELECT 'satisfaction score on an unresolved ticket',
       SUM(customer_satisfaction_score IS NOT NULL
           AND status NOT IN ('Closed', 'Resolved')) FROM tickets
UNION ALL
SELECT 'sla_breached flag disagrees with resolution time vs target',
       SUM(t.resolution_time_hours IS NOT NULL
           AND ((t.resolution_time_hours > p.sla_target_hours) <> (t.sla_breached = 'Yes')))
FROM tickets t JOIN dim_priority p ON p.priority_id = t.priority_id
UNION ALL
SELECT 'sla_breached = Yes on a ticket with no resolution',
       SUM(resolution_time_hours IS NULL AND sla_breached = 'Yes') FROM tickets;


-- name: q14_department_routing_outside_domain
-- Tickets sent to a specialist team outside its domain (for example a Billing
-- ticket handled by Security). Tier 1 and Tier 2 are generalist teams and are
-- accepted for every category. The expected specialist per category is a small
-- mapping table joined to the fact table.
WITH expected(category_name, specialist_team) AS (
    VALUES ('Billing', 'Billing'), ('Refunds', 'Billing'),
           ('Security', 'Security'),
           ('Bugs & Errors', 'Engineering'), ('Data Sync', 'Engineering'),
           ('Integrations & API', 'Engineering'), ('Performance', 'Engineering'),
           ('Account Management', NULL), ('Authentication & Access', NULL),
           ('Onboarding & How-To', NULL), ('Subscription', NULL)
)
SELECT c.category_name,
       COALESCE(e.specialist_team, '(generalist only)')            AS expected_specialist,
       COUNT(*)                                                    AS tickets,
       SUM(tm.team_name NOT IN ('Tier 1 Support', 'Tier 2 Support')
           AND tm.team_name IS NOT COALESCE(e.specialist_team, '')) AS routed_outside_domain,
       ROUND(100.0 * SUM(tm.team_name NOT IN ('Tier 1 Support', 'Tier 2 Support')
           AND tm.team_name IS NOT COALESCE(e.specialist_team, '')) / COUNT(*), 3) AS pct
FROM tickets t
JOIN dim_category c ON c.category_id = t.category_id
JOIN dim_team tm    ON tm.team_id = t.team_id
JOIN expected e     ON e.category_name = c.category_name
GROUP BY c.category_name, e.specialist_team
ORDER BY pct DESC;
