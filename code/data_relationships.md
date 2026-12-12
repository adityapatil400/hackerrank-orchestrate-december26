# Data Relationships & Verified SQL JOINs — HackerRank Orchestrate December 2026

## 1. Entity-Relationship Overview

```text
campaign_briefs/*.md ◄──(campaign_id)── marketing_requests.csv / sample_marketing_requests.csv
                                                │ (case_id)
                                                ▼
ads.sqlite (ads) ◄──(ad_id)── ad_limits.sqlite (ad_limits) ──(scope_id)──► case_scopes.sqlite (case_scopes)
       ▲                                                                        ▲
       │ (ad_id)                                                     (scope_id) │
       └──────────────────────── delivery_report.sqlite (delivery_report) ──────┘
                                                │ (delivery_id)
               ┌────────────────┬───────────────┼────────────────┬────────────────┐
               ▼                ▼               ▼                ▼                │
     outcome_reports    secondary_reports    ab_tests    video_segment_metrics    │
```

### Referential Integrity Verification (0 Orphan Rows Across Entire Dataset)
Every foreign-key-like link was verified via `LEFT JOIN ... WHERE parent.pk IS NULL`:
- `case_scopes.case_id` (`NOT NULL`): matches all `500` scored + `37` sample `case_id`s with `0` missing and `0` extras (`45` rows have `case_id IS NULL`, representing peer scopes).
- `delivery_report.scope_id → case_scopes.scope_id`: `0` unmatched rows.
- `delivery_report.ad_id → ads.ad_id`: `0` unmatched rows (`2,110` `campaign` deliveries + `45` `peer` deliveries).
- `outcome_reports.delivery_id → delivery_report.delivery_id`: `0` unmatched rows.
- `secondary_reports.delivery_id → delivery_report.delivery_id`: `0` unmatched rows.
- `ab_tests.delivery_id → delivery_report.delivery_id`: `0` unmatched rows (`210` rows, all linked to non-null `case_id` client scopes).
- `video_segment_metrics.delivery_id → delivery_report.delivery_id`: `0` unmatched rows (`594` rows across `270` deliveries, `100%` linked to `.mp4` ads).
- `ad_limits.scope_id → case_scopes.scope_id`: `0` unmatched rows.
- `ad_limits.ad_id → ads.ad_id`: `0` unmatched rows.

---

## 2. Cardinality & Join Pitfalls

1. **Multi-snapshot tables (`outcome_reports`, `secondary_reports`):**
   - `outcome_reports` has `167` `(delivery_id, event)` pairs with multiple rows across different `reported_on` dates (either a pending snapshot followed by a settled snapshot, or a cumulative snapshot replaced by a `"Signed review replacing the cumulative snapshot..."`).
   - `secondary_reports` has `76` `(delivery_id, metric)` pairs with multiple rows across different `reported_on` dates (pending → settled, or updated settled denominators/numerators).
   - **Pitfall:** Joining directly to `outcome_reports` or `secondary_reports` without deduplicating by latest `reported_on <= as_of` creates Cartesian row multiplication and leaks post-cutoff or superseded counts!
2. **Multi-snapshot `ad_limits`:**
   - `194` `(scope_id, ad_id)` pairs have multiple rows in `ad_limits` (provisional → updated local approval → next-cycle release).
   - **Pitfall:** Must filter `reported_on <= as_of AND effective_on <= as_of`, then take the latest `(effective_on DESC, reported_on DESC, limit_id DESC)` row.
3. **Peer scopes (`case_scopes.case_id IS NULL`):**
   - Peer deliveries (`45` rows) attach to `case_scopes` with `case_id IS NULL`, `eligible IS NULL`, `max_spend_usd IS NULL`, and link via `ads.campaign_id` to the client campaign they benchmark (`ads.ad_source = 'peer'`).
4. **Multi-delivery A/B arms (`ab_tests`):**
   - `14` of `98` comparisons span `3` deliveries (`1` control delivery in `arm_01`, `2` treatment deliveries in `arm_02`). Pooling an arm requires summing `spend_usd`, `qualifying_outcomes`, and `(numerator, denominator)` across the arm's deliveries rather than averaging rates.

---

## 3. Verified SQL JOIN Examples

### 3.1 Retrieve Cutoff-Safe Case Performance (Latest Snapshot per Delivery)
Verified on `case_01` (`as_of = '2026-06-05'`, `success_event = 'first_fulfilled_attributed_app_order'`, `secondary_metric = 'seven_day_uninstall_rate'`):

```sql
WITH latest_outcome AS (
    SELECT o.*,
           ROW_NUMBER() OVER (
               PARTITION BY o.delivery_id, o.event
               ORDER BY o.reported_on DESC, o.report_id DESC
           ) AS rn
    FROM or_.outcome_reports o
    WHERE o.reported_on <= :as_of
),
latest_secondary AS (
    SELECT sr.*,
           ROW_NUMBER() OVER (
               PARTITION BY sr.delivery_id, sr.metric
               ORDER BY sr.reported_on DESC, sr.report_id DESC
           ) AS rn
    FROM sr.secondary_reports sr
    WHERE sr.reported_on <= :as_of
)
SELECT s.scope_id, s.region, s.eligible, s.max_spend_usd AS scope_cap_usd,
       d.delivery_id, d.ad_id, d.delivery_date, d.spend_usd,
       a.ad_source, a.brand, a.media_path,
       lo.report_id AS outcome_report_id, lo.count AS qualifying_outcomes, lo.settles_on AS outcome_settles_on,
       ls.report_id AS secondary_report_id, ls.numerator, ls.denominator, ls.settles_on AS secondary_settles_on
FROM cs.case_scopes s
JOIN dr.delivery_report d ON s.scope_id = d.scope_id
JOIN ads.ads a ON d.ad_id = a.ad_id
LEFT JOIN latest_outcome lo
       ON d.delivery_id = lo.delivery_id AND lo.event = :success_event AND lo.rn = 1
LEFT JOIN latest_secondary ls
       ON d.delivery_id = ls.delivery_id AND ls.metric = :secondary_metric AND ls.rn = 1
WHERE s.case_id = :case_id
ORDER BY d.delivery_id;
```

*Verified result for `case_01`:*
- `delivery_01` (`scope_110` Boston, `ad_13`, `$72`): `qualifying_outcomes=12`, `secondary=3/25` (`12.0%`, `settles_on=NULL`).
- `delivery_02` (`scope_110` Boston, `ad_12`, `$72`): `qualifying_outcomes=8`, `secondary=1/25` (`4.0%`, `settles_on=NULL`).
- `delivery_03` (`scope_29` Seattle, `ad_13`, `$90`): `qualifying_outcomes=15`, `secondary=1/30` (`3.33%`, `settles_on=NULL`).
- `delivery_04` (`scope_29` Seattle, `ad_12`, `$90`): `qualifying_outcomes=9`, `secondary=NULL/28` (`pending`, `settles_on='2026-06-08'`; the `2026-06-08` settled row is cleanly excluded by `reported_on <= '2026-06-05'`).

### 3.2 Retrieve Active Ad Limits Effective & Reported by `as_of`
```sql
WITH latest_limit AS (
    SELECT l.*,
           ROW_NUMBER() OVER (
               PARTITION BY l.scope_id, l.ad_id
               ORDER BY l.effective_on DESC, l.reported_on DESC, l.limit_id DESC
           ) AS rn
    FROM al.ad_limits l
    WHERE l.reported_on <= :as_of
      AND l.effective_on <= :as_of
)
SELECT s.scope_id, ll.limit_id, ll.ad_id, ll.max_spend_usd,
       ll.remaining_capacity, ll.effective_on, ll.reported_on, ll.reason
FROM cs.case_scopes s
JOIN latest_limit ll ON s.scope_id = ll.scope_id
WHERE s.case_id = :case_id AND ll.rn = 1;
```

### 3.3 Retrieve A/B Test Arms & Linked Deliveries for a Case
```sql
SELECT t.comparison_id, t.arm_id, t.delivery_id, d.ad_id, d.scope_id,
       d.spend_usd, t.assignment_method, t.changed_element, t.held_fixed, t.reported_on
FROM cs.case_scopes s
JOIN dr.delivery_report d ON s.scope_id = d.scope_id
JOIN ab.ab_tests t ON d.delivery_id = t.delivery_id
WHERE s.case_id = :case_id
  AND t.reported_on <= :as_of
ORDER BY t.comparison_id, t.arm_id, t.delivery_id;
```

### 3.4 Retrieve Peer Benchmark Ads for a Campaign
```sql
SELECT a.ad_id, a.brand, a.ad_copy, a.cta, a.media_path,
       s.scope_id, s.country, s.region, s.audience, s.platform, s.channel,
       d.delivery_id, d.delivery_date, d.spend_usd,
       o.event, o.count, o.reported_on, o.settles_on
FROM ads.ads a
JOIN dr.delivery_report d ON a.ad_id = d.ad_id
JOIN cs.case_scopes s ON d.scope_id = s.scope_id
LEFT JOIN or_.outcome_reports o ON d.delivery_id = o.delivery_id AND o.stage = 'outcome'
WHERE a.campaign_id = :campaign_id
  AND a.ad_source = 'peer'
  AND d.delivery_date <= :as_of
  AND (o.reported_on IS NULL OR o.reported_on <= :as_of);
```

### 3.5 Retrieve Video Segment Engagement for a Delivery
Verified on `case_34` (`delivery_520`, `ad_13`):
```sql
SELECT v.segment_report_id, v.delivery_id, v.segment_start_ms, v.segment_end_ms,
       v.playbacks_at_start, v.playbacks_at_end, v.cta_clicks,
       ROUND(100.0 * v.cta_clicks / v.playbacks_at_start, 2) AS cta_clicks_per_100_starts,
       v.reported_on
FROM vsm.video_segment_metrics v
WHERE v.delivery_id = :delivery_id
  AND v.reported_on <= :as_of
ORDER BY v.segment_start_ms;
```
*Verified result on `delivery_520`:* `0–3000 ms` (`7/980 = 0.71` per 100 starts) vs `4000–7800 ms` (`29/549 = 5.28` per 100 starts), matching `sample_output.csv` `case_34` verbatim.
