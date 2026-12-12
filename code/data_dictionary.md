# Data Dictionary — HackerRank Orchestrate December 2026

All row counts, schemas, constraints, null counts, and cardinality figures below are verified directly against the files under `dataset/`.

---

## 1. CSV Files (`dataset/*.csv`)

### 1.1 `dataset/marketing_requests.csv` (500 rows) & `dataset/sample_marketing_requests.csv` (37 rows)
- **Primary Key:** `case_id` (`500` unique in scored; `37` unique in sample; `0` overlap between scored and sample).
- **Date Range:** Scored `as_of`: `2026-01-13` to `2026-12-20`; `decision_deadline`: `2026-01-17` to `2026-12-23`. Sample `as_of`: `2026-01-17` to `2026-12-17`; `decision_deadline`: `2026-01-20` to `2026-12-19`. All dates are ISO-8601 `YYYY-MM-DD` (length 10).

| Column | Type | Scored Non-Empty / Missing / Unique | Sample Non-Empty / Missing / Unique | Description |
| --- | --- | --- | --- | --- |
| `case_id` | TEXT (PK) | 500 / 0 / 500 | 37 / 0 / 37 | Unique request identifier (`case_01`, `case_36`, ...). |
| `campaign_id` | TEXT (FK → brief/ads) | 500 / 0 / 30 | 37 / 0 / 30 | Campaign ID (`campaign_01`..`campaign_30`). |
| `question` | TEXT | 500 / 0 / 329 | 37 / 0 / 37 | Client prompt, definitions, and any request-specific pricing, deadlines, or signed contribution terms. |
| `as_of` | TEXT (`YYYY-MM-DD`) | 500 / 0 / 133 | 37 / 0 / 36 | Evidence reporting cutoff date. |
| `decision_deadline` | TEXT (`YYYY-MM-DD`) | 500 / 0 / 133 | 37 / 0 / 36 | Deadline by which the agency must finalize the allocation plan. |
| `budget_usd` | REAL | 500 / 0 / 18 | 37 / 0 / 24 | Remaining budget in USD (`120.0`–`215.0` scored; `0.0`–`200.0` sample). |
| `objective` | TEXT (Enum) | 500 / 0 / 3 | 37 / 0 / 3 | `cost_per_outcome` (418 scored / 34 sample), `net_value` (52 / 2), `max_confirmed_outcomes` (30 / 1). |
| `success_event` | TEXT | 500 / 0 / 30 | 37 / 0 / 30 | Target qualifying outcome event matching `outcome_reports.event` where `stage='outcome'`. |
| `outcome_value_usd` | REAL (nullable) | 36 / 464 / 2 | 2 / 35 / 2 | Per-outcome USD value when uniform across ads (`26.0`, `42.0`). Empty when not `net_value` or when per-ad signed terms are in `question`/`ad_limits.reason`. |
| `incentive_cost_usd` | REAL (nullable) | 10 / 490 / 9 | 0 / 37 / 0 | Per-order offer/incentive cost in USD (`0.55`–`3.00`) for reservation `net_value` cases. |
| `secondary_metric` | TEXT | 500 / 0 / 33 | 37 / 0 / 30 | Guardrail metric name matching `secondary_reports.metric`. |
| `secondary_operator` | TEXT (Enum) | 500 / 0 / 2 | 37 / 0 / 2 | `<=` (490 scored / 33 sample) or `>=` (10 / 4). |
| `secondary_limit_pct` | REAL | 500 / 0 / 16 | 37 / 0 / 19 | Secondary metric threshold in percent (`2.0`–`95.0` scored; `4.0`–`94.0` sample). |

### 1.2 `dataset/sample_output.csv` (37 rows) & `dataset/output.csv` (0 data rows, header template)
Exact 8-column contract (`UTF-8`, `LF`):

| Column | Type | Sample Non-Empty / Unique | Description |
| --- | --- | --- | --- |
| `case_id` | TEXT (PK) | 37 / 37 | Matches `case_id` in request CSV (`500` rows required in submission `output.csv`). |
| `allocations_json` | JSON array | 37 / 36 | Array of `{"ad_variant_id": str, "scope": {"scope_id": str}, "allocation_usd": number}`. |
| `unallocated_budget_usd` | REAL / INT | 37 / 21 | `budget_usd - sum(allocation_usd)`. |
| `decision_metrics_json` | JSON array | 37 / 37 | Array of per-`(ad_variant_id, scope)` metric evaluations (`primary`, `secondary`, and in 266/270 sample entries `spend_usd` and `qualifying_outcomes`). |
| `creative_recommendations_json` | JSON array | 37 / 7 | Array of creative recommendations (`ad_variant_id`, `element`, `proposed_change`, plus optional `reference`, `reason`, `source_id`). `[]` when none. |
| `comparisons_json` | JSON array | 37 / 8 | Array of `"analyzed"` and/or `"proposed"` A/B test objects (`[]` when none). |
| `evidence_refs_json` | JSON array | 37 / 37 | Array of `{"source_id": str, "detail": str}` citations (`752` entries across 37 sample rows). |
| `rationale` | TEXT | 37 / 37 | Concise explanation of how the plan satisfies the client's objective, budget, and secondary limit. |

---

## 2. SQLite Databases (`dataset/*.sqlite`)

*Note: None of the eight SQLite files declare formal `FOREIGN KEY` constraints (`PRAGMA foreign_key_list` returns `[]` for all tables); relationships are enforced logically via shared IDs.*

### 2.1 `dataset/ads.sqlite` → table `ads` (221 rows)
- **Primary Key:** `ad_id` (TEXT, 221 distinct)
- **Unique Constraint:** `(campaign_id, ad_id)`
- **Duplicate non-PK groups:** 6 pairs of distinct `ad_id`s share identical `(campaign_id, ad_copy, cta, media_path, ad_source, brand)` (e.g., `ad_194` & `ad_195`).

| Column | Type | Not Null | Nulls / Empty | Distinct | Notes |
| --- | --- | --- | --- | --- | --- |
| `ad_id` | TEXT (PK) | Yes | 0 / 0 | 221 | `ad_01`..`ad_221` |
| `campaign_id` | TEXT | Yes | 0 / 0 | 30 | `campaign_01`..`campaign_30` (peer ads still store the client's `campaign_id` they are compared against). |
| `ad_copy` | TEXT | No | 3 / 0 | 168 | Primary ad text (NULL for 3 ads). |
| `cta` | TEXT | No | 18 / 0 | 19 | Call-to-action button label (e.g., `Shop now`, `Install Now`). |
| `media_path` | TEXT | Yes | 0 / 8 | 81 | Relative path under `dataset/` (`media/<brand>/<file>`). **Multi-image carousels use `\n`-delimited paths** (80 unique paths across 88 files on disk; 8 text-only ads have `''`). |
| `ad_source` | TEXT | Yes | 0 / 0 | 2 | `CHECK (ad_source IN ('campaign','peer'))`. |
| `brand` | TEXT | Yes | 0 / 0 | 40 | 30 client brands + 10 peer brands. |

### 2.2 `dataset/case_scopes.sqlite` → table `case_scopes` (1,239 rows)
- **Primary Key:** `scope_id` (TEXT, 1,239 distinct)
- **Check Constraint:** `(case_id IS NOT NULL AND eligible IS NOT NULL) OR (case_id IS NULL AND eligible IS NULL AND max_spend_usd IS NULL)`
- **Duplicate non-PK groups:** 14 groups (mostly peer scopes with `case_id IS NULL`).

| Column | Type | Not Null | Nulls | Distinct | Notes |
| --- | --- | --- | --- | --- | --- |
| `scope_id` | TEXT (PK) | Yes | 0 | 1,239 | `1,194` client scopes (`case_id IS NOT NULL`), `45` peer scopes (`case_id IS NULL`). |
| `case_id` | TEXT | No | 45 | 537 | Covers all `500` scored + `37` sample `case_id`s; `NULL` for peer benchmark scopes. |
| `country` | TEXT | Yes | 0 | 20 | ISO-2 country code (`US`, `GB`, `IN`, `KR`, `SG`, ...). |
| `region` | TEXT | No | 0 | 63 | City, state/region, or country name (`Boston`, `Seattle`, `California`, ...). |
| `audience` | TEXT | Yes | 0 | 225 | Target audience segment description. |
| `platform` | TEXT | Yes | 0 | 6 | Ad platform (`Facebook`, `Instagram`, ...). |
| `channel` | TEXT | Yes | 0 | 16 | Placement channel (`facebook_feed`, `instagram_feed`, ...). |
| `device` | TEXT | No | 0 | 3 | `mobile`, `desktop`, etc. |
| `os` | TEXT | No | 0 | 8 | `iOS`, `Android`, `web`, etc. |
| `language` | TEXT | No | 2 | 24 | Locale tag (`en-US`, `ko-KR`, `mr-IN`, ...). |
| `age_band` | TEXT | No | 0 | 20 | Age range (`18+`, `25–44`, `25–49`, ...). |
| `eligible` | INTEGER | No | 45 | 2 | `1` = eligible (`726` rows), `0` = ineligible (`468` rows), `NULL` = peer (`45` rows). |
| `max_spend_usd` | REAL | No | 593 | 58 | Scope spend cap (`>= 0`). Among `726` eligible scopes: `617` have `> 0`, `29` have `0.0` (closed/exhausted), `80` have `NULL` (no scope-level cap). |

### 2.3 `dataset/ad_limits.sqlite` → table `ad_limits` (792 rows)
- **Primary Key:** `limit_id` (TEXT, 792 distinct)
- **Check Constraint:** `max_spend_usd IS NOT NULL OR remaining_capacity IS NOT NULL`

| Column | Type | Not Null | Nulls | Distinct | Notes |
| --- | --- | --- | --- | --- | --- |
| `limit_id` | TEXT (PK) | Yes | 0 | 792 | `ad-limit_01`.. |
| `scope_id` | TEXT | Yes | 0 | 324 | Joins to `case_scopes.scope_id`. |
| `ad_id` | TEXT | Yes | 0 | 94 | Joins to `ads.ad_id`. |
| `max_spend_usd` | REAL | No | 0 | 76 | Ad-in-scope spend cap (`>= 0`, `0` nulls in current dataset). |
| `remaining_capacity` | INTEGER | No | 774 | 2 | Populated in `18` rows (`0` or `12`). |
| `effective_on` | TEXT (`YYYY-MM-DD`) | Yes | 0 | 155 | Date the limit takes effect (`68` rows have `effective_on != reported_on`, representing future releases). |
| `reported_on` | TEXT (`YYYY-MM-DD`) | Yes | 0 | 141 | Date the limit notice was published. |
| `reason` | TEXT | Yes | 0 | 263 | Operational explanation OR **signed account finance contribution terms** for reservation `net_value` requests. |

### 2.4 `dataset/delivery_report.sqlite` → table `delivery_report` (2,155 rows)
- **Primary Key:** `delivery_id` (TEXT, 2,155 distinct)
- **No duplicate non-PK rows (`0`).**

| Column | Type | Not Null | Nulls | Distinct | Notes |
| --- | --- | --- | --- | --- | --- |
| `delivery_id` | TEXT (PK) | Yes | 0 | 2,155 | `delivery_01`.. (`2,110` linked to `campaign` ads, `45` linked to `peer` ads). |
| `scope_id` | TEXT | Yes | 0 | 1,236 | Joins to `case_scopes.scope_id`. |
| `delivery_date` | TEXT (`YYYY-MM-DD`) | Yes | 0 | 344 | Date the ad ran. |
| `impressions` | INTEGER | Yes | 0 | 1,976 | `>= 0` |
| `clicks` | INTEGER | Yes | 0 | 1,360 | `>= 0` |
| `interactions` | INTEGER | No | 0 | 1,449 | `>= 0` |
| `video_starts` | INTEGER | No | 1,252 | 758 | `>= 0`; `NULL` for non-video deliveries. |
| `spend_usd` | REAL | Yes | 0 | 962 | Observed historical ad spend (`>= 0`). |
| `ad_id` | TEXT | Yes | 0 | 221 | Joins to `ads.ad_id`. |

### 2.5 `dataset/outcome_reports.sqlite` → table `outcome_reports` (4,571 rows)
- **Primary Key:** `report_id` (TEXT, 4,571 distinct)
- **Unique Constraint:** `(delivery_id, event, reported_on)`
- **Check Constraint:** `settles_on IS NULL OR (count IS NULL AND settles_on >= reported_on)`

| Column | Type | Not Null | Nulls | Distinct | Notes |
| --- | --- | --- | --- | --- | --- |
| `report_id` | TEXT (PK) | Yes | 0 | 4,571 | `outcome-report_01`.. |
| `delivery_id` | TEXT | Yes | 0 | 2,155 | Joins to `delivery_report.delivery_id`. |
| `event` | TEXT | Yes | 0 | 82 | Funnel or outcome event name (`41` funnel events, `41` outcome events). |
| `stage` | TEXT | Yes | 0 | 2 | `'funnel'` (`2,289` rows) or `'outcome'` (`2,282` rows). |
| `count` | INTEGER | No | 62 | 861 | Event count (`NULL` when `settles_on IS NOT NULL`, i.e., pending). |
| `reported_on` | TEXT (`YYYY-MM-DD`) | Yes | 0 | 492 | Snapshot publication date (`167` `(delivery_id, event)` pairs have multiple snapshots). |
| `settles_on` | TEXT (`YYYY-MM-DD`) | No | 4,509 | 57 | Expected settlement date when `count IS NULL` (`62` pending rows). |
| `measurement_definition` | TEXT | No | 4,049 | 166 | Definition note or `"Signed review replacing the cumulative snapshot..."`. |

### 2.6 `dataset/secondary_reports.sqlite` → table `secondary_reports` (2,193 rows)
- **Primary Key:** `report_id` (TEXT, 2,193 distinct)
- **Unique Constraint:** `(delivery_id, metric, reported_on)`
- **Check Constraints:** `numerator IS NULL OR denominator IS NOT NULL`; `settles_on IS NULL OR (numerator IS NULL AND settles_on >= reported_on)`; `numerator BETWEEN 0 AND denominator`.

| Column | Type | Not Null | Nulls | Distinct | Notes |
| --- | --- | --- | --- | --- | --- |
| `report_id` | TEXT (PK) | Yes | 0 | 2,193 | `secondary-report_01`.. |
| `delivery_id` | TEXT | Yes | 0 | 2,096 | Joins to `delivery_report.delivery_id`. |
| `metric` | TEXT | Yes | 0 | 61 | Secondary metric name matching `marketing_requests.secondary_metric`. |
| `numerator` | INTEGER | No | 77 | 117 | Rate numerator (`NULL` iff `settles_on IS NOT NULL`). |
| `denominator` | INTEGER | No | 0 | 617 | Rate denominator (`0` rows have `denominator = 0`). |
| `window_days` | INTEGER | Yes | 0 | 7 | Observation window in days (`>= 0`). |
| `reported_on` | TEXT (`YYYY-MM-DD`) | Yes | 0 | 431 | Snapshot publication date (`76` `(delivery_id, metric)` pairs have multiple snapshots). |
| `settles_on` | TEXT (`YYYY-MM-DD`) | No | 2,116 | 39 | Expected settlement date when `numerator IS NULL` (`77` pending rows). |

### 2.7 `dataset/ab_tests.sqlite` → table `ab_tests` (210 rows)
- **Composite Primary Key:** `(comparison_id, arm_id, delivery_id)`

| Column | Type | Not Null | Nulls | Distinct | Notes |
| --- | --- | --- | --- | --- | --- |
| `comparison_id` | TEXT (PK1) | Yes | 0 | 98 | `98` comparisons (`84` have 2 deliveries; `14` have 3 deliveries where one arm spans 2 deliveries). |
| `arm_id` | TEXT (PK2) | Yes | 0 | 2 | Always `arm_01` or `arm_02` (2 arms per comparison). |
| `delivery_id` | TEXT (PK3) | Yes | 0 | 210 | 1-to-1 with `delivery_report.delivery_id` (all 210 map to client scopes where `case_id IS NOT NULL`). |
| `assignment_method` | TEXT | Yes | 0 | 195 | Randomization & audience assignment description. |
| `changed_element` | TEXT | Yes | 0 | 126 | What changed in treatment arm (`arm_02`). |
| `held_fixed` | TEXT | Yes | 0 | 118 | Factors held constant across arms. |
| `reported_on` | TEXT (`YYYY-MM-DD`) | Yes | 0 | 66 | Comparison report publication date. |

### 2.8 `dataset/video_segment_metrics.sqlite` → table `video_segment_metrics` (594 rows)
- **Primary Key:** `segment_report_id` (TEXT, 594 distinct)
- **Check Constraints:** `segment_start_ms >= 0`, `segment_end_ms > segment_start_ms`, `playbacks_at_end BETWEEN 0 AND playbacks_at_start`.

| Column | Type | Not Null | Nulls | Distinct | Notes |
| --- | --- | --- | --- | --- | --- |
| `segment_report_id` | TEXT (PK) | Yes | 0 | 594 | `video-segment_01`.. |
| `delivery_id` | TEXT | Yes | 0 | 270 | Joins to `delivery_report.delivery_id` (100% map to `.mp4` ads). |
| `segment_start_ms` | INTEGER | Yes | 0 | 79 | Segment start offset in milliseconds from start of original video. |
| `segment_end_ms` | INTEGER | Yes | 0 | 110 | Segment end offset in milliseconds. |
| `playbacks_at_start` | INTEGER | Yes | 0 | 433 | Active video playbacks entering the segment. |
| `playbacks_at_end` | INTEGER | Yes | 0 | 411 | Active video playbacks completing the segment. |
| `cta_clicks` | INTEGER | No | 0 | 86 | CTA clicks logged during this timestamp segment. |
| `reported_on` | TEXT (`YYYY-MM-DD`) | Yes | 0 | 60 | Segment report publication date. |
