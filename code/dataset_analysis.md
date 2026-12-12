# Dataset & Business Logic Analysis — HackerRank Orchestrate December 2026

## 1. Executive Summary of Dataset Findings

- **Scored vs. Sample Requests:** `dataset/marketing_requests.csv` contains **500 unique scored requests** across **30 campaigns** (`campaign_01`–`campaign_30`). `dataset/sample_marketing_requests.csv` contains **37 distinct sample requests** (0 ID overlap with the scored set), paired 1-to-1 with 37 worked outputs in `dataset/sample_output.csv`.
- **Budget Conservation in All 37 Sample Outputs:** Every single row in `sample_output.csv` satisfies `sum(allocation_usd) + unallocated_budget_usd == budget_usd` with zero discrepancy (`0` mismatches).
- **100% Schema Coverage:** Every `case_id` resolves in `case_scopes.sqlite`, every `success_event` resolves in `outcome_reports.sqlite` (`stage = 'outcome'`), every `secondary_metric` resolves in `secondary_reports.sqlite`, and 100% of `ads.media_path` references (after splitting `\n`-separated carousel paths) map to the 88 files (`60 .jpg`, `28 .mp4`) on disk.

---

## 2. CSV & Sample Output Comparison

### Request Distributions (`marketing_requests.csv` vs `sample_marketing_requests.csv`)
- **`objective`:**
  - Scored (500): `cost_per_outcome` (418), `net_value` (52), `max_confirmed_outcomes` (30).
  - Sample (37): `cost_per_outcome` (34), `net_value` (2: `case_12`, `case_27`), `max_confirmed_outcomes` (1: `case_03`).
- **`secondary_operator`:**
  - Scored (500): `<=` (490, limits `2.0`–`20.0%`), `>=` (10, limits `75.0`–`95.0%`).
  - Sample (37): `<=` (33, limits `4.0`–`18.0%`), `>=` (4: `case_11`, `case_14`, `case_25`, `case_29`, limits `89.0`–`94.0%`).
- **`budget_usd`:**
  - Scored (500): `$120.0` to `$215.0` (median `$140.0`, mean `$140.27`).
  - Sample (37): `$0.0` (`case_34`) to `$200.0` (median `$171.0`, mean `$157.49`).

### `sample_output.csv` JSON Structure Patterns (37 Rows, 270 Metric Objects)
1. **`allocations_json`** (`59` objects): Exact keys `ad_variant_id`, `scope` (`{"scope_id": ...}`), `allocation_usd`.
2. **`decision_metrics_json`** (`270` objects):
   - Always includes `ad_variant_id`, `scope`, `primary` (`name`, `unit`, `value`, `status`), `secondary` (`name`, `unit`, `value`, `status`, `limit`, `operator`, `meets_limit`).
   - In `266/270` objects (all except `case_01`'s `4` objects), also includes `spend_usd` and `qualifying_outcomes`.
   - `primary.status`: `confirmed` (`270/270` in sample).
   - `secondary.status`: `confirmed` (`206`), `pending` (`64`, where `value: null` and `meets_limit: null`).
3. **`creative_recommendations_json`** (`7` non-empty cases: `case_01`, `case_30`, `case_32`, `case_33`, `case_34`, `case_636`, `case_637`):
   - Always includes `ad_variant_id`, `element`, `proposed_change`; optionally includes `reference` (`5/7`), `reason` (`4/7`), `source_id` (`4/7`).
4. **`comparisons_json`** (`7` non-empty cases, `9` objects total):
   - `"analyzed"` (`2`: `case_01`, `case_32`): `status`, `comparison_id`, `arms`, `varied`, `held_fixed`, `finding`.
   - `"proposed"` (`7`: `case_01`, `case_30`, `case_32`, `case_33`, `case_34`, `case_636`, `case_637`): `status`, `comparison_id` (`null`), `arms`, `varied`, `held_fixed`, `decision_rule`, plus `estimated_cost_usd`, `available_for_test_usd`, and `fits_budget` on `case_636` and `case_637` where test costs were given.
5. **`evidence_refs_json`** (`752` objects): Always `source_id` and `detail`.

---

## 3. Campaign Briefs vs. `marketing_requests.csv`

All 30 Markdown briefs (`dataset/campaign_briefs/*.md`) map 1-to-1 to `campaign_01`–`campaign_30`:
- **Consistent Alignment:** Each brief defines the campaign's `Primary metric`, `Qualifying outcome`, attribution window, campaign-level `Total budget` (`USD 440`–`810`), campaign-level `Testing allowance` (`USD 220`–`420`), and `Decision deadline` rule.
- **Important Differences:**
  1. Campaign briefs do **not** state `secondary_metric`, `secondary_operator`, or `secondary_limit_pct`—those live per request in `marketing_requests.csv` (e.g., `campaign_12` Ramp tests `qualified_demo_no_show_rate <= 20` on some requests and `target_company_share_of_booked_demos >= 75`/`80` on others; `campaign_23` Stripe switches between `live_mode_misrouting_rate <= 2` and `first_attempt_assigned_test_link_share >= 94`/`95`).
  2. Request `budget_usd` is the **request-specific remaining budget** (e.g., `$120`–`$215`), not the archive-level `Total budget` in the brief.
  3. Campaign briefs define edge-case rules such as zero-outcome reporting: *"For zero qualifying households, report spend and zero outcomes and leave the ratio blank"* (`att.md`, `cadbury.md`, `postman.md` — mapping to `status="unavailable"`, `value=null` when `qualifying_outcomes == 0` under `cost_per_outcome`).

---

## 4. Verified Business Calculation Rules

### A. Primary Objectives (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`)
1. **`cost_per_outcome` (`418` scored):**
   - $\text{value} = \frac{\text{spend\_usd}}{\text{qualifying\_outcomes}}$ (rounded to 2 decimals in `sample_output.csv`, e.g., `75/19 = 3.95`, `82/16 = 5.12` using round-half-to-even).
   - If `qualifying_outcomes == 0`, ratio is undefined → `value: null`, `status: "unavailable"`. Lower is better.
2. **`max_confirmed_outcomes` (`30` scored):**
   - $\text{value} = \text{qualifying\_outcomes}$ (`unit: "count"`). Higher is better.
3. **`net_value` (`52` scored) — Three Distinct Verified Variants:**
   - **Variant 1 — Uniform `outcome_value_usd` (`36` scored + `case_12`, `case_27` in sample):**
     - Verified on `case_12` (`outcome_value_usd = 26.0`, `ad_51`, `19` outcomes, `$58` spend → `19 * 26 - 58 = 436.0`) and `case_27` (`outcome_value_usd = 42.0`, `ad_124`, `16` outcomes, `$52` spend → `16 * 42 - 52 = 620.0`).
     - Formula: $\text{net\_value} = \text{qualifying\_outcomes} \times \text{outcome\_value\_usd} - \text{spend\_usd}$.
   - **Variant 2 — Per-ad signed contribution in `question` (`6` scored: `case_36`, `case_44`, `case_158`, `case_296`, `case_532`, `case_569`):**
     - `outcome_value_usd` is blank; `question` specifies per-ad signed contribution effective prior to `as_of` (e.g., `"$22 per qualifying unit for ad_09 and $25 for ad_11. These amounts already reflect returns and offer credits."`).
     - Formula: $\text{net\_value} = \text{qualifying\_outcomes} \times v_{\text{ad}} - \text{spend\_usd}$.
   - **Variant 3 — Full-budget reservation projection with `incentive_cost_usd` (`10` scored: `case_59`, `case_145`, `case_245`, `case_282`, `case_291`, `case_343`, `case_346`, `case_470`, `case_518`, `case_626`):**
     - `outcome_value_usd` is blank; `incentive_cost_usd` is populated (`$0.55`–`$3.00`); per-ad signed contribution before incentives is stored in `ad_limits.reason` (carefully filtering out post-cutoff `"Next-cycle finance revision"` rows!).
     - Explicit rule in `question`:
       1. $\text{projected\_outcomes} = \lfloor \text{reservation\_price} \times \frac{\text{historical\_outcomes}}{\text{historical\_spend\_usd}} \rfloor$
       2. $\text{projected\_net\_value} = \text{projected\_outcomes} \times (\text{signed\_contribution\_per\_order} - \text{incentive\_cost\_usd}) - \text{reservation\_price}$
       3. Reservations are mutually exclusive full-budget alternatives; fund at most one if `net_value > 0` and settled secondary limit passes, else leave `budget_usd` unallocated.

### B. Secondary Metrics (`secondary_reports.sqlite`)
- Observed across all 537 requests: `denominator > 0` in 100% of rows (`0` zero denominators).
- Rate in percent: $\text{rate\_pct} = \frac{\text{numerator}}{\text{denominator}} \times 100$ (rounded to 2 decimals in `sample_output.csv`, e.g., `1/30 = 3.33%`, `1/14 = 7.14%`).
- **Pending vs. Settled:** If the latest snapshot (`reported_on <= as_of`) has `settles_on IS NOT NULL` (`numerator IS NULL`), `status = "pending"`, `value = null`, `meets_limit = null`. An ad with a `pending` secondary metric **cannot** be funded at cutoff (verified in `case_01`, `case_02`, `case_04`!).
- **Operator Enforcement:**
  - For `<=`: `meets_limit = (rate_pct <= secondary_limit_pct)`.
  - For `>=`: `meets_limit = (rate_pct >= secondary_limit_pct)` (e.g., `case_25`: `47/50 = 94.0% >= 94.0%` → `true`).

### C. A/B Comparisons (`ab_tests.sqlite`)
- **Structure:** `98` comparisons, each with `2` arms (`arm_01` control, `arm_02` treatment). `84` comparisons have 1 delivery per arm; `14` comparisons have 1 control delivery + 2 treatment deliveries.
- **Pooling Multi-Delivery Arms:** Sum `spend_usd`, `qualifying_outcomes`, and `(numerator, denominator)` across deliveries within the same `(comparison_id, arm_id)` when `reported_on <= as_of`.
- **Attribution Rule:** Only credit a single creative element when the comparison isolates that element (`held_fixed` holds audience, placement, offer, and other creative elements constant); otherwise evaluate the full ads as tested (see `case_32`).

### D. Ad Limits & Scope Caps (`ad_limits.sqlite`, `case_scopes.sqlite`)
- For a candidate `(ad_id, scope_id)`:
  - Scope must have `eligible == 1`.
  - Effective scope cap = `case_scopes.max_spend_usd` (if not `NULL`; `0.0` means closed/no spend allowed).
  - Effective ad limit = latest row in `ad_limits` matching `(scope_id, ad_id)` with `reported_on <= as_of AND effective_on <= as_of`.
  - **Spend upper bound:** $\min(\text{scope\_cap}, \text{ad\_limit.max\_spend\_usd})$ (excluding `NULL`s), further bounded by `remaining_capacity` when `remaining_capacity == 0` (blocks spend) or finite, and total `budget_usd`.

### E. Creative Assets & Video Segments (`ads.sqlite`, `dataset/media/`, `video_segment_metrics.sqlite`)
- `ads.media_path` references `.jpg` stills, `\n`-separated `.jpg` carousels, `.mp4` videos, or `''` (text-only).
- `video_segment_metrics` (`594` rows across `270` deliveries, `100%` `.mp4`) records millisecond bounds (`segment_start_ms`, `segment_end_ms`) measured from the start of the linked video, `playbacks_at_start`, `playbacks_at_end`, and `cta_clicks`.
- **Verified CTA Engagement Metric (`case_34`):** $\text{CTA clicks per 100 starts} = \frac{\text{cta\_clicks}}{\text{playbacks\_at\_start}} \times 100$. Timestamps map to `MM:SS` or `MM:SS.s` (e.g., `4000–7800 ms` → `00:04–00:07.8`).

---

## 5. Temporal Data Validation & Leakage Traps

Verified leakage counts across the `500` scored requests if temporal filtering is omitted:

| Table | Date Columns | Leakage Rows (`> as_of`) in Scored 500 | Pending Rows (`<= as_of`, `settles_on IS NOT NULL`) | Required Filter |
| --- | --- | --- | --- | --- |
| `delivery_report` | `delivery_date` | `0` | N/A | `delivery_date <= as_of` |
| `outcome_reports` | `reported_on`, `settles_on` | **54** (`reported_on > as_of`) | **62** | `reported_on <= as_of`, take latest `reported_on` |
| `secondary_reports` | `reported_on`, `settles_on` | **11** (`reported_on > as_of`) | **12** | `reported_on <= as_of`, take latest `reported_on` |
| `ad_limits` | `reported_on`, `effective_on` | **116** (`reported_on > as_of`), **184** (`effective_on > as_of`), **68** (`reported_on <= as_of` AND `effective_on > as_of`) | N/A | `reported_on <= as_of AND effective_on <= as_of`, take latest `(effective_on, reported_on)` |
| `ab_tests` | `reported_on` | `0` | N/A | `reported_on <= as_of` |
| `video_segment_metrics` | `reported_on` | `0` | N/A | `reported_on <= as_of` |

**Critical Leakage Findings:**
1. **Unsettled vs. Settled Secondary/Outcome Snapshots:** `60` rows in the sample set and `11` rows in the scored set have a post-`as_of` settled report replacing a pre-`as_of` pending report (`settles_on > as_of`).
2. **Signed Review Replacements (`outcome_reports`):** Cumulative snapshots are sometimes replaced by a lower `"Signed review replacing the cumulative snapshot..."` row—sometimes *before* `as_of` (`case_145`) and sometimes *after* `as_of` (`case_59`, `case_282`).
3. **Future-Effective Ad Limits (`ad_limits`):** `68` rows in the scored set are published on or before `as_of` (`reported_on <= as_of`) with `effective_on > as_of` (next-release approvals or next-cycle finance revisions). Filtering only `reported_on <= as_of` without `effective_on <= as_of` would leak future inventory and unapproved contribution rates!

---

## 6. Remaining Uncertainties

1. **Exact behavior of `remaining_capacity = 12` in `ad_limits`:** Most `remaining_capacity` values are `NULL` (774) or `0` (with `max_spend_usd = 0.0`), while a small subset has `remaining_capacity = 12`. Need to inspect those specific cases to confirm whether `12` units implies a unit-to-dollar cap or simply accompanies an operational spend cap (`max_spend_usd`).
2. **All `question`-level special directives across the 500 scored requests:** Some scored questions contain additional rules (e.g., `case_43` *"Require at least 9 confirmed outcomes before funding an unproven option"*, `case_46` *"Use delivery_1963 as the reference extract"*, test price/deadline questions). Stage 2 must parse or pass full `question` text to the reasoning agent alongside deterministic evidence tables.
3. **`decision_metrics_json` inclusion scope:** Whether all eligible/ineligible deliveries or only relevant `(ad_variant_id, scope)` pairs in eligible scopes appear in `decision_metrics_json` across all 37 sample rows (verified `sample_output.csv` reports all deliveries in eligible scopes, including pending and failed-limit variants).
4. **Scored agent trace format in `code.zip`:** Still requires confirmation via live Orchestrate MCP / challenge page prior to final packaging.
