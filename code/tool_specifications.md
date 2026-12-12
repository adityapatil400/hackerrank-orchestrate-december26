# Tool & Module Specifications — GrowthOrbit AI

All specifications below preserve the official `output.csv` contract (`dataset/output_json.md`) and verified SQLite schemas (`code/data_dictionary.md`, `code/data_relationships.md`).

---

## 1. Shared Pydantic Output Contract (`CaseOutputPlan`)

```python
from typing import Literal
from pydantic import BaseModel, Field

class ScopeRef(BaseModel):
    scope_id: str

class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float  # Serialized as int if whole dollar, float otherwise

class PrimaryMetric(BaseModel):
    name: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    value: float | int | None
    unit: Literal["USD", "count"]
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]

class SecondaryMetric(BaseModel):
    name: str
    value: float | None
    unit: Literal["percent"]
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: bool | None

class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric

class CreativeRecommendationItem(BaseModel):
    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None

class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None           # Required when status == "analyzed"
    decision_rule: str | None = None     # Required when status == "proposed"
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str

class CaseOutputPlan(BaseModel):
    case_id: str
    allocations_json: list[AllocationItem]
    unallocated_budget_usd: float | int
    decision_metrics_json: list[DecisionMetricItem]
    creative_recommendations_json: list[CreativeRecommendationItem]
    comparisons_json: list[ComparisonItem]
    evidence_refs_json: list[EvidenceRefItem]
    rationale: str
```

---

## 2. Deterministic Tools (`LLM Needed: No`)

### 2.1 Campaign Brief Retrieval Tool (`code/tools/brief_tool.py`)
- **Input:** `campaign_id: str`
- **Behavior:** Scans `dataset/campaign_briefs/*.md`, matches `**Campaign ID** \`campaign_XX\``, parses headings (`What the campaign is about`, `Primary metric`, `Qualifying outcome`, `Total budget`, `Testing allowance`, `Decision deadline`).
- **Output:** `CampaignBriefRecord` (Pydantic model).
- **Error Handling:** Raises `ValueError` if `campaign_id` is not found among the 30 files.

### 2.2 Performance Evidence Retrieval Tool (`code/tools/evidence_tool.py`)
- **Input:** `case_id: str`, `campaign_id: str`, `as_of: str`, `success_event: str`, `secondary_metric: str`
- **SQLite Connections:** Opens all 8 DBs with `sqlite3.connect(f"file:{path}?mode=ro", uri=True)`.
- **Mandatory Cutoff & Deduplication Rules:**
  1. `case_scopes`: Select all rows where `case_id = :case_id` (both `eligible = 1` and `eligible = 0`), plus peer scopes (`case_id IS NULL`) linked to `ads.campaign_id = :campaign_id AND ads.ad_source = 'peer'`.
  2. `delivery_report`: Filter `delivery_date <= :as_of`.
  3. `outcome_reports`: Filter `reported_on <= :as_of`; partition by `(delivery_id, event)` ordered by `reported_on DESC, report_id DESC`, keep `rn = 1`. Record any rows with `reported_on > :as_of` in `excluded_post_cutoff_ids` for auditability.
  4. `secondary_reports`: Filter `reported_on <= :as_of`; partition by `(delivery_id, metric)` ordered by `reported_on DESC, report_id DESC`, keep `rn = 1`.
  5. `ad_limits`: Filter `reported_on <= :as_of AND effective_on <= :as_of`; partition by `(scope_id, ad_id)` ordered by `effective_on DESC, reported_on DESC, limit_id DESC`, keep `rn = 1`.
  6. `ab_tests`: Filter `reported_on <= :as_of` on deliveries belonging to `case_id`.
  7. `video_segment_metrics`: Filter `reported_on <= :as_of` on deliveries belonging to `case_id`.
  8. `ads.media_path`: Split on `"\n"` to resolve multi-image carousel paths; verify each resolved path exists under `dataset/`.

### 2.3 Evidence Confidence Engine (`code/tools/confidence_engine.py`)
- **Input:** `RetrievedCaseEvidence`, `ParsedRequestDirectives`, `MarketingRequestInput`
- **Deterministic Rules `[Verified Challenge Contract]`:**
  1. **Primary Metric Computation:**
     - `cost_per_outcome`: If `outcome_snapshot` missing → `status="unavailable"`, `value=None`. Else if `settles_on IS NOT NULL` (`count IS NULL`) → `status="pending"`, `value=None`. Else if `count == 0` → `status="unavailable"`, `value=None`. Else `round(spend_usd / count, 2)`, `status="confirmed"`.
     - `max_confirmed_outcomes`: `value = count`, `unit="count"`, `status="confirmed"` (or `"pending"`/`"unavailable"`).
     - `net_value`:
       - **Mode 1 (`outcome_value_usd` present):** `round(count * outcome_value_usd - spend_usd, 2)`, `status="confirmed"`.
       - **Mode 2 (`question` specifies per-ad signed contribution `v_ad`):** `round(count * v_ad - spend_usd, 2)`, `status="confirmed"`.
       - **Mode 3 (`incentive_cost_usd` present + signed contribution in `ad_limits.reason`):**
         `proj_outcomes = math.floor(budget_usd * (count / spend_usd))`
         `value = round(proj_outcomes * (signed_contrib - incentive_cost_usd) - budget_usd, 2)`
         `status = "projected"` (or marked clearly per contract; only fundable if `secondary.status == "confirmed"` and `meets_limit == True` and `value > 0`).
  2. **Secondary Metric Computation:**
     - If `secondary_snapshot` missing → `status="unavailable"`, `value=None`, `meets_limit=None`.
     - Else if `settles_on IS NOT NULL` (`numerator IS NULL`) → `status="pending"`, `value=None`, `meets_limit=None`.
     - Else if `denominator == 0` → `status="unavailable"`, `value=None`, `meets_limit=None`.
     - Else `rate = round(100.0 * numerator / denominator, 2)`, `status="confirmed"`, `meets_limit = (rate <= limit) if op == "<=" else (rate >= limit)`.
  3. **Confidence & Fundability Gate (`is_fundable`):**
     - `True` iff: `scope.eligible == 1`, `secondary.status == "confirmed"`, `secondary.meets_limit is True`, `primary.status in {"confirmed", "projected"}` (where `"projected"` only applies to Mode 3 reservation requests), `qualifying_outcomes >= min_outcomes_required` (from `directives`, default `1` for `cost_per_outcome`), and effective spend cap $> 0$ (`remaining_capacity != 0`).
     - Inspects `measurement_definition` for provisional/duplicate caveats (e.g., `"Provisional browser-session completions..."`) and flags them in `ConfidenceAssessmentReport` without inventing unsupported numeric thresholds.

### 2.4 Budget Optimization Engine & What-If Simulator (`code/tools/optimizer.py`)
- **Input:** `budget_usd`, `objective`, `ConfidenceAssessmentReport`, `ParsedRequestDirectives`
- **Optimization Solver (`scipy.optimize.milp` / deterministic constrained allocator):**
  - **Mode A (Standard Multi-Scope / Multi-Ad):**
    - Decision variable `x_{a,s} >= 0` for each `(ad_id, scope_id)` with `is_fundable == True`.
    - Upper bound per variable: `ad_limit_{a,s}.max_spend_usd` if active, else `budget_usd`.
    - Scope constraint: `sum_{a} x_{a,s} <= scope_s.max_spend_usd` (if `scope_s.max_spend_usd is not None`).
    - Global budget constraint: `sum_{a,s} x_{a,s} <= budget_usd`.
    - Objective coefficients (maximizing efficiency per dollar):
      - `cost_per_outcome` / `max_confirmed_outcomes`: `qualifying_outcomes / spend_usd` (equivalently `1 / cost_per_outcome`).
      - `net_value` (Modes 1 & 2): `(qualifying_outcomes * v_ad - spend_usd) / spend_usd` (verified against `case_12`, where Midwest `$5.39/$` outranked Northeast `$4.70/$`).
    - Ties broken by settled secondary margin (distance inside limit) and `qualifying_outcomes`.
  - **Mode B (Mutually Exclusive Full-Budget Reservations — 10 `net_value` Mode 3 cases):**
    - Selects at most one fundable `(ad_id, scope_id)` with maximum positive projected `net_value > 0`, assigning `allocation_usd = budget_usd`; if none $> 0$, returns `[]`.
  - **Output Reconciliation:** `unallocated_budget_usd = round(budget_usd - sum(allocation_usd), 2)`.
- **What-If Sensitivity Calculator (`WhatIfSimulator`):**
  - Computes exact requested counterfactuals (only when `what_if_queries` exist):
    - `+1` failure/return rate: `round(100.0 * (num + 1) / (denom + 1), 2)` or `round(100.0 * (num + 1) / denom, 2)` (distinguishing fixed cohort size `"with the cohort size held fixed"` like `case_25` vs adding 1 return to cohort like `case_08`).
    - Max tolerated failures under `<= limit%`: `math.floor((limit_pct / 100.0) * denom)`.
    - `-1` credited order dollar impact: `-outcome_value_usd` (verified `case_27`: `-$42`).
    - Pending variant break-even: `spend_usd / qualifying_outcomes` vs winning variant's `cost_per_outcome` (verified `case_04`).

### 2.5 Risk & Constraint Validation Engine (`code/tools/validator.py`)
- **Input:** `CaseOutputPlan`, `RetrievedCaseEvidence`, `OptimizationResult`
- **Deterministic Checks:**
  1. `CaseOutputPlan` Pydantic validation succeeds.
  2. `sum(a.allocation_usd for a in allocations) + unallocated_budget_usd == request.budget_usd`.
  3. Every `AllocationItem` refers to `eligible == 1`, `is_fundable == True`, within `ad_limit` and `scope_cap`.
  4. Every `evidence_refs_json[i].source_id` exists in the pre-cutoff retrieved set (`case_id`, `scope_*`, `ad_*`, `delivery_*`, `outcome-report_*`, `secondary-report_*`, `ad-limit_*`, `ab-test_*`, `video-segment_*`).
  5. Zero post-`as_of` IDs appear in `evidence_refs_json` or `comparisons_json`.
  6. `comparisons_json` proposed test `available_for_test_usd == unallocated_budget_usd` and `fits_budget == (estimated_cost_usd <= unallocated_budget_usd)` when test cost is specified.

---

## 3. LLM & Multimodal Agent Modules (`LLM Needed: Yes` / `Conditional`)

| Module | Trigger Condition | Gemini Role & Schema | Fallback on LLM Failure |
| --- | --- | --- | --- |
| **1. Request Understanding Agent** | Always (or cached by unique `question` text) | Extract `ParsedRequestDirectives` (`response_schema`); cross-checked with regex for `$` amounts, `ad_*`, `delivery_*`, dates. | Deterministic regex-only `ParsedRequestDirectives` with conservative inspection flags. |
| **4. Creative Intelligence Agent** | Conditional (`creative/media` prompt, `video_segment_metrics` present, or creative A/B test) | Inspect uncached `.jpg`/carousel/`.mp4` via Gemini Vision (`media_catalog.json`), connect visual/copy details + `video_segment_metrics` to `CreativeRecommendationItem`s. | Use `ad_copy`, `cta`, and `video_segment_metrics` timestamps without unverified visual claims. |
| **5. A/B Experiment Analysis Agent** | Conditional (`ab_test_rows` present or test/comparison requested) | Synthesize `"analyzed"` `finding` from Python-pooled arm metrics and design `"proposed"` A/B test (`arms`, `varied`, `held_fixed`, `decision_rule`); Python locks `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline`. | Deterministic summary of Python-pooled arm stats (`spend`, `outcomes`, `secondary_rate`, `meets_limit`). |
| **9. Decision Explanation Engine** | Always | Generate grounded `rationale` and `evidence_refs_json` from locked deterministic outputs (`allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`). | Deterministic template rationale + auto-generated `evidence_refs_json` covering all used `source_id`s. |
