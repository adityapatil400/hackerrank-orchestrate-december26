# Evaluation Strategy — GrowthOrbit AI (`code/evaluation/`)

This document defines the multi-tier testing and evaluation strategy required to verify GrowthOrbit AI before submission and produce `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.

---

## 1. Tier 1: Pytest Unit & Integration Test Suite (`code/tests/`)

Executed during development via `pytest` (`0` LLM cost):
1. **Brief & SQLite Retrieval Tests:**
   - All 30 `campaign_briefs/*.md` files resolve cleanly (`campaign_01`–`campaign_30`).
   - All `500` scored + `37` sample `case_id`s resolve in `case_scopes.sqlite` with `0` orphan joins.
   - Multi-image `\n`-delimited `ads.media_path` values map 100% to existing files in `dataset/media/`.
2. **Temporal Leakage Regression Tests (`as_of`):**
   - `case_01` (`delivery_04`): `secondary_reports` returns `pending` (`2026-06-05` snapshot), NOT the `2026-06-08` settled snapshot.
   - `case_59`, `case_282` vs `case_145`: `outcome_reports` `"Signed review replacing the cumulative snapshot"` is included iff `reported_on <= as_of`.
   - `case_62` & `case_59`: `ad_limits` rows with `reported_on <= as_of` and `effective_on > as_of` (e.g., `"Next-cycle finance revision"`) are strictly excluded.
3. **Business Calculation Tests:**
   - `cost_per_outcome` with `qualifying_outcomes == 0` → `value = None`, `status = "unavailable"`.
   - `net_value` Modes 1 (`case_12`, `case_27`), 2 (`case_36`), and 3 (`case_59`, `case_145`).
   - Secondary operators `<=` and `>=` exact boundary equality (`case_25`: `47/50 = 94.0% >= 94.0%` → `True`).
   - Multi-delivery A/B arm pooling across all `14` three-delivery comparisons in `ab_tests.sqlite`.
   - Multi-ad-per-scope spillover optimization (`case_16`, `case_26`) and zero-budget hold (`case_34`).
4. **Adversarial Validator Tests:**
   - Inject synthetic post-`as_of` `source_id`, ineligible `scope_id`, pending-secondary allocation, or budget overflow into `RiskAndConstraintValidationEngine` and assert 100% rejection.

---

## 2. Tier 2: 37-Sample Calibration Benchmark (`sample_output.csv`)

Before running the 500 scored requests, execute GrowthOrbit AI on `dataset/sample_marketing_requests.csv` (37 rows) and compare against `dataset/sample_output.csv`:
- **Exact Match Targets:**
  - `100%` budget conservation (`sum(allocation_usd) + unallocated_budget_usd == budget_usd`).
  - `allocations_json` & `unallocated_budget_usd` alignment across all 37 cases (including `case_16`, `case_26` spillover, `case_12`, `case_27` `net_value`, `case_03` `max_confirmed_outcomes`, `case_34` zero budget).
  - `decision_metrics_json` exact numeric values and `confirmed` vs `pending` statuses.
  - Creative timestamp/copy alignment (`case_01`, `case_30`, `case_32`, `case_33`, `case_34`, `case_636`, `case_637`).
  - A/B comparison findings and test budget feasibility (`case_636`: `fits_budget=true`, `case_637`: `fits_budget=false`).

---

## 3. Tier 3: Full Scored Run Evaluator (`code/evaluation/main.py`)

Runs on the actual generated `output.csv` (500 scored rows) and saved LangGraph per-case traces (`code/evaluation/traces/<case_id>.json`):

### Per-Case Audit Dimensions (Required by `problem_statement.md`)
1. **Evidence Check (Deterministic):**
   - Retrieved correct campaign brief and all `case_scopes` for `case_id`.
   - Zero post-`as_of` snapshots (`outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`) used in metrics or cited in `evidence_refs_json`.
   - Every `source_id` in `evidence_refs_json` exists in retrieved pre-cutoff records.
2. **Reasoning Check (Deterministic + Selective LLM Judge):**
   - `decision_metrics_json` matches Python-recomputed primary/secondary values (`<= 0.01` rounding tolerance) and statuses (`confirmed`/`pending`/`unavailable`/`projected`).
   - When `ab_tests` exist by `as_of`, `comparisons_json` includes `"analyzed"` findings consistent with pooled arm totals and `held_fixed` isolation rules.
   - When a future test is proposed with request pricing/deadlines, `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` match deterministic checks.
   - Creative recommendations cite valid `ad_id`s, `video_segment_metrics` timestamps, or copy/visual details supported by retrieved records.
3. **Decision Check (Deterministic):**
   - Exact header (`8` columns), `500` unique `case_id`s, valid UTF-8 LF compact JSON (`0` vs `null` enforced).
   - `sum(allocation_usd) + unallocated_budget_usd == budget_usd`.
   - All funded placements satisfy `eligible == 1`, `secondary.status == 'confirmed'`, `meets_limit == True`, `ad_limit` cap, `scope` cap, and `remaining_capacity != 0`.

### Required Evaluation Deliverables in `code.zip`
1. **`code/evaluation/evaluation.md`:**
   - Summary scorecard (total `PASS` / `WARN` / `FAIL` counts across Evidence, Reasoning, and Decision).
   - One structured verdict entry per scored `case_id` (`500` entries) stating verdict, reason, and key evidence/reasoning/decision verification steps.
2. **`code/evaluation/usage_report.md`:**
   - Generated strictly from the telemetry log of the **final full-dataset run** that produced the submitted `output.csv`:
     - Model providers and exact model names used,
     - Number of model calls, input tokens, output tokens,
     - Total tokens and average tokens per request (`total / 500`),
     - Estimated total cost and estimated cost per request (`cost / 500`),
     - Per-model breakdown + overall totals (if multiple models such as Gemini Flash + Gemini Pro are used).
     - Note: Evaluator LLM judge calls (if any) are tracked separately and clearly distinguished from the inference run totals.
