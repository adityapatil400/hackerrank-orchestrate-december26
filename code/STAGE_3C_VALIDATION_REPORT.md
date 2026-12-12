# Stage 3C Report — Deterministic Risk & Constraint Validation Engine

**Date:** 2026-12-12  
**Command Verified:** `pytest code/tests -v`  
**Result:** **52 / 52 PASSED** (`5.31s`, `0` failures, `0` skipped)  
**Stage 4 Readiness:** **READY**

---

## 1. Implementation Details

### Files Created / Updated
- **`code/tools/validator.py`** — Implements `RiskAndConstraintValidator`, `CaseOutputPlan` (and nested Pydantic v2 models `AllocationItem`, `ScopeRef`, `DecisionMetricItem`, `OutputPrimaryMetric`, `OutputSecondaryMetric`, `CreativeRecommendationItem`, `ComparisonItem`, `EvidenceRefItem`), `ValidationIssue`, and `ValidationResult`.
- **`code/tools/__init__.py`** — Exported all Stage 3C validator and output contract models.
- **`code/tests/test_validator.py`** — Added 12 deterministic validation and fallback test suites (plus full 37-sample `sample_output.csv` pass verification and 500-case CSV serialization verification).

### All 11 Validation Rules Enforced Deterministically
1. **Budget Conservation & Overflow:** `sum(allocation_usd) + unallocated_budget_usd == request.budget_usd` (`1e-6` tolerance) and `sum(allocation_usd) <= request.budget_usd`.
2. **Ad-Level Spending Caps:** Aggregated allocation per `(ad_variant_id, scope_id)` $\le$ active `ad_limit` cap; duplicate `(ad_variant_id, scope_id)` rows in `allocations_json` rejected (`DUPLICATE_ALLOCATION`).
3. **Scope-Level Spending Caps:** Aggregated allocation per `scope_id` $\le$ resolved minimum `scope_max_spend_usd` (`SCOPE_CAP_EXCEEDED`).
4. **Shared Spending Caps:** Combined spend across `shared_cap.ad_ids` $\le$ `shared_cap.max_spend_usd` (`SHARED_CAP_EXCEEDED`).
5. **Scope Eligibility & Fundability:** Every funded pair must match a candidate with `scope_eligible=True` and `is_fundable=True` (`INELIGIBLE_PLACEMENT`, `ZERO_SPENDING_CAPACITY`, `CANDIDATE_NOT_FUNDABLE`).
6. **Primary Metric Evidence & Anti-Fabrication:** Every `decision_metrics_json` entry must match deterministic `ConfidenceAssessmentReport` primary/secondary names, values (`<= 0.02` tolerance), statuses (`confirmed`/`pending`/`unavailable`/`projected`), operators, and `meets_limit` (`FABRICATED_OR_MISMATCHED_METRIC`, `UNSUPPORTED_DECISION_METRIC`).
7. **Secondary Metric Status & Limits:** Funded placements must have `confirmed` and passing secondary checks across all applicable guardrails (`PENDING_EVIDENCE_BLOCKED`, `SECONDARY_GUARDRAIL_FAILED`).
8. **Evidence Provenance & Source Existence:** Every `source_id` in `evidence_refs_json`, `creative_recommendations_json.source_id`, and `analyzed` `comparisons_json.comparison_id` must exist in `EvidenceRegistry`, and `creative_recommendations_json.ad_variant_id` (when non-null) must exist in `ads_by_id` (`INVALID_EVIDENCE_SOURCE`, `UNKNOWN_CREATIVE_AD_ID`).
9. **Strict `as_of` Temporal Cutoff:** Any `source_id` present in `EvidenceRegistry.excluded_ids()` triggers `POST_CUTOFF_EVIDENCE_CITED`.
10. **Mutually Exclusive Reservation Alternatives:** Full-budget reservation cases allow at most 1 funded allocation, which must equal `request.budget_usd` (`RESERVATION_NOT_MUTUALLY_EXCLUSIVE`, `RESERVATION_NOT_FULL_BUDGET`).
11. **Official `CaseOutputPlan` Schema & Test Feasibility:** Strict Pydantic v2 validation + compact single-line JSON CSV serialization (`to_csv_row()`) + proposed-test budget feasibility consistency (`TEST_BUDGET_MISMATCH`, `TEST_FEASIBILITY_MISMATCH`).

### Deterministic Fallback (`build_fallback_plan` / `validate_or_fallback`)
When any validation error occurs, `RiskAndConstraintValidator` never approves the invalid plan and never lets an LLM override deterministic checks. Instead, `validate_or_fallback()` builds a deterministic `CaseOutputPlan` directly from `ConfidenceAssessmentReport`, `OptimizationResult`, and `EvidenceRegistry`, re-validates it, and attaches `REPAIRED_FROM_*` warnings for audit transparency.

---

## 2. Test Results (`pytest code/tests -v`)

All **52 / 52** tests passed in `5.31s`:
- **`code/tests/test_validator.py` (12 passed):**
  - `test_valid_allocation_and_csv_serialization`
  - `test_all_37_sample_outputs_pass_validator` (**37 / 37 worked sample plans pass validation**)
  - `test_budget_overflow_and_conservation_rejected_with_fallback`
  - `test_ineligible_placement_rejected`
  - `test_pending_secondary_metric_rejected`
  - `test_failed_secondary_guardrail_rejected`
  - `test_exceeded_ad_cap_and_exceeded_scope_cap_rejected`
  - `test_exceeded_shared_cap_rejected`
  - `test_invalid_evidence_source_and_post_as_of_rejected`
  - `test_invalid_json_structure_and_fabricated_metric_rejected`
  - `test_reservation_alternatives_validation`
  - `test_all_500_scored_cases_fallback_produces_valid_csv_rows` (**500 / 500 scored requests produce valid fallback CSV rows**)
- Plus all 12 Stage 3B tests, 9 Stage 3A tests, and 19 Stage 2 tests (`0` regressions).

---

## 3. Unresolved Issues (Addressed in Stage 4)

1. **Multimodal Creative Intelligence & Test Feasibility Extraction:** Stage 4 will implement the cached Gemini Vision `media_catalog.json` inspector, `video_segment_metrics` CTA analyzer, and LLM+regex test cost/deadline extractor (`ad_limits.reason` / `question`) so `creative_recommendations_json`, `comparisons_json`, and `rationale` capture rich multimodal and experimental insights before passing through `RiskAndConstraintValidator`.
2. **LangGraph Orchestration & `code/main.py` / `code/evaluation/main.py`:** Wired in Stage 4 on top of Stages 2, 3A, 3B, and 3C.

---

## 4. Stage 4 Readiness

**READY FOR STAGE 4 (Multimodal Creative Intelligence, A/B Experiment Design, LangGraph + Gemini Orchestration, & Evaluation Framework).**
