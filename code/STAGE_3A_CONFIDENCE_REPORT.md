# Stage 3A Report — Deterministic Evidence Confidence Engine

**Date:** 2026-12-12  
**Command Verified:** `pytest code/tests -v`  
**Result:** **28 / 28 PASSED** (`2.41s`, `0` failures, `0` skipped)  
**Stage 3B Readiness:** **READY**

---

## 1. Implementation Details

### Files Created / Updated
1. **`code/tools/confidence_engine.py`** — Implements `EvidenceConfidenceEngine`, `ConfidenceAssessmentReport`, `CandidateConfidenceRecord`, and `SecondaryGuardrailCheck` on top of Stage 2 modules (`evidence_retriever`, `metric_calculator`, `evidence_registry`, `request_parser`, `brief_retriever`).
2. **`code/tools/evidence_retriever.py`** *(minimal additive update)* — Added `pre_cutoff_outcome_history` on `RetrievedCaseEvidence` and kept prior pre-cutoff `"Signed"` snapshots marked `cutoff_eligible=True` in `EvidenceRegistry`, enabling `EvidenceConfidenceEngine` to resolve authoritative signed reconciliations when a newer `"Operational dashboard export"` sits at the top of `outcome_reports` (`case_164`, `case_323`).
3. **`code/tools/__init__.py`** — Exported Stage 3A classes (`EvidenceConfidenceEngine`, `ConfidenceAssessmentReport`, `CandidateConfidenceRecord`, `SecondaryGuardrailCheck`).
4. **`code/tests/test_confidence_engine.py`** — Added 9 deterministic Stage 3A test suites covering all requirements and end-to-end execution across all 537 cases (`500` scored + `37` sample).

### Key Capabilities Implemented (No Invented Thresholds)
- **All Three Objectives:** Evaluates `cost_per_outcome`, `max_confirmed_outcomes`, and all three `net_value` modes (uniform `outcome_value_usd`, `question` per-ad signed terms, and projected full-budget reservations with `incentive_cost_usd` + `ad_limits.reason`).
- **Projected vs. Confirmed Separation:** Mode 3 reservation candidates are explicitly tagged `is_projected_reservation=True`, `primary.status="projected"`, `evidence_status="projected"`, with an explicit caveat separating them from confirmed historical performance.
- **Multi-Guardrail Secondary Enforcement:** Evaluates the request's primary secondary metric (`<=` or `>=`) **plus** explicit secondary constraints stated in `question` prose (e.g., `live_mode_misrouting_rate <= 0.0` in `case_382` and `case_429` alongside `first_attempt_assigned_test_link_share`). All applicable secondary guardrails must be `confirmed` and `meets_limit is True` for funding eligibility.
- **Measurement-Definition Caveats:** Detects `"Operational dashboard export"`, `"Provisional browser-session"`, `"Dashboard placeholder"`, `"incomplete"`, and `"still open"` caveats. When an operational dashboard export has an earlier pre-cutoff `"Signed"` reconciliation for the same `(delivery_id, event)` (`case_164` `count=23` vs `27`; `case_323` `count=13` vs `27`), selects the latest signed pre-cutoff snapshot and records the caveat explicitly.
- **Safe Handling of `remaining_capacity`, `shared_cap`, and Minimum Outcomes:**
  - `remaining_capacity == 0` blocks funding; positive `remaining_capacity` (e.g., `12` in `case_01`) is preserved with `remaining_capacity_note` stating its unit is unverified as USD and not converted.
  - `min_confirmed_outcomes` (e.g., `case_43` `>= 9`) is enforced strictly against settled outcome counts.
  - `shared_cap` (`case_82`) and `full_budget_reservations_only` (`case_59`) are preserved on `ConfidenceAssessmentReport` for the Stage 3B Budget Optimizer.
- **End-to-End Provenance Audit:** Every candidate validates all cited `source_id`s (`case_id`, `scope_id`, `ad_id`, `delivery_id`, `outcome-report_*`, `secondary-report_*`, `ad-limit_*`) against `EvidenceRegistry.is_valid_citation(...)`, raising immediately on any post-cutoff reference.

---

## 2. Test Results (`pytest code/tests -v`)

All **28** tests passed in `2.41s`:
- **`code/tests/test_confidence_engine.py` (9 passed):**
  - `test_confirmed_pending_and_remaining_capacity_note_case_01`
  - `test_zero_confirmed_outcomes_and_unavailable_status` (`case_55`)
  - `test_secondary_operators_le_and_ge_boundary` (`case_25`)
  - `test_multiple_secondary_guardrails_enforced_case_429_and_synthetic_fail` (`case_429`, `case_382` + synthetic misroute failure)
  - `test_minimum_confirmed_outcomes_and_shared_cap_preserved` (`case_43`, `case_82`)
  - `test_ineligible_placements_and_zero_caps_blocked` (`case_02`, `case_03`)
  - `test_net_value_modes_and_projected_separation` (`case_12`, `case_36`, `case_59`)
  - `test_temporal_cutoff_and_measurement_definition_caveats` (`case_164`, `case_323`)
  - `test_all_537_cases_confidence_engine_end_to_end` (all 500 scored + 37 sample requests)
- **`code/tests/test_database_and_briefs.py` (7 passed)**
- **`code/tests/test_evidence_and_temporal.py` (7 passed)**
- **`code/tests/test_metric_calculator.py` (5 passed)**

---

## 3. Remaining Unresolved Rules (Handled in Stage 3B / 3C)

1. **Budget Optimization & Shared Caps (`Stage 3B`):** Enforcing `shared_cap` (`sum_{a in shared_cap.ad_ids} x_a <= max_spend_usd`), scope-level multi-ad spillover (`case_16`, `case_26`), and full-budget mutually exclusive reservations (`full_budget_reservations_only`) inside the deterministic optimizer.
2. **Test Quote & Schedule Parsing (`Stage 3C`):** Extracting per-arm media cost, setup fees, recipient inventory, and delivery+review calendar arithmetic from `ad_limits.reason` (`case_88`) and `question` (`case_91`, `case_636`, `case_637`) for `comparisons_json`.
3. **Conditional Creative Test Rules (`Stage 3C`):** Acting on `propose_creative_test_only_if_settled_count_is_zero` (`case_55`) and creative/multimodal inspection via Gemini Vision.

---

## 4. Readiness for Stage 3B

**READY FOR STAGE 3B (Deterministic Budget Optimization Engine & What-If Simulator).** Every `(ad_variant_id, scope_id)` across all 537 requests now produces a strictly verified, provenance-backed `CandidateConfidenceRecord` with `is_fundable`, `effective_cap_usd`, `all_secondary_checks`, and `shared_cap` ready for optimization.
