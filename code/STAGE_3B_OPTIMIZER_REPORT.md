# Stage 3B Report — Deterministic Budget Optimizer & What-If Simulator

**Date:** 2026-12-12  
**Command Verified:** `pytest code/tests -v`  
**Result:** **40 / 40 PASSED** (`4.05s`, `0` failures, `0` skipped)  
**Stage 3C Readiness:** **READY**

---

## 1. Files Created / Updated

- **`code/tools/optimizer.py`** — Implements `BudgetOptimizationEngine`, `WhatIfSimulator`, and typed Pydantic v2 models (`OptimizationResult`, `AllocationDecision`, `RejectedCandidate`, `WhatIfFinding`).
- **`code/tools/__init__.py`** — Exported Stage 3B models and engines.
- **`code/tests/test_optimizer.py`** — Added 8 deterministic Stage 3B test suites, including full 37-sample `sample_output.csv` allocation regression and full 500-scored-case constraint verification.

---

## 2. Objective Functions, Assumptions, and Tie-Breaking

Optimization operates strictly over candidates marked `is_fundable=True` by `EvidenceConfidenceEngine`:

1. **`cost_per_outcome`:**
   - **Formulation:** Maximize expected confirmed outcomes $\sum_{i \in \mathcal{E}} \left(\frac{O_i}{S_i}\right) x_i$ (where $\frac{O_i}{S_i} = \frac{1}{\text{CPO}_i}$) subject to budget and cap constraints via `scipy.optimize.milp` (HiGHS solver).
   - **Assumption:** Constant marginal historical yield $O_i / S_i$ up to each placement's approved spend cap. Because $O_i > 0$ and $S_i > 0$ for all fundable candidates, maximizing $\sum (O_i / S_i) x_i$ allocates sequentially from lowest `cost_per_outcome` upward until caps or budget bind, rather than trivially leaving valid budget unspent on a single low-CPO scope.
2. **`max_confirmed_outcomes`:**
   - **Formulation:** Maximize expected confirmed outcomes $\sum_{i \in \mathcal{E}} \left(\frac{O_i}{S_i}\right) x_i$ under the same cap and budget constraints.
3. **`net_value`:**
   - **Modes 1 & 2 (Confirmed uniform or per-ad unit value):** Maximize $\sum_{i \in \mathcal{E}} \left(\frac{O_i v_i - S_i}{S_i}\right) x_i$, explicitly excluding any candidate with non-positive marginal net return ($\le 0$). Verified on `case_12` (`$5.39/$` Midwest prioritized over `$4.70/$` Northeast) and `case_27`.
   - **Mode 3 (Mutually exclusive full-budget reservations):** Evaluates projected net value $\lfloor B \cdot \frac{O_i}{S_i} \rfloor (v_i - c_{\text{inc}}) - B$ and funds **at most one** candidate at `allocation_usd = budget_usd` if projected net value $> 0$ and caps allow (`case_59`); otherwise leaves full budget unallocated.
4. **Deterministic Tie-Breaking (Two-Pass Lexicographic MILP):**
   - **Mode A (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value` Modes 1 & 2):**
     - **Pass 1:** Optimizes the exact primary objective vector (`c_primary`) with **zero** epsilon contamination so tiny tie-breaker weights can never alter the primary objective.
     - **Pass 2:** Constrains `c_primary^T x >= opt_primary - 1e-9` and maximizes the secondary tie-break score:
       1. Wider secondary safety margin (`limit - rate` for `<=`, `rate - limit` for `>=`) — verified on `case_132` and `case_516`,
       2. Higher historical `qualifying_outcomes` (`1e-4`),
       3. Explicit lexicographical `(scope_id, ad_variant_id, delivery_id)` index (`1e-7`).
     - Integer USD integrality is enforced automatically by HiGHS MILP **only** when **all** active constraint limits (`budget_usd`, resolved `scope_caps`, grouped `ad_scope_caps`, active `shared_cap`) and variable bounds (`ub`) are whole numbers (`abs(v - round(v)) < 1e-9`); if any active cap or budget is fractional, both lexicographic passes run in continuous LP mode.
   - **Mode B (Reservation Mode 3):** Uses stable two-step explicit sorting: ascending `(scope_id, ad_variant_id, delivery_id)`, then descending `(primary.value, secondary_margin, qualifying_outcomes)`—avoiding character-position hacks such as `ad_variant_id[-1]`.

---

## 3. Constraint Implementation & Stage 3B Audit Fixes

- **Global budget:** $\sum x_i \le \text{budget\_usd}$; `unallocated_budget_usd = budget_usd - sum(x_i)`.
- **Grouped ad-level cap (`Issue 1` fix):** Linear constraint added per unique `(ad_variant_id, scope_id)` group: $\sum_{i \in (a, s)} x_i \le \text{ad\_limit}_{a,s}.\text{max\_spend\_usd}$, preventing multiple deliveries sharing `(ad_variant_id, scope_id)` from multiplying the cap. Positive-spend deliveries for the same `(ad_variant_id, scope_id)` are merged into one `AllocationDecision` (retaining all contributing `delivery_ids`) to prevent duplicate output allocations.
- **Scope-level cap with multi-ad spillover (consistent minimum resolution):** Candidates are grouped by `scope_id` before building bounds and constraints; if multiple records share a `scope_id` with differing `scope_max_spend_usd` values, the minimum applicable cap (`min`) is selected deterministically regardless of candidate order, and $\sum_{i \in \text{scope } s} x_i \le \text{scope\_cap}_s$ allows multi-ad spillover (`case_16`, `case_26`).
- **Shared caps:** $\sum_{i : \text{ad\_id} \in \text{shared\_cap.ad\_ids}} x_i \le \text{shared\_cap.max\_spend\_usd}$ (`case_82`).
- **Eligibility & guardrails:** Only `is_fundable=True` candidates enter the solver (`scope.eligible == 1`, all applicable secondary guardrails `confirmed` and `meets_limit == True`, `min_confirmed_outcomes` met, positive caps, `remaining_capacity != 0`).
- **Non-conversion of `remaining_capacity`:** Positive `remaining_capacity` (e.g., `12` in `case_01`) is never treated as USD; `$55` (`ad-limit_01.max_spend_usd`) governs the spend cap.

---

## 4. What-If Simulator (`Issue 2` Delivery-Identity Fix)

`WhatIfSimulator.simulate()` executes deterministically **only** when regex triggers detect explicit counterfactuals in `request.question`, keying candidates strictly by `delivery_id` (preserving `WhatIfFinding.delivery_id` and never overwriting multi-delivery entries on `(ad_variant_id, scope_id)`):
1. `additional_failure_rate` (`case_08` `+1` return, `case_25` `-1` verified project with fixed cohort size),
2. `max_tolerated_failures` (`case_03`: `floor(limit% * denominator)`),
3. `credited_outcome_reversal` (`case_27`: `-(signed_unit_value_usd - incentive_cost_usd)`),
4. `pending_variant_breakeven` (`case_04`: groups funded allocations by `scope_id` and compares against the **best** funded winner in that scope rather than overwriting `alloc_by_scope`).

Requests without counterfactual questions return `what_if_findings = []`.

---

## 5. Test Results (`pytest code/tests -v`)

All **40 / 40** tests passed in `4.05s`:
- **`code/tests/test_optimizer.py` (12 passed):**
  - `test_optimizer_matches_all_37_sample_allocations_and_budgets` (**37/37 exact match** against `dataset/sample_output.csv`)
  - `test_multi_ad_per_scope_spillover_and_remaining_capacity_not_usd` (`case_01`, `case_16`, `case_26`)
  - `test_shared_cap_enforced_case_82`
  - `test_zero_budget_and_no_fundable_candidates` (`case_34`, `case_429`)
  - `test_all_three_objectives_and_mutually_exclusive_reservation` (`case_01`, `case_03`, `case_12`, `case_59` + negative reservation test)
  - `test_deterministic_tie_breaking_case_132_and_case_516`
  - `test_what_if_simulator_only_runs_when_requested` (`case_02`, `case_03`, `case_04`, `case_08`, `case_25`, `case_27`)
  - `test_all_500_scored_cases_optimize_with_budget_and_cap_invariants`
  - `test_synthetic_grouped_ad_cap_and_no_duplicate_allocations`
  - `test_synthetic_lexicographic_tie_breaking_never_distorts_primary`
  - `test_synthetic_what_if_multiple_deliveries_and_constraints`
  - `test_synthetic_conflicting_scope_caps_and_fractional_caps` (order-independent min scope cap, fractional scope cap with integer ad cap, fractional shared cap, repeated execution determinism, budget conservation)
- Plus all 9 Stage 3A tests and 19 Stage 2 tests (`0` regressions).

---

## 6. Known Limitations (Addressed in Stage 3C / Stage 4)

1. **Test-Budget Reservation vs. Rollout Trade-Offs:** `BudgetOptimizationEngine` allocates the rollout budget first; Stage 3C's `A/B Experiment Analysis Agent` must check whether `unallocated_budget_usd` covers any requested future test (`available_for_test_usd`, `fits_budget`, `fits_deadline`).
2. **Question-Specific Qualitative Overrides:** If a `question` instructs holding budget or adjusting test proposals based on creative/A/B nuance (e.g., `case_55` settled-count-zero rule, or `case_88` test slot schedule in `ad_limits.reason`), Stage 3C/Stage 4's LangGraph synthesis and validation nodes handle those narratives and `comparisons_json`.
3. **What-If Regex Coverage:** Currently covers the 4 verified counterfactual patterns; if unseen phrasing appears in Stage 4's LLM `Request Understanding Agent`, structured What-If requests can invoke `WhatIfSimulator` primitives cleanly.

---

## 7. Stage 3C Readiness

**READY FOR STAGE 3C (Multimodal Creative Intelligence, A/B Experiment Analysis, Risk Validation, & LangGraph + Gemini Orchestration).**
