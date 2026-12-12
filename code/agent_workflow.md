# Agent Workflow & LangGraph Orchestration — GrowthOrbit AI

This document defines the LangGraph execution graph, typed state schema, conditional routing, repair loop, caching, and telemetry flow for **GrowthOrbit AI**.

---

## 1. LangGraph Workflow Diagram

```mermaid
flowchart TD
    START(["Start: MarketingRequestInput (case_id, as_of, ...)"]) --> N1["Node 1: Retrieve Brief & Evidence<br/>(Deterministic: Brief Tool + SQLite as_of Tool)"]
    N1 --> N2["Node 2: Request Understanding Agent<br/>(Hybrid: Regex + Gemini Structured Extraction)"]
    N2 --> N3["Node 3: Evidence Confidence & Metrics Engine<br/>(Deterministic Python: 3 objectives, 3 net_value modes, status)"]
    N3 --> C1{"Creative / Media<br/>Inspection Needed?"}
    C1 -- "Yes (creative/media/vsm/test edit)" --> N4["Node 4: Creative Intelligence Agent<br/>(Cached Gemini Vision + video_segment_metrics)"]
    C1 -- "No" --> C2
    N4 --> C2{"A/B Rows Exist OR<br/>Comparison/Test Requested?"}
    C2 -- "Yes" --> N5["Node 5: A/B Experiment Analysis Agent<br/>(Deterministic Arm Pooling + Gemini Synthesis)"]
    C2 -- "No" --> N6
    N5 --> N6["Node 6: Budget Optimizer & What-If Engine<br/>(Deterministic Python / SciPy + Sensitivity Math)"]
    N6 --> N7["Node 7: Decision Explanation Engine<br/>(Gemini Structured JSON: rationale, refs, recs)"]
    N7 --> N8["Node 8: Risk & Constraint Validation Engine<br/>(Deterministic Pydantic + Invariant Verifier)"]
    N8 --> C3{"Validation Passed?"}
    C3 -- "Yes" --> END(["End: CaseOutputPlan + Trace + Token Usage"])
    C3 -- "No & retries < 1" --> N7
    C3 -- "No & retries >= 1" --> N9["Node 9: Deterministic Fallback Assembler<br/>(Keep verified Python allocations/metrics + safe template rationale)"]
    N9 --> END
```

### Routing Summary (Avoiding Unnecessary LLM Calls)
- **Always Deterministic (`0` LLM calls):** Nodes `1`, `3`, `6`, `8`, `9`.
- **Always Hybrid (`1` lightweight Gemini call):** Node `2` (`Request Understanding Agent` — skipped or minimized if cached/identical `question` pattern? Note: even lightweight Flash call takes `<1k` tokens, and identical `question` strings across the `329` unique questions in `marketing_requests.csv` can be safely parsed deterministically or cached keyed by `(campaign_id, question, objective)`!).
- **Conditionally Invoked (`0` LLM calls when not needed):**
  - `Node 4 (Creative Intelligence Agent)` runs only when `parsed_directives.requires_creative_inspection == True`, `video_segments` exist, or `ab_tests` involve a creative change. Even when invoked, it checks `code/cache/media_catalog.json` first so each unique image/video is analyzed by Gemini Vision at most once across the entire 500-case run.
  - `Node 5 (A/B Experiment Analysis Agent)` runs only when `ab_test_rows` is non-empty or `parsed_directives.requires_ab_analysis` / `requires_test_proposal` is `True`.
- **Always Synthesis (`1` Gemini call):** `Node 7 (Decision Explanation Engine)` generates grounded `rationale`, `evidence_refs_json`, and structured narrative fields.

---

## 2. LangGraph State Schema (`GrowthOrbitState`)

Implemented as a Pydantic v2 `BaseModel` (or `TypedDict` wrapping Pydantic models) passed across nodes:

```text
GrowthOrbitState:
  request: MarketingRequestInput
  brief: CampaignBriefRecord | None
  evidence: RetrievedCaseEvidence | None
  directives: ParsedRequestDirectives | None
  confidence_report: ConfidenceAssessmentReport | None
  creative_output: CreativeIntelligenceOutput | None
  comparisons_output: list[ComparisonItem]
  optimization_result: OptimizationResult | None
  what_if_results: list[WhatIfFinding]
  draft_plan: CaseOutputPlan | None
  validation_verdict: ValidationVerdict | None
  repair_attempts: int = 0
  trace_events: list[TraceEvent]
  token_usage: list[ModelCallUsage]
```

---

## 3. Step-by-Step Node Execution & Data Flow

1. **Initialization & Batch Checkpointing (`code/main.py`):**
   - Reads `dataset/marketing_requests.csv` (500 rows) or `dataset/sample_marketing_requests.csv` (37 rows).
   - Loads `code/cache/media_catalog.json` (persistent creative cache) and opens SQLite connections in read-only mode (`file:...?mode=ro`).
   - Supports per-case checkpointing (e.g., `code/cache/run_checkpoints/<case_id>.json` — excluded from `code.zip` staging) so interrupted runs can resume cleanly while still producing a complete, clean `output.csv` and consolidated `usage_report.md` on the final full run.
2. **Node 1 (`retrieve_evidence`):**
   - Calls `CampaignBriefRetrievalTool(campaign_id)` and `PerformanceEvidenceRetrievalTool(case_id, campaign_id, as_of, success_event, secondary_metric)`.
   - Logs all `excluded_post_cutoff_ids` into `trace_events` for auditability.
3. **Node 2 (`understand_request`):**
   - Runs regex extraction for exact numbers (`$X`, `ad_XX`, `delivery_XX`, dates) + Gemini structured extraction for `ParsedRequestDirectives`.
   - Cross-checks any regex-extracted signed per-ad contribution or test cost against Gemini output (deterministic regex values win on numeric mismatch).
4. **Node 3 (`assess_confidence_and_metrics`):**
   - Executes `EvidenceConfidenceEngine` across all `(ad_id, scope_id)` pairs in `case_scopes` (separating eligible vs ineligible vs peer scopes).
   - Computes exact `primary` (`cost_per_outcome`, `max_confirmed_outcomes`, or `net_value` Modes 1–3) and `secondary` (`<=` / `>=`, `confirmed` vs `pending`), setting `is_fundable` flags.
5. **Node 4 (`analyze_creatives` — conditional):**
   - Resolves `media_path` (splitting `\n` carousels) and checks `media_catalog.json`.
   - For uncached assets relevant to the case, calls Gemini Vision (`image/jpeg` or `video/mp4`) and persists structured visual descriptors to `media_catalog.json`.
   - Joins observations with `video_segment_metrics` (CTA clicks per 100 starts, `MM:SS`–`MM:SS.s` timestamps) and `ad_copy`/`cta`.
6. **Node 5 (`analyze_experiments` — conditional):**
   - Pools multi-delivery `ab_tests` arms in Python (`spend_usd`, `qualifying_outcomes`, `numerator`, `denominator`).
   - Computes deterministic test cost (`estimated_cost_usd` = sum of arms + fees), `available_for_test_usd` (`budget_usd - sum(rollout_allocations)` — or pre-rollout if test proposal depends on rollout, passed cleanly after Node 6 or recomputed deterministically!), `fits_budget`, and `fits_deadline`.
   - *(Design refinement note: Running deterministic rollout optimization BEFORE final `available_for_test_usd` / `fits_budget` check ensures `available_for_test_usd == unallocated_budget_usd` is exact! Therefore, `Node 5` computes deterministic A/B test findings on historical `ab_tests` before optimization, while proposed-test `available_for_test_usd` / `fits_budget` is computed deterministically right after `Node 6`!)*
7. **Node 6 (`optimize_budget_and_what_if`):**
   - Runs `BudgetOptimizationEngine` (Mode A multi-constraint LP/greedy with scope spillover; Mode B mutually exclusive reservations) + `WhatIfSimulator` (`+1` failure rate, `-1` outcome net impact, max tolerated failures, pending break-even).
   - Computes `available_for_test_usd = unallocated_budget_usd` and `fits_budget` / `fits_deadline` deterministically if a test proposal is requested.
8. **Node 7 (`explain_decision`):**
   - Invokes Gemini with `response_schema=CaseOutputPlan` (or partial narrative fields merged with locked deterministic `allocations_json`, `unallocated_budget_usd`, and `decision_metrics_json`!).
   - **Critical Guardrail `[Proposed Design Decision]`:** `allocations_json`, `unallocated_budget_usd`, and `decision_metrics_json` numerical fields are **locked from Python** so Gemini cannot accidentally alter a rounded number or budget total during explanation synthesis.
9. **Node 8 (`validate_constraints`):**
   - Runs `RiskAndConstraintValidationEngine`: checks Pydantic types, JSON compactness, `sum(allocations) + unallocated == budget`, zero post-`as_of` citations, all `evidence_refs_json.source_id` existence, secondary compliance, and `0` vs `null` rules.
   - Routes back to `Node 7` once if repairable, or to `Node 9` deterministic fallback if repair fails.
10. **Trace & Telemetry Finalization:**
    - Appends `CaseTraceRecord` to `code/evaluation/traces/<case_id>.json` and aggregates token counts (`input_tokens`, `output_tokens`, `model_name`, `calls`) for `code/evaluation/usage_report.md`.
