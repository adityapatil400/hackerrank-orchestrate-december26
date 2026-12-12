# System Architecture Plan — GrowthOrbit AI

**Product:** GrowthOrbit AI  
**Tagline:** *Smarter Campaigns. Evidence-Driven Decisions. Sustainable Growth.*  
**Challenge:** HackerRank Orchestrate December 2026 — *Are the Campaigns Working?*

> **Labeling Convention:** Throughout this document, **`[Verified Challenge Contract]`** marks rules observed directly in `problem_statement.md`, `dataset/output_json.md`, `dataset/sample_output.csv`, and the SQLite/brief schemas. **`[Proposed Design Decision]`** marks architectural choices introduced for GrowthOrbit AI that do not alter official schemas or invent unsupported numeric thresholds.

---

## 1. Executive Architecture Overview

GrowthOrbit AI is an **Evidence-Gated Marketing Intelligence Agent** designed to minimize LLM hallucination, prevent temporal (`as_of`) data leakage, and maximize deterministic auditability across all 500 scored requests (`dataset/marketing_requests.csv`).

### Core Architectural Principle `[Proposed Design Decision]`
- **Deterministic Core, LLM at the Edges:** All SQLite retrieval, temporal filtering (`reported_on <= as_of`, `effective_on <= as_of`), snapshot deduplication, metric math, `net_value` projection, A/B arm pooling, constrained budget optimization (`scipy.optimize`), and output verification execute in **pure Python**.
- **Selective Gemini Invocation:** Google Gemini is invoked *only* where natural-language reasoning or multimodal perception is required:
  1. Extracting unstructured directives/constraints from `question` and `measurement_definition` (`Request Understanding Agent`),
  2. Inspecting creative images, carousels, and videos via a **cached media catalog** (`Creative Intelligence Agent`), and
  3. Synthesizing `creative_recommendations_json`, `comparisons_json` narratives/proposals, and `rationale` strictly from verified tool outputs (`Decision Explanation Engine`).

### Technology Stack Status (Verified in Local Environment)
| Component | Role | Local Status |
| --- | --- | --- |
| **Python 3 + SQLite (`sqlite3`)** | Deterministic retrieval, cutoff gating, calculations | Installed (stdlib) |
| **Pydantic (`pydantic`)** | Typed state, tool I/O, strict `output.csv` JSON validation | Installed |
| **SciPy (`scipy.optimize.milp` / `linprog`)** | Constrained linear/integer budget optimization (`OR-Tools` optional alternative) | Installed (`scipy`; `ortools` not installed) |
| **Pandas / NumPy (`pandas`, `numpy`)** | CSV ingestion, tabular aggregation, deterministic metrics | Installed |
| **Pytest (`pytest`)** | Unit, integration, temporal leakage, and 37-sample regression tests | Installed |
| **FastAPI (`fastapi`)** | Optional read/demo API wrapper over the LangGraph runner | Installed |
| **LangGraph (`langgraph`)** | Stateful graph orchestration, conditional routing, trace capture | To declare in `code/requirements.txt` (Stage 2) |
| **Google Gemini API (`google-genai`)** | Reasoning, multimodal image/video inspection, token telemetry | To declare in `code/requirements.txt` (Stage 2) |

---

## 2. Ten-Module Architecture & Contracts

Each of the 10 required modules has an explicit responsibility, typed I/O contract, LLM policy, error handling strategy, and evaluation method (full Pydantic schemas and SQL contracts are detailed in `code/tool_specifications.md`).

### Module 1: Request Understanding Agent
- **Responsibility:** Parse the request row (`marketing_requests.csv`) and extract structured directives from `question` (e.g., per-ad signed contributions in `question`, minimum confirmed outcome floors, specific reference delivery IDs, test arm costs/fees/result deadlines, sensitivity/what-if prompts, and creative-inspection triggers).
- **Input Schema:** `MarketingRequestInput` (`case_id`, `campaign_id`, `question`, `as_of`, `decision_deadline`, `budget_usd`, `objective`, `success_event`, `outcome_value_usd`, `incentive_cost_usd`, `secondary_metric`, `secondary_operator`, `secondary_limit_pct`).
- **Output Schema:** `ParsedRequestDirectives` (deterministic regex extractions + Gemini structured flags: `requires_creative_inspection`, `requires_ab_analysis`, `requires_test_proposal`, `test_cost_spec`, `test_deadline`, `min_confirmed_outcomes`, `question_ad_contributions`, `what_if_queries`, `reference_delivery_ids`).
- **Tools Required:** Regex/rule parser + Gemini structured output (`response_schema`).
- **LLM Needed:** **Yes** (hybrid: deterministic regex parses exact dollar figures/dates/IDs; Gemini extracts semantic intent, test parameters, and what-if questions).
- **Error Handling:** Retry once on schema validation failure; fall back to deterministic regex parser + safe defaults (enabling creative/A/B inspection flags conservatively).
- **Evaluation Method:** Unit tests on known tricky `sample_marketing_requests.csv` and scored `question` patterns (`case_01`, `case_34`, `case_36`, `case_43`, `case_46`, `case_59`, `case_636`, `case_637`).

### Module 2: Campaign Brief Retrieval Tool
- **Responsibility:** Load and parse the campaign Markdown brief (`dataset/campaign_briefs/*.md`) matching `campaign_id` into structured campaign metadata (title, primary metric definition, qualifying outcome definition, attribution windows, total campaign budget, testing allowance, decision deadline rule).
- **Input Schema:** `BriefQueryInput(campaign_id: str)`.
- **Output Schema:** `CampaignBriefRecord` (`campaign_id`, `brand`, `title`, `about`, `primary_metric_desc`, `qualifying_outcome_desc`, `total_budget_usd`, `testing_allowance_usd`, `decision_deadline_rule`, `raw_markdown`).
- **Tools Required:** Local filesystem reader + Markdown section parser (cached at startup across all 30 briefs).
- **LLM Needed:** **No** (100% deterministic Markdown parsing).
- **Error Handling:** Raise explicit `MissingBriefError` if `campaign_id` is absent across all 30 brief files (verified 30/30 coverage in Stage 1.2).
- **Evaluation Method:** Pytest asserting all 30 `campaign_01`–`campaign_30` IDs resolve cleanly with non-empty fields.

### Module 3: Performance Evidence Retrieval Tool
- **Responsibility:** Execute read-only (`?mode=ro`) SQLite queries across all 8 databases for a given `case_id`, `campaign_id`, `as_of`, `success_event`, and `secondary_metric`, enforcing strict temporal gating (`reported_on <= as_of`, `delivery_date <= as_of`, `effective_on <= as_of`), snapshot deduplication via SQL `ROW_NUMBER()`, `\n`-carousel path splitting, and peer benchmark retrieval.
- **Input Schema:** `EvidenceQueryInput(case_id, campaign_id, as_of, success_event, secondary_metric)`.
- **Output Schema:** `RetrievedCaseEvidence` (`scopes`, `deliveries`, `outcome_snapshots`, `secondary_snapshots`, `active_ad_limits`, `ads_catalog`, `peer_benchmarks`, `ab_test_rows`, `video_segments`, `excluded_post_cutoff_ids`).
- **Tools Required:** SQLite connection manager (`sqlite3`), SQL query templates from `code/data_relationships.md`.
- **LLM Needed:** **No** (100% deterministic SQLite).
- **Error Handling:** Fail fast on SQL/schema errors; verify `0` rows have `reported_on > as_of` or `effective_on > as_of` via post-query assertion.
- **Evaluation Method:** Temporal leakage Pytest suite verifying exact `as_of` filtering on known multi-snapshot trap cases (`case_01`, `case_59`, `case_145`, `case_282`, `case_62`).

### Module 4: Creative Intelligence Agent
- **Responsibility:** Inspect ad copy, CTAs, single `.jpg` images, `\n`-delimited `.jpg` carousels, and `.mp4` videos (`dataset/media/`), correlate visual/copy elements with `video_segment_metrics` (e.g., CTA clicks per 100 starts, `MM:SS` timestamps) and peer creatives, and produce grounded creative recommendations.
- **Input Schema:** `CreativeAnalysisInput(case_id, ads_catalog, video_segments, peer_benchmarks, parsed_directives, performance_summary)`.
- **Output Schema:** `CreativeIntelligenceOutput` (`asset_observations` keyed by `ad_id`, `segment_engagement_summaries`, `creative_recommendations: list[CreativeRecommendation]`, `evidence_refs: list[EvidenceRef]`).
- **Tools Required:** `creative_media_tool` (asset path resolver + persistent `code/cache/media_catalog.json` cache + video segment calculator) + Gemini Vision/Multimodal API.
- **LLM Needed:** **Yes — Conditional** (triggered only when `parsed_directives.requires_creative_inspection` is true, `video_segments` exist, `ab_tests` involve creative changes, or `ad_copy`/`media_path` inspection is needed; uses cached asset descriptors first to avoid redundant video uploads).
- **Error Handling:** If a media file fails API upload or times out, retry with exponential backoff; fall back to `ad_copy`, `cta`, and `video_segment_metrics` numerical data without fabricating visual details.
- **Evaluation Method:** Sample verification on `case_01`, `case_30`, `case_32`, `case_33`, `case_34`, `case_636`, `case_637` checking timestamp accuracy (`00:03–00:04`, `00:04–00:07.8`), copy references, and valid `source_id` citations.

### Module 5: A/B Experiment Analysis Agent
- **Responsibility:** Analyze completed A/B comparisons (`ab_tests.sqlite` with `reported_on <= as_of`, pooling multi-delivery arms deterministically in Python) and design proposed future A/B experiments (`arms`, `varied`, `held_fixed`, `decision_rule`, plus deterministic `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` when specified).
- **Input Schema:** `ExperimentAnalysisInput(ab_test_rows, delivery_metrics_by_id, parsed_directives, unallocated_after_rollout_usd, request_context)`.
- **Output Schema:** `list[ComparisonItem]` (validated `"analyzed"` and/or `"proposed"` objects matching `dataset/output_json.md`) + `evidence_refs`.
- **Tools Required:** Deterministic A/B arm pooler + test cost/deadline calculator (`Python`) + Gemini structured synthesis (`response_schema`).
- **LLM Needed:** **Yes — Conditional** (triggered only when `ab_test_rows` is non-empty or `parsed_directives.requires_ab_analysis` / `requires_test_proposal` is true; all numeric arm totals, rates, test costs, and `fits_budget`/`fits_deadline` booleans are computed deterministically in Python).
- **Error Handling:** Reject any LLM claim that attributes a multi-variable change (`len(varied) > 1` or confounded elements) to a single element; verify arm totals match pooled Python math.
- **Evaluation Method:** Regression checks against `case_01`, `case_30`, `case_32`, `case_33`, `case_34`, `case_636`, `case_637`, plus multi-delivery pooling unit tests on the 14 three-delivery comparisons.

### Module 6: Evidence Confidence Engine
- **Responsibility:** Assess each `(ad_id, scope_id)` candidate's reporting status (`confirmed`, `pending`, `unavailable`, `partial_window`, `projected`), enforce sample-size / minimum-outcome directives from the request, check `measurement_definition` flags (e.g., provisional/duplicate warnings or signed review replacements), and assess secondary guardrail sensitivity (e.g., `+1` failure margin).
- **Input Schema:** `RetrievedCaseEvidence` + `ParsedRequestDirectives`.
- **Output Schema:** `ConfidenceAssessmentReport` (per-`(ad_id, scope_id)` `CandidateMetricsAndStatus`, `primary_status`, `secondary_status`, `meets_limit`, `is_fundable`, `blocking_reasons`, `sensitivity_metrics`).
- **Tools Required:** Pure Python deterministic metrics & confidence evaluator (`pandas` / `numpy` / stdlib).
- **LLM Needed:** **No** (100% deterministic; `[Proposed Design Decision]` uses only explicit dataset statuses, `settles_on`, `denominator > 0`, and request-stated thresholds—never invented arbitrary confidence cutoffs).
- **Error Handling:** If `qualifying_outcomes == 0` under `cost_per_outcome`, set `primary.value = None`, `primary.status = "unavailable"`; if `settles_on IS NOT NULL`, set `value = None`, `status = "pending"`, `meets_limit = None`, and `is_fundable = False`.
- **Evaluation Method:** Unit tests covering zero outcomes, pending outcomes/secondary, `<=` vs `>=` boundary equality (`case_25`: `94.0% >= 94.0%`), and `net_value` modes 1–3.

### Module 7: Budget Optimization Engine
- **Responsibility:** Solve constrained rollout allocation across `is_fundable` `(ad_id, scope_id)` pairs using `scipy.optimize.milp` / deterministic greedy-LP solver, respecting `scope.eligible == 1`, `ad_limits.max_spend_usd`, `remaining_capacity`, `scope.max_spend_usd` (including multi-ad-per-scope spillover), `budget_usd`, and mutually exclusive reservation alternatives (`net_value` Mode 3), leaving unsupported dollars in `unallocated_budget_usd`.
- **Input Schema:** `OptimizationInput(budget_usd, objective, candidate_assessments, parsed_directives)`.
- **Output Schema:** `OptimizationResult` (`allocations: list[AllocationItem]`, `unallocated_budget_usd: float`, `what_if_scenarios: dict`, `solver_audit_notes: list[str]`).
- **Tools Required:** `scipy.optimize.milp` / deterministic constrained allocator + deterministic What-If sensitivity calculator.
- **LLM Needed:** **No** (100% deterministic Python optimization).
- **Error Handling:** If no candidates pass `is_fundable` or all positive `net_value` checks fail, return `allocations = []` and `unallocated_budget_usd = budget_usd`. Verify `sum(allocations) + unallocated_budget_usd == budget_usd` to `1e-9` tolerance.
- **Evaluation Method:** Exact regression match against all 37 `sample_output.csv` allocations (including `case_16` and `case_26` multi-ad spillover, `case_34` zero budget, and `case_12`/`case_27` `net_value`).

### Module 8: Risk and Constraint Validation Engine
- **Responsibility:** Act as the final deterministic gatekeeper before CSV serialization. Validates Pydantic schema compliance, `output.csv` formatting rules (`0` vs `null`, compact JSON), budget conservation, eligibility, scope/ad caps, `as_of` cutoff compliance, secondary operator compliance, and existence of every `evidence_refs_json.source_id` in retrieved records.
- **Input Schema:** `CaseOutputPlan` + `RetrievedCaseEvidence` + `OptimizationResult`.
- **Output Schema:** `ValidationVerdict(passed: bool, errors: list[str], warnings: list[str])`.
- **Tools Required:** Pydantic v2 validators + Python invariant checker.
- **LLM Needed:** **No** (100% deterministic).
- **Error Handling:** On failure, triggers at most **1 bounded repair pass** to the Decision Explanation Engine with explicit error diagnostics; if repair still fails on any deterministic field, overrides deterministic fields (`allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`) directly from verified Python outputs and logs a warning.
- **Evaluation Method:** Adversarial unit tests injecting post-`as_of` citations, budget overflows, ineligible scopes, and pending-ad allocations to confirm 100% rejection.

### Module 9: Decision Explanation Engine
- **Responsibility:** Synthesize the final human-readable `rationale`, `evidence_refs_json`, and final `CaseOutputPlan` assembly from deterministic metrics, optimization allocations, what-if counterfactuals, creative findings, and comparison results—without altering any numeric calculation.
- **Input Schema:** `ExplanationInput(request, brief, confidence_report, optimization_result, what_if_scenarios, creative_output, comparisons_output)`.
- **Output Schema:** `CaseOutputPlan` (complete 8-column Pydantic model ready for `output.csv`).
- **Tools Required:** Gemini structured JSON output (`response_schema`) + deterministic fallback assembler.
- **LLM Needed:** **Yes** (natural-language synthesis grounded strictly in supplied evidence IDs and pre-computed numbers).
- **Error Handling:** Enforces strict grounding prompt ("use only supplied `source_id`s and numbers"); if Gemini fails or produces ungrounded citations after 1 retry, falls back to deterministic template assembly for `evidence_refs_json` and `rationale`.
- **Evaluation Method:** Citation integrity check (`source_id` ∈ retrieved records) and faithfulness check against `decision_metrics_json` and `sample_output.csv` rationales.

### Module 10: Evaluation Framework (`code/evaluation/`)
- **Responsibility:** Run automated unit/integration tests (`pytest`), calibrate against the 37 worked samples (`sample_output.csv`), audit all 500 scored cases across Evidence, Reasoning, and Decision dimensions, emit one verdict per `case_id` in `code/evaluation/evaluation.md`, and emit the final full-run token/cost report in `code/evaluation/usage_report.md`.
- **Input Schema:** `output.csv`, `dataset/marketing_requests.csv`, `dataset/sample_output.csv`, SQLite DBs, LangGraph per-case execution traces, and LLM token telemetry logs.
- **Output Schema:** `code/evaluation/evaluation.md`, `code/evaluation/usage_report.md`, and scored trace logs.
- **Tools Required:** `pytest`, deterministic Python auditor, optional Gemini reasoning-judge for qualitative `rationale`/`creative_recommendations` checks.
- **LLM Needed:** **Optional / Selective** (all Evidence and Decision checks + metric math are deterministic Python; Gemini judge used optionally to audit qualitative reasoning quality on complex cases, logged separately from the inference run).
- **Error Handling:** Flag missing `case_id`s, invalid JSON, or missing telemetry immediately as `FAIL`; never patch `output.csv` during evaluation.
- **Evaluation Method:** Self-tested against intentionally corrupted synthetic copies of `sample_output.csv` during `pytest` development (without modifying `dataset/sample_output.csv`).

---

## 3. Innovation Features & Implementation Priorities

| Priority | Innovation Feature | Architecture Mapping |
| --- | --- | --- |
| **P0** | **Evidence-Gated Decision Engine & Confidence Assessment** | Modules 3, 6, 8: SQL `ROW_NUMBER()` cutoff gating, `settles_on` pending blocks, `effective_on` limit gating, `measurement_definition` inspection, `0` vs `null` semantics. |
| **P0** | **Intelligent Budget Allocation** | Module 7: Constrained `scipy.optimize.milp` / greedy-LP allocation across `(ad_id, scope_id)` respecting spillover caps and full-budget reservation modes. |
| **P1** | **Multimodal Creative Intelligence** | Module 4: Cached Gemini Vision catalog over all 80 unique `media_path`s (images, carousels, videos) joined to `video_segment_metrics`. |
| **P1** | **Autonomous Experiment Design & What-If Simulator** | Modules 5, 7: Multi-delivery A/B arm pooling, isolation verification, budget/deadline feasibility (`fits_budget`, `fits_deadline`), deterministic sensitivity math. |
| **P1** | **Decision Audit Trail & Evaluation Suite** | Modules 8, 9, 10: `evidence_refs_json` grounding, LangGraph trace export, `evaluation.md` + `usage_report.md`. |
| **P2** | **Optional FastAPI Demo Interface** | Optional thin FastAPI wrapper (`code/api.py`) exposing `/plan/{case_id}` over the compiled LangGraph app for interactive demonstration without altering `python3 code/main.py` CLI behavior. |

---

## 4. Risks, Computational Costs, and Trade-Offs

1. **LLM Token Cost vs. Accuracy (`500` Scored Requests):**
   - *Trade-off:* Sending full SQL tables or raw `.mp4` videos per request would incur prohibitive token cost and latency.
   - *Mitigation `[Proposed Design Decision]`*: Pre-aggregate compact evidence summaries in Python (`~1k–2.5k` tokens/request), cache multimodal video/image analyses once per `media_path` (`80` unique assets, `23.42 MB` total), skip LLM creative/experiment nodes when not triggered, use Gemini Flash for structured extraction (`Node 1` / `Node 4` / `Node 6`), and reserve Gemini Pro only if complex multimodal/creative synthesis requires it.
2. **Determinism vs. Natural-Language Flexibility:**
   - *Trade-off:* Relying on an LLM to rank ads or subtract budgets risks arithmetic errors and nondeterministic outputs.
   - *Mitigation:* 100% of numerical metrics, temporal filtering, and budget allocations are deterministic Python/SciPy (`temperature=0` on Gemini calls), guaranteeing reproducible `allocations_json` and `decision_metrics_json` across runs.
3. **Question-Embedded Business Rules:**
   - *Risk:* Unusual constraints in `question` prose (e.g., minimum outcome thresholds, specific reference deliveries, or per-ad signed values) could be missed by rigid regex alone.
   - *Mitigation:* Combine deterministic regex extractors with `Request Understanding Agent` (Gemini structured output) and cross-verify against `sample_marketing_requests.csv` patterns before scoring.
4. **Unresolved Technical Questions (To Verify in Stage 2):**
   - Exact directory/format expected for "scored agent traces" inside `code.zip` (to verify via Orchestrate MCP / challenge page).
   - Whether `video_segment_metrics` or `ad_limits` has any edge cases across the remaining 463 non-sample scored requests not yet individually audited (e.g., `question`-specified delivery references like `delivery_1963` in `case_46` or `"unproven option"` phrasing in `case_43`).
   - Exact model pricing table to hardcode/configure for `evaluation/usage_report.md` based on the final Gemini model IDs selected in Stage 2.
