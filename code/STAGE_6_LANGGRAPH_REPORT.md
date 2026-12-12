# Stage 6 Report — LangGraph Orchestration (`code/graph/`)

**Date:** 2026-12-13  
**Command Verified:** `python -m pytest code/tests -v` (in a clean `venv` installed from `code/requirements.txt`)  
**Result:** **77 collected, 77 passed, 0 failed, 0 skipped** (`43.95s` in fresh `venv`; `34.45s` / `27.44s` in repo Python)  
**LangGraph Package Verified:** `langgraph>=1.0.0` active in `code/requirements.txt` (`1.3.3` installed cleanly in fresh `venv`)  
**Stage 7 / Final `output.csv` Status:** Deferred (not implemented yet, as instructed)

---

## 1. Architecture & Workflow Diagram

Stage 6 wires all previously built deterministic (`tools/`), RAG (`rag/`), Redis (`cache/`), and Gemini AI (`llm/`) modules into a single compiled LangGraph `StateGraph` (`GrowthOrbitOrchestrator` in `code/graph/workflow.py`) without rebuilding underlying business logic.

```mermaid
flowchart TD
    START([START]) --> N1[request_parser_node]
    N1 -->|parsed_request == None| N9[final_result_node]
    N1 -->|valid request| N2[structured_evidence_node]
    N2 -->|missing brief / DB error / 0 scopes| N9
    N2 -->|evidence ready| N3[rag_retrieval_node]
    N3 --> N4[confidence_assessment_node]
    N4 --> N5[creative_analysis_node]
    N5 --> N6[budget_optimization_node]
    N6 --> N7[risk_validation_node]
    N7 -->|passed == True| N8[explanation_node]
    N7 -->|passed == False & validation_retries <= max_validation_retries| N6
    N7 -->|passed == False & retries exhausted| N9
    N8 --> N9
    N9 --> END([END])
```

---

## 2. Typed State Schema (`code/graph/state.py`)

`GrowthOrbitGraphState(TypedDict, total=False)` paired with `create_initial_state(request, max_validation_retries=1)`:

| Field | Type | Purpose |
| --- | --- | --- |
| `request` | `dict[str, Any] \| MarketingRequestRecord` | Raw request row or pre-parsed request object. |
| `parsed_request` | `MarketingRequestRecord \| None` | Validated request with extracted `ParsedDirectives`. |
| `campaign_brief` | `CampaignBriefRecord \| None` | Parsed campaign Markdown brief. |
| `structured_evidence` | `RetrievedCaseEvidence \| None` | Cutoff-filtered SQLite evidence bundle + `EvidenceRegistry`. |
| `rag_evidence` | `RetrievalResult \| None` | Advisory pre-cutoff ChromaDB matches. |
| `confidence_results` | `ConfidenceAssessmentReport \| None` | Deterministic candidate metrics, statuses, and `is_fundable` flags. |
| `creative_analysis` | `CreativeIntelligenceOutput \| None` | Cached/Gemini creative descriptors, video segment insights, and validated recommendations. |
| `optimization_result` | `OptimizationResult \| None` | Deterministic SciPy/MILP allocation and unallocated budget. |
| `validation_result` | `ValidationResult \| None` | Deterministic verdict from `RiskAndConstraintValidator`. |
| `explanation` | `CampaignReasoningOutput \| None` | Grounded advisory explanation separating deterministic `measured_facts` from projections. |
| `assembled_plan` | `CaseOutputPlan \| None` | Verified `CaseOutputPlan` model before serialization. |
| `final_result` | `dict[str, Any] \| None` | JSON-compatible `CaseOutputPlan` dictionary emitted at `END`. |
| `errors` | `list[str]` | Explicit request, evidence, or validator failure messages. |
| `execution_metadata` | `dict[str, Any]` | Tracks `status`, `node_history`, `node_statuses`, `validation_retries`, `max_validation_retries`, `excluded_post_cutoff_ids`, `redis_available`, `gemini_used_fallback`, and `warnings`. |

---

## 3. Nine Workflow Node Responsibilities

1. **`request_parser_node`**: Validates raw request fields, types, ISO dates (`as_of`, `decision_deadline`), `budget_usd >= 0`, and extracts `ParsedDirectives` via `RequestParser.extract_directives()`. Records `INVALID_REQUEST` on error.
2. **`structured_evidence_node`**: Checks optional Redis health, loads `CampaignBriefRecord` via `GrowthOrbitCacheService.get_or_load_brief()` / `BriefRetriever`, retrieves cutoff-filtered SQLite records via `EvidenceRetriever.retrieve_case_evidence()`, records `excluded_post_cutoff_ids`, and verifies non-empty `scopes`.
3. **`rag_retrieval_node`**: Queries ChromaDB via `GrowthOrbitCacheService.get_or_retrieve_rag()` (reusing cached query embeddings and enforcing `as_of` filtering). Never used for numeric metrics or eligibility; degrades safely to warning-only `None` if unavailable.
4. **`confidence_assessment_node`**: Invokes deterministic `EvidenceConfidenceEngine.assess()` to evaluate confirmed, pending, unavailable, projected, and blocked candidates.
5. **`creative_analysis_node`**: Invokes `CreativeIntelligenceAnalyzer.analyze_case_creatives()` with Redis creative descriptor caching and deterministic copy/CTA + `video_segment_metrics` fallback on Gemini failure.
6. **`budget_optimization_node`**: Invokes deterministic `BudgetOptimizationEngine.optimize()`. Never receives Gemini decisions.
7. **`risk_validation_node`**: Builds a draft `CaseOutputPlan` preserving exact optimizer allocations and pre-cutoff creative/metric items (`_assemble_draft_plan`) and invokes `RiskAndConstraintValidator.validate_plan()`.
8. **`explanation_node`**: Invokes `CampaignReasoner.explain_and_assemble()`, which keeps `measured_facts` deterministic, validates every narrative metric/entity/evidence claim against the `as_of` cutoff, locks `allocations_json`, `unallocated_budget_usd`, and `decision_metrics_json` (double-checked in `explanation_node`), and falls back cleanly on rejected/failed Gemini output.
9. **`final_result_node`**: Emits `CaseOutputPlan.model_dump(mode="json")` into `final_result`. When invalid requests, missing evidence, or exhausted validator rejections occur, emits a schema-valid zero-allocation fallback (`allocations_json=[]`, full `unallocated_budget_usd`) preserving any available deterministic `decision_metrics_json`.

---

## 4. Conditional Routing, Retry Behavior & Fallback Guarantees

- **Invalid Request (`_route_after_request_parser`)**: Routes directly from `request_parser_node` to `final_result_node` (`status="invalid_request"`).
- **Missing Evidence (`_route_after_structured_evidence`)**: Routes directly from `structured_evidence_node` to `final_result_node` (`status="missing_evidence"`) when the brief, DB, or `case_scopes` are missing.
- **Validation Retries (`_route_after_risk_validation`)**:
  - `verdict.passed == True` -> proceeds to `explanation_node`.
  - `verdict.passed == False` -> `risk_validation_node` increments `validation_retries`. While `validation_retries <= max_validation_retries` (default `1`), routes back to `budget_optimization_node`; once exhausted (`validation_retries > max_validation_retries`), sets `status="validation_failed"`, logs `VALIDATION_ERROR`s into `errors`, and routes to `final_result_node` for safe zero-allocation output. `run_case()` also configures LangGraph `recursion_limit`.
- **Gemini & Redis Fallbacks**: Missing/failing Redis (`_FailingRedisClient` or disabled Redis) falls back cleanly to live `BriefRetriever`, `EmbeddingManager`, `ChromaVectorStore`, and live media inspection (`redis_available=False`). Failing/unconfigured or ungrounded Gemini falls back cleanly to deterministic creative copy/segment recommendations and deterministic rationales (`gemini_used_fallback=True`).

---

## 5. Financial Safety Boundaries

- `BudgetOptimizationEngine` and `EvidenceConfidenceEngine` execute deterministically without LLM or RAG inputs.
- `RiskAndConstraintValidator.validate_plan()` / `validate_or_fallback()` cannot be bypassed; invalid allocations are rejected and bounded retries prevent loops.
- `explanation_node` verifies that `allocations_json`, `unallocated_budget_usd`, and `decision_metrics_json` returned from `CampaignReasoner` match the verified deterministic optimizer/confidence baseline (`Rejected attempted override` safeguard).
- Post-`as_of` IDs (`excluded_post_cutoff_ids`) are excluded at SQLite/RAG retrieval and rejected by both `CampaignReasoner` and `RiskAndConstraintValidator`.
- Final allocations and validator outcomes are never cached in Redis.

---

## 6. Installation & Execution Instructions

From the repository root (`/Users/adiii/HackerRank Orchestrate/hackerrank-orchestrate-december26`):

```bash
pip install -r code/requirements.txt
cp .env.example .env   # Optional: set GEMINI_API_KEY and optional REDIS_URL
python -m pytest code/tests -v
```

Running the compiled LangGraph workflow programmatically for a single request:

```python
import sys
sys.path.insert(0, "code")

from graph import GrowthOrbitOrchestrator
from tools import RequestParser

req = RequestParser.load_request_map("dataset/sample_marketing_requests.csv")["case_01"]
orchestrator = GrowthOrbitOrchestrator(dataset_dir="dataset", repo_root=".")
final_state = orchestrator.run_case(req)
print(final_state["execution_metadata"]["status"], final_state["final_result"])
```

---

## 7. Test Coverage & Actual Results (`code/tests/test_langgraph_workflow.py`)

Verified via `python -m pytest code/tests -v` inside a clean virtual environment created with `python3 -m venv` and `pip install -r code/requirements.txt`:
- **Collected:** `77`
- **Passed:** `77` (`43.95s` in fresh `venv` with `pytest 9.2.0`; also verified `77 / 77` in `34.45s` / `27.44s` on host environment)
- **Failed:** `0`
- **Skipped:** `0`

Stage 6 tests (`6 / 6 passed` in `code/tests/test_langgraph_workflow.py`, using mocked `google.genai`, `fakeredis`, `_FailingRedisClient`, and real SQLite/ChromaDB):
1. `test_state_initialization_and_explicit_updates`
2. `test_end_to_end_langgraph_workflow_with_mocked_gemini_and_redis`
3. `test_invalid_request_and_missing_evidence_conditional_routing`
4. `test_gemini_failure_and_redis_unavailable_fallback`
5. `test_validator_rejection_retry_limits_and_recoverable_retry`
6. `test_prevents_gemini_allocation_overrides_and_preserves_as_of_cutoff`

---

## 8. Known Limitations

- **Mocked LLM & In-Memory Redis Tests:** Stage 6 tests mock Gemini API responses and use `fakeredis` / simulated failing Redis clients rather than live external API calls.
- **Intermittent Pre-Existing Chroma HNSW Recall Variance:** An unmodified Stage 4A test (`test_rag_temporal_safety_measurement_definitions_vs_as_of` in `code/tests/test_rag.py`) occasionally missed an incrementally upserted chunk under top-5 HNSW filtering in one earlier run (`task-1686`), though it passed (`77 / 77`) in the latest complete run.
- **Batch CLI Runner Deferred:** `code/main.py` and full 500-case `output.csv` batch execution are intentionally deferred to the next stage.
