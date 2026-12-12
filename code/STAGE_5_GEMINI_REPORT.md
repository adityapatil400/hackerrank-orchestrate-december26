# Stage 5 Report — Google Gemini AI Integration (`code/llm/`)

**Date:** 2026-12-12  
**Command Verified:** `pytest code/tests -v`  
**Result:** **71 / 71 PASSED** (`0` failures, `0` skipped)  
**LangGraph / Final `output.csv` Status:** Deferred to next stage (as instructed)

---

## 1. Architecture Overview

Stage 5 integrates the official Google Gen AI Python SDK (`google-genai==3.9.0`) as a strictly **advisory reasoning and multimodal perception layer** under `code/llm/`, leaving 100% of metric math, confidence eligibility gating, budget optimization (`optimizer.py`), and constraint validation (`validator.py`) deterministic in Python.

```text
Deterministic Python Layer                    Gemini Advisory Layer (code/llm/)
──────────────────────────                    ─────────────────────────────────
RequestParser + BriefRetriever
EvidenceRetriever (as_of cutoff)  ─────────▶  CreativeIntelligenceAnalyzer
EvidenceConfidenceEngine                      ├─ Redis creative cache (cache_service)
BudgetOptimizationEngine                      └─ Gemini Vision / copy analysis
        │                                                │
        ▼                                                ▼
Locked Allocations & Metrics ───────────────▶  CampaignReasoner
        │                                     ├─ RAG summary + requirements
        │                                     ├─ Measured facts vs projections
        │                                     └─ Grounded evidence_refs filtering
        ▼                                                │
RiskAndConstraintValidator.validate_or_fallback() ◀──────┘
```

---

## 2. Environment Variables & Dependencies

- **`code/requirements.txt`:** Enabled `google-genai>=1.0.0` (verified `3.9.0`) and `python-dotenv>=1.0.0` alongside existing Stage 2–4B packages; LangGraph (`langgraph>=0.2.0`) remains commented out for Stage 6.
- **`.env.example` (repository root):** Provides placeholder configuration without secrets:
  - `GEMINI_API_KEY` (or `GOOGLE_API_KEY` fallback) loaded securely via `python-dotenv` from `.env` / `code/.env` or process environment (`override=False`), never hardcoded or printed.
  - Optional Redis variables (`REDIS_URL`, `REDIS_HOST`, `REDIS_PORT`, `REDIS_DB`).
- **`.gitignore` (repository root):** Excludes `.env`, `.env.*` (keeping `.env.example`), `__pycache__/`, `.pytest_cache/`, `log.txt`, and generated submission artifacts.

---

## 3. Implemented Modules (`code/llm/`)

1. **`code/llm/gemini_client.py` (`GeminiClient`, `GeminiConfig`, `GeminiUsageRecord`, `load_gemini_api_key`):**
   - Uses `from google import genai` and `google.genai.types` (`GenerateContentConfig`, `Part.from_bytes`, `HttpOptions(timeout=...)`).
   - Supports structured JSON output (`response_mime_type="application/json"`, `response_schema=...`, Pydantic `model_validate_json`, Markdown fence stripping) and multimodal media ingestion (`.jpg`, `.jpeg`, `.png`, `.webp`, `.mp4`, `.mov`, `.webm`).
   - Implements exponential backoff with jitter on retryable errors (`408`, `429`, `500`, `502`, `503`, `504`, `TimeoutError`, connection errors, and transient malformed JSON), fails fast on non-retryable client/auth errors (`400`, `401`, `403`, `404`), raises typed exceptions (`GeminiConfigurationError`, `GeminiTransientError`, `GeminiMalformedResponseError`, `GeminiClientError`), and records token/latency telemetry (`GeminiUsageRecord`).
2. **`code/llm/creative_intelligence.py` (`CreativeIntelligenceAnalyzer`, `CreativeIntelligenceOutput`, `VideoSegmentInsight`):**
   - Summarizes pre-`as_of` `video_segment_metrics` (`MM:SS-MM:SS`, retention %, CTA clicks per 100 starts) deterministically.
   - Resolves single images, `\n`-split carousels, and `.mp4` videos under `dataset/media/` and inspects them with Redis descriptor caching (`GrowthOrbitCacheService.get_creative_descriptor()` / `set_creative_descriptor()`).
   - Updated `CreativeDescriptorCacheModel` in `code/cache/cache_service.py` with backward-compatible optional fields (`creative_elements`, `messaging`, `audience_signals`, `potential_improvements`) and `media_path: str = ""` so text-only ads (such as `ad_12` in `case_01`) validate cleanly alongside image/video creatives.
   - Filters all generated `CreativeRecommendationItem` entries against `evidence.ads_by_id`, `evidence.registry.is_valid_citation()`, and `evidence.registry.excluded_ids()`, falling back cleanly to deterministic copy/CTA and `video_segment_metrics` recommendations if Gemini fails or is unconfigured.
3. **`code/llm/campaign_reasoner.py` (`CampaignReasoner`, `CampaignReasoningOutput`, `GroundedPlanAssemblyResult`):**
   - Interprets campaign directives and summarizes pre-cutoff RAG chunks (`summarize_rag_context(..., as_of=...)`) while separating `measured_facts` from `projections_and_assumptions`.
   - **Final Safety & Validation Improvements:**
     - **Deterministic-only `measured_facts`:** `CampaignReasoningOutput.measured_facts` is generated exclusively in deterministic Python (`_build_deterministic_facts_and_projections`) from verified `ConfidenceAssessmentReport` and `OptimizationResult` data.
     - **Metric-, Entity-, and Evidence-Scoped Validation (`_VerifiedFactCatalog`, `_SourceSupport`):** Replaces flat numeric presence checks with clause-level typed verification:
       - **Metric-level:** Distinguishes `allocation`, `unallocated_budget`, `spend`, `budget_or_cap`, `outcomes`, `primary_metric`, and `secondary_metric` (`secondary_limit` vs measured rate) so numbers cannot cross metrics (e.g., `$4` rate vs `$9` CPO).
       - **Entity-level:** Binds each claim to its local `ad_id` / `scope_id` / `(ad_id, scope_id)` pair (`ad_12@scope_110` vs `ad_13@scope_29`) so campaign budgets (`$180`) cannot be attributed to an individual ad, and another ad's outcomes or allocations cannot be misattributed. `_entity_metric_values()` validates an explicit `ad_id@scope_id` pair strictly against that pair (returning `set()` when missing rather than falling back to ad-level or scope-level aggregates), while preserving single-entity aggregates when only an `ad_id` or only a `scope_id` is supplied.
       - **Evidence-level (`_validate_evidence_refs`):** Requires valid pre-`as_of` supporting `evidence_refs` for measured entity claims, verifies `source_id` -> `detail` consistency against `_SourceSupport` (supported ads, scopes, deliveries, and numbers), and rejects post-`as_of` / fabricated citations or dates.
       - **Claim classification:** Rejects projections, forecasts, or unsettled `settles_on` references appearing inside `measured_facts`.
     - **Safe fallback & strict decision boundaries:** Rejects any unsupported Gemini narrative (`used_fallback=True`, explicit diagnostic warnings), substitutes deterministic fallback reasoning (`_build_deterministic_reasoning`), locks `allocations_json`, `unallocated_budget_usd`, and `decision_metrics_json` from Python, and passes final plans through `RiskAndConstraintValidator.validate_or_fallback()`.
4. **`code/llm/__init__.py`:** Clean public exports.

---

## 4. Test Coverage (`code/tests/test_gemini_integration.py`)

All Stage 5 tests use an injected mock `google.genai` client (`_FakeGenAISDKClient`) and `fakeredis`, requiring zero live API keys:
- `test_gemini_client_loads_key_from_dotenv_and_handles_missing_key`
- `test_gemini_client_retries_rate_limits_timeouts_and_non_retryable_errors`
- `test_gemini_client_malformed_response_retries_and_raises`
- `test_creative_intelligence_multimodal_redis_caching_and_fallback` (tests `case_01` `.mp4` video, `.jpg` peer image, text-only ad, `video-segment_02`, Redis cache hits avoiding duplicate Vision calls, dropping unknown/post-cutoff citations, and 503 fallback)
- `test_campaign_reasoner_strict_decision_boundaries_and_rag_summary` (verifies valid metric/entity/evidence association, defensive RAG `as_of` filtering, deterministic `measured_facts` replacement, ignored allocation override keys, and offline fallback)
- `test_campaign_reasoner_rejects_entity_metric_evidence_and_classification_mismatches` (10 adversarial cases verifying rejection + safe deterministic fallback for fabricated metrics, wrong ad ID with valid number, campaign budget attributed to an ad, correct number paired with wrong metric, missing `evidence_refs` for measured claims, `source_id` citing an unrelated ad/metric, post-cutoff IDs/dates and fabricated refs, projections in `measured_facts`, unsettled settlement claim on `ad_12 @ scope_29`, and ineligible scope claim in `case_02`)
- `test_entity_metric_values_enforces_strict_pair_isolation` (verifies exact `ad_12@scope_29` pair lookup returns `set()` when that pair lacks a metric even though `ad_12` and `scope_29` each have values in other placements, preserves single-entity aggregates, and triggers deterministic fallback on cross-placement leaks)

Full suite verification (`pytest code/tests -v`): **71 / 71 passed** across confidence engine (`9`), database & briefs (`7`), evidence & temporal (`6`), Gemini integration (`7`), metric calculator (`6`), optimizer (`12`), RAG (`6`), Redis cache (`6`), and validator (`12`).

---

## 5. Limitations & Guardrails

- **Live Gemini API Calls Not Executed:** All Stage 5 verification used mocked `google.genai` responses; live API execution requires configuring a real `GEMINI_API_KEY` in `.env` at runtime.
- **Unmodified Core Components:** Original `dataset/`, `confidence_engine.py`, `optimizer.py`, `validator.py`, and `main.py` remain untouched; LangGraph orchestration and `output.csv` generation await the next stage.
- **Inline Media Payload Limit:** `GeminiConfig.max_inline_media_bytes` defaults to `20 MiB` (`20 * 1024 * 1024` bytes) for `Part.from_bytes`; larger assets would require Files API upload if introduced later (current dataset assets total `23.42 MB` across all 80 unique paths).
