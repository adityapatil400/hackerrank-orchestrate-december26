# Stage 4B Report — Optional Redis Caching Layer (`code/cache/`)

**Date:** 2026-12-12  
**Command Verified:** `pytest code/tests -v`  
**Result:** **64 / 64 PASSED** (`18.49s`, `0` failures, `0` skipped)  
**Stage 5 (Gemini & LangGraph Integration) Readiness:** **READY**

---

## 1. Architecture & Embedding-to-RAG Integration

The Redis caching layer (`code/cache/`) is strictly **optional and non-authoritative**—SQLite, ChromaDB, Campaign Briefs, and deterministic Python remain the sole source of truth:

1. **`code/cache/redis_manager.py` (`RedisManager`, `RedisConfig`, `MAX_TTL_SECONDS`):**
   - Connects via `REDIS_URL` or `(host, port, db, password)` with `decode_responses=True` and bounded socket timeouts (`1.5s`), or accepts an injected client (`fakeredis.FakeRedis`).
   - Implements `health_check()` (`ping()`), validated JSON deserialization (`get_json(..., model_cls=...)` catching `JSONDecodeError`, non-finite `NaN`/`Infinity` constants, and Pydantic `ValidationError`), `set_json(..., ttl_seconds=...)` via `client.set(key, encoded, ex=ttl)` with `allow_nan=False`, `delete()`, and `ttl()`.
   - Rejects non-positive and unbounded TTLs (`ttl <= 0` or `ttl > MAX_TTL_SECONDS` raises `ValueError`, where `MAX_TTL_SECONDS = 604800` / 7 days; `RedisConfig.default_ttl_seconds` validates `0 < ttl <= 604800`).
   - Degrades gracefully (`return None` / `False`) on connection errors or when `enabled=False`.
2. **`code/cache/cache_keys.py` (`CacheKeyBuilder`):**
   - Generates versioned, collision-resistant SHA-256 keys under `growthorbit:v1`.
   - Enforces context isolation across `campaign_id`, `as_of`, normalized query text, `top_k`, `include_global_guidelines`, `source_type`, `embedding_model`, `index_version`, `case_id`, `media_path`, and `prompt_version`/`parser_version`.
3. **`code/rag/retriever.py` (`CampaignKnowledgeRetriever.retrieve()`):**
   - Accepts an optional `query_embedding: list[float] | None = None` so callers can pass a precomputed/cached normalized query vector without altering ChromaDB `where` filters (`campaign_id`, `source_type`, `as_of` / `reported_on_int`) or cosine ranking.
4. **`code/cache/cache_service.py` (`GrowthOrbitCacheService`, `CachePolicyTTL`):**
   - Wraps five bounded cache workflows with Pydantic validation on deserialization and `hits` / `misses` / `fallbacks` telemetry:
     - **`get_or_retrieve_rag()` (connected to `get_or_embed_query()`):** On a RAG result cache miss (e.g., first query or new `as_of`/`campaign_id`/`top_k` filter combination) with a non-empty vector index (`vector_store.count() > 0`), resolves the normalized query embedding via `get_or_embed_query(retriever.embedder, query)` and passes `query_embedding` into `retriever.retrieve(...)`. Repeated queries across different `campaign_id` or `as_of` filters reuse the cached embedding without invoking `EmbeddingManager.embed_query()` again. Incomplete/empty-index results (`total_indexed_chunks == 0`, blank query, `top_k <= 0`, or `matches == []`) are never cached, and cached `RetrievalResult` reads verify matching `campaign_id`, `as_of`, and non-empty `matches`.
     - `get_or_embed_query()` (`EmbeddingCacheModel` validates non-empty `model_name` and finite non-empty `vector`; never caches empty vectors),
     - `get_or_load_brief()`,
     - `get_creative_descriptor()` / `set_creative_descriptor()` (`CreativeDescriptorCacheModel` validates non-empty `ad_id`, `media_path`, `model_name`, `prompt_version`, `visual_summary`),
     - `get_or_parse_directives()` (`ParsedDirectives`).
5. **`code/cache/__init__.py`:** Public exports (`MAX_TTL_SECONDS`, `CacheKeyBuilder`, `CachePolicyTTL`, `CacheTelemetry`, `CreativeDescriptorCacheModel`, `EmbeddingCacheModel`, `GrowthOrbitCacheService`, `RedisConfig`, `RedisManager`).

---

## 2. Final Integration Audit Summary

| Audit Check | Status | Verification Details |
| --- | --- | --- |
| Embedding cache wired to RAG retrieval | **PASS** | `get_or_retrieve_rag()` calls `get_or_embed_query()` on RAG miss and passes `query_embedding` to `CampaignKnowledgeRetriever.retrieve()`, preserving `as_of`, `campaign_id`, `source_type`, `include_global_guidelines`, and ChromaDB ranking. |
| Redis failures never stop app | **PASS** | `_FailingRedisClient` tests confirm `get_json`, `set_json`, `health_check`, `get_or_retrieve_rag`, `get_or_embed_query`, and `get_or_load_brief` fall back cleanly to live ChromaDB / `EmbeddingManager` / `BriefRetriever` while tracking `telemetry.fallbacks`. |
| Cache keys include full context | **PASS** | `rag_retrieval_key` scopes `campaign_id`, `as_of`, normalized query, `top_k`, `include_global_guidelines`, `source_type`, `embedding_model`, `index_version`; `embedding_key` scopes stripped text, `model_name`, `normalization_version`; verified collision-free across `as_of` and `campaign_id`. |
| Invalid Pydantic / JSON data rejected | **PASS** | `RedisManager.get_json()` catches `JSONDecodeError`, non-finite `NaN`/`Infinity` constants, and Pydantic `ValidationError`; `get_or_retrieve_rag()` also rejects mismatched `campaign_id`/`as_of` or empty `matches`. |
| TTL always bounded and positive | **PASS** | `0 < ttl <= 604800` enforced on `RedisConfig`, every field in `CachePolicyTTL`, and `RedisManager.set_json()`. |
| Incomplete results & final allocations never cached | **PASS** | Empty `RetrievalResult.matches`, zero-chunk stores, blank queries, and empty embeddings are skipped on write; `GrowthOrbitCacheService` exposes no optimizer/allocation/validator caching paths. |

---

## 3. Configurable TTL Policy (`CachePolicyTTL`)

| Cache Category | Default TTL | Bounds | Rationale |
| --- | --- | --- | --- |
| `rag_ttl_seconds` | `1800` (30 min) | `1..604800` | Short-lived semantic retrieval window scoped by `as_of`. |
| `request_parse_ttl_seconds` | `3600` (1 hr) | `1..604800` | Safe directive cache scoped by `case_id` and `as_of`. |
| `brief_ttl_seconds` | `21600` (6 hr) | `1..604800` | Static campaign brief text per `campaign_id`. |
| `embedding_ttl_seconds` | `86400` (24 hr) | `1..604800` | Deterministic vector outputs for a pinned embedding model. |
| `creative_ttl_seconds` | `86400` (24 hr) | `1..604800` | Multimodal image/video descriptors pinned to `media_path`, `model_name`, and `prompt_version`. |

---

## 4. Test Results (`pytest code/tests -v`)

All **64 / 64** tests passed in `18.49s`:
- **`code/tests/test_redis_cache.py` (6 passed, using `fakeredis` & simulated failing client):**
  - `test_redis_manager_set_get_miss_invalid_json_and_ttl_expiry`
  - `test_redis_manager_connection_failure_and_disabled_fallback`
  - `test_cache_key_uniqueness_campaign_isolation_and_as_of_isolation`
  - `test_cache_service_use_cases_and_graceful_fallback`
  - `test_rag_retrieval_reuses_cached_query_embedding_and_preserves_filters` (proves repeated RAG retrieval across distinct `as_of` and `campaign_id` filters reuses cached query embedding with `embed_query` called only once, preserves metadata filters & exact ChromaDB cosine ranking, and falls back gracefully on Redis failure)
  - `test_audit_ttl_bounds_invalid_pydantic_incomplete_results_and_no_allocation_cache`
- Plus all 6 Stage 4A RAG tests, 12 Stage 3C validator tests, 12 Stage 3B optimizer tests, 9 Stage 3A confidence tests, and 19 Stage 2 data-layer tests (`dataset`, `optimizer`, `validator`, and `main.py` unmodified; Gemini & LangGraph deferred to Stage 5).

---

## 5. Readiness for Gemini & LangGraph Integration

**READY FOR STAGE 5 (Gemini Multimodal Creative Intelligence & LangGraph Orchestration).** `GrowthOrbitCacheService.get_creative_descriptor()` / `set_creative_descriptor()` and `get_or_retrieve_rag()` (now backed by `get_or_embed_query()`) are ready to plug directly into the Gemini Vision asset analyzer and LangGraph nodes while safely falling back whenever Redis is absent.
