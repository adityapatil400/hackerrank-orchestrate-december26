# Stage 2 Verification Report — GrowthOrbit AI Data Retrieval Foundation

**Date:** 2026-12-12  
**Command Verified:** `pytest code/tests -v`  
**Result:** **19 / 19 PASSED** (`1.46s`, 0 failures, 0 skipped)  
**Stage 3 Readiness:** **READY**

---

## 1. Existing Files Inspected

### Stage 2 Data Foundation (`code/tools/`)
- `code/tools/__init__.py` — Clean public exports via `tools.*`.
- `code/tools/database_manager.py` — Read-only SQLite URI (`?mode=ro`) + `PRAGMA query_only = ON`, parameterized queries, explicit `DatabaseError` handling across all 8 required databases.
- `code/tools/brief_retriever.py` — Loads, parses, and caches all 30 campaign Markdown briefs (`campaign_01`–`campaign_30`). Verified 0 briefs have missing title, about, primary metric, qualifying outcome, total budget, testing allowance, or decision deadline rule.
- `code/tools/request_parser.py` — Pandas + Pydantic v2 loader for `marketing_requests.csv` (500 rows) and `sample_marketing_requests.csv` (37 rows), preserving full `question` text and extracting deterministic directives (`question_ad_contributions`, `shared_cap`, `min_confirmed_outcomes`, `reference_delivery_ids`).
- `code/tools/evidence_retriever.py` — Cutoff-safe retrieval across all 8 SQLite DBs (`reported_on <= as_of`, `delivery_date <= as_of`, `effective_on <= as_of`), latest-snapshot deduplication, `\n`-delimited carousel splitting (verified 100% of files across all 221 `ads` rows exist on disk), peer benchmark retrieval, and `reference_delivery_ids` lookup.
- `code/tools/metric_calculator.py` — Deterministic computation for `cost_per_outcome`, `max_confirmed_outcomes`, all 3 `net_value` modes, secondary metric percentages (`<=` and `>=`), `pending`/`unavailable` statuses, and pooled multi-delivery A/B arm metrics.
- `code/tools/evidence_registry.py` — Tracks provenance (`source_db`, `source_table`, `source_id`, `reporting_date`, `effective_date`, `cutoff_date`, `cutoff_eligible`) for every retrieved or excluded record.

### Stage 2 Test Suite (`code/tests/`)
- `code/tests/__init__.py` & `code/tests/conftest.py`
- `code/tests/test_database_and_briefs.py` (7 tests)
- `code/tests/test_evidence_and_temporal.py` (7 tests)
- `code/tests/test_metric_calculator.py` (5 tests, including 270/270 exact metric check across `sample_output.csv` and a full 500-case smoke & temporal-invariant audit)

### Starter Placeholders Confirmed Untouched
- `code/main.py`, `code/evaluation/main.py`, `code/evaluation/evaluation.md`, `code/evaluation/usage_report.md` remain untouched; `dataset/` files remain unmodified; no `output.csv` was generated.

---

## 2. Test Results (`pytest code/tests -v`)

All 19 tests passed after final Stage 2 fixes:
- **Database & Briefs (`7 passed`):** Validated all 8 SQLite files, read-only write blocking on both single-DB `connect()` and coordinator `connect_attached()`, error handling on missing DB/unknown DB/bad SQL, parameterized queries, 30/30 brief parsing, 500 scored + 37 sample CSV loading, and regex directive extraction (`case_36`, `case_82`, `case_43`, `case_46`).
- **Evidence, Temporal Filtering, & Provenance (`7 passed`):** Verified `case_01` (`delivery_04` `pending` snapshot retained, `2026-06-08` excluded), `case_59` vs `case_145` signed review cutoff handling, `case_62` & `case_59` `ad_limits` `reported_on <= as_of AND effective_on <= as_of` gating, 8-image carousel + video segment resolution (`case_245`, `case_34`), `delivery_1963` reference retrieval (`case_46`), and multi-secondary-metric preservation (`case_429`).
- **Metric Calculations (`5 passed`):** Verified **270 / 270** `decision_metrics_json` values/statuses/limit checks across all **37** worked plans in `dataset/sample_output.csv`, zero-outcome `unavailable` and pending blocking, `<=` vs `>=` boundary equality, all 3 `net_value` modes (`case_36`, `case_59`), multi-delivery A/B arm pooling, and full **500-case** temporal/economics smoke check.

---

## 3. Bugs Found and Fixes Made During Verification

1. **Dropped Secondary Guardrail Metrics on Multi-Metric Cases (`evidence_retriever.py`):**
   - *Bug:* `evidence_retriever.py` previously stored only `if rec.metric == secondary_metric: secondary_by_delivery[rec.delivery_id] = rec`, discarding secondary metrics when a case had **two** distinct metrics in `secondary_reports.sqlite` (verified in **10 scored cases**, including `case_429` which requires checking both `first_attempt_assigned_test_link_share >= 94%` AND `live_mode_misrouting_rate == 0`).
   - *Fix:* Added `all_secondary_by_delivery: dict[str, list[SecondarySnapshotRecord]]` on `RetrievedCaseEvidence`, preserving every latest pre-cutoff metric snapshot per delivery symmetrically with `all_outcomes_by_delivery`.
2. **Coordinator Connection Read-Only Enforcement (`database_manager.py`):**
   - *Bug:* `DatabaseManager.connect_attached()` attached databases with `?mode=ro` but did not set `PRAGMA query_only = ON;` on the coordinator connection itself.
   - *Fix:* Added `conn.execute("PRAGMA query_only = ON;")` in `connect_attached()` and added a write-blocking assertion in `test_database_manager_read_only_blocks_writes`.
3. **Cross-Campaign Ad Catalog Safety (`evidence_retriever.py`):**
   - *Hardening:* Added fallback lookup ensuring any `ad_id` referenced by `deliveries` or `peer_deliveries` (including explicitly referenced deliveries) is loaded into `ads_by_id` and registered in `EvidenceRegistry` even if its `ads.campaign_id` differs.

---

## 4. Missing Functionality (Expected — Scheduled for Stage 3+)

The following modules from `code/architecture_plan.md` are intentionally not yet implemented (Stage 2 scope covered the data foundation only):
1. **Constrained Budget Optimizer & What-If Simulator** (`scipy.optimize.milp` / Mode A spillover & Mode B reservation selector + sensitivity checks).
2. **Multimodal Creative Intelligence** (cached Gemini Vision `media_catalog.json` + video segment/copy recommendation synthesis).
3. **Request Understanding & A/B Experiment Designer (LLM layer)** (parsing natural-language test cost/deadline terms and generating `"analyzed"`/`"proposed"` comparisons).
4. **Risk & Constraint Validation Engine (`validator.py`) & Decision Explanation Engine.**
5. **LangGraph Orchestration (`code/main.py`) & Evaluation Framework (`code/evaluation/main.py`).**

---

## 5. Remaining Unresolved Business Rules (For Stage 3 Implementation)

1. **Multi-Metric Secondary Rules in `question` (`case_76`, `case_189`, `case_209`, `case_349`, `case_358`, `case_380`, `case_382`, `case_389`, `case_429`, `case_431`):** Stage 2 now preserves all metrics in `all_secondary_by_delivery`; Stage 3's `EvidenceConfidenceEngine` and `RequestUnderstandingAgent` must enforce secondary-check pairs (e.g., `case_429` requiring zero `live_mode_misrouting_rate` alongside `first_attempt_assigned_test_link_share >= 94%`).
2. **Test Quote & Schedule Parsing (`ad_limits.reason` & `question`):** Cases such as `case_88` (`ad-limit_13` embedding setup fees, recipient capacity, delivery days, and review days) and `case_91` require Stage 3 parsing to populate `estimated_cost_usd`, `fits_budget`, and `fits_deadline`.
3. **Shared Multi-Ad Caps (`shared_cap`):** Extracted by `RequestParser` across 18 scored cases (e.g., `case_82`); must be enforced as `sum(x_{ad}) <= shared_cap.max_spend_usd` in Stage 3's `Budget Optimization Engine`.
4. **Question-Specific Qualitative Constraints & `measurement_definition` Caveats:** Directives like `case_55` (test only if settled count is zero) and provisional/duplicate caveats in `outcome_reports.measurement_definition` must be handled in Stage 3's confidence and reasoning nodes.
5. **Scored Agent Traces Format in `code.zip`:** Still pending verification against live Orchestrate MCP / challenge page prior to final packaging.

---

## 6. Stage 3 Readiness Verdict

**READY FOR STAGE 3.** All 19 unit, integration, temporal-leakage, provenance, and sample-regression tests pass (`0` failures), all 8 SQLite databases are strictly read-only, `dataset/` and `code/main.py` are untouched, and the verified data foundation accurately reproduces 270/270 worked metric records from `sample_output.csv`.
