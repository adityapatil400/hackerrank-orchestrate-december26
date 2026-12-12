# GrowthOrbit AI — Data Retrieval Foundation (`code/tools/`)

Deterministic data-access, temporal-gating, provenance, and metric-calculation layer for HackerRank Orchestrate December 2026 (*Are the Campaigns Working?*).

---

## 1. Module Overview

| Module | Purpose |
| --- | --- |
| `code/tools/database_manager.py` | Read-only SQLite URI (`?mode=ro` + `PRAGMA query_only = ON`) manager with parameterized queries and explicit `DatabaseError` handling. |
| `code/tools/brief_retriever.py` | Parses and caches all 30 campaign Markdown briefs under `dataset/campaign_briefs/` keyed by `campaign_id`. |
| `code/tools/request_parser.py` | Loads and validates CSV requests via Pandas + Pydantic v2, preserving full `question` text and extracting deterministic directives (`question_ad_contributions`, `shared_cap`, `min_confirmed_outcomes`, `reference_delivery_ids`, routing hints). |
| `code/tools/evidence_retriever.py` | Retrieves case scopes, ads (`\n`-split carousel paths), deliveries, deduplicated outcome/secondary snapshots, active ad limits, A/B tests, video segment metrics, and peer benchmarks under strict `as_of` rules. |
| `code/tools/metric_calculator.py` | Deterministic calculations for `cost_per_outcome`, `max_confirmed_outcomes`, all three `net_value` modes, `secondary` metric rates (`<=` and `>=`), `pending`/`unavailable` statuses, and pooled multi-delivery A/B arm metrics. |
| `code/tools/evidence_registry.py` | Tracks per-record provenance (`source_db`, `source_table`, `source_id`, `reporting_date`, `effective_date`, `cutoff_date`, `cutoff_eligible`) for citation validation and leakage auditing. |

---

## 2. Temporal & Deduplication Guarantees

1. **Delivery cutoff:** `delivery_report.delivery_date <= as_of`.
2. **Outcome & secondary snapshots:** `reported_on <= as_of`, taking the **latest** `(reported_on DESC, report_id DESC)` snapshot per `(delivery_id, event)` or `(delivery_id, metric)`. Post-`as_of` settled rows (e.g., `case_01` `delivery_04` `2026-06-08`) and post-`as_of` signed reviews (e.g., `case_59`, `case_282`) are excluded and logged in `EvidenceRegistry` with `cutoff_eligible=False`.
3. **Ad limits:** `reported_on <= as_of AND effective_on <= as_of`, taking the latest `(effective_on DESC, reported_on DESC, limit_id DESC)` per `(scope_id, ad_id)`. Future-effective notices (e.g., `case_62`) and unapproved next-cycle finance revisions (`case_59`, `case_145`) are excluded.
4. **A/B tests & video segments:** `reported_on <= as_of`.

---

## 3. Running Tests

From the repository root:

```bash
pytest code/tests -v
```

---

## 4. Documented Unresolved Business Rules (To Address in Stage 3+)

1. **Test price/deadline extraction (`comparisons_json`):** Many requests state A/B test setup fees, per-arm budgets, recipient capacities, and delivery+review days inside `ad_limits.reason` (e.g., `case_88` `ad-limit_13`) or `question` prose (`case_91`, `case_636`, `case_637`). Stage 3's `Request Understanding Agent` + `A/B Experiment Analysis Agent` will parse and validate these test feasibility schedules.
2. **Shared multi-ad cap enforcement:** `RequestParser` already extracts `shared_cap` directives (e.g., `case_82`: `ad_135` + `ad_136` capped at `$110`). Stage 3's `Budget Optimization Engine` must enforce `sum_{a in shared_cap.ad_ids} x_a <= shared_cap.max_spend_usd`.
3. **Question-level conditional rules & measurement caveats:** Directives such as *"Recommend a follow-up creative test for ad_46 only if the current cohort has a settled count of zero"* (`case_55`) or `"Provisional browser-session completions..."` in `outcome_reports.measurement_definition` are preserved by the data layer for Stage 3's `Evidence Confidence Engine` and reasoning nodes.
4. **Constrained Optimization & LangGraph Orchestration:** Not implemented yet per Stage 2 scope; will be built on top of this validated foundation in Stage 3.
