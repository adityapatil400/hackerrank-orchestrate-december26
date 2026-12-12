# Documentation Analysis — HackerRank Orchestrate December 2026 ("Are the Campaigns Working?")

## 1. Challenge Overview

**Challenge:** HackerRank Orchestrate — December 2026: *Are the Campaigns Working?*  
**Core Task:** Build an AI agent (and an accompanying end-to-end evaluator) that acts on behalf of a marketing agency on budget review day across **30 client campaigns** (`dataset/campaign_briefs/`) and **500 scored requests** (`dataset/marketing_requests.csv`).

For each client request, the agent must decide:
- Which ad variants (`ad_id` / `ad_variant_id`) to fund,
- Which eligible scopes (`scope_id`: market, audience, placement, platform, channel, device, OS, language, age band) to run them in,
- How much budget in USD to allocate (`allocation_usd`), leaving unsupported spending in `unallocated_budget_usd`,
- Whether to recommend creative edits or new creative briefs (`creative_recommendations_json`), and
- How to interpret completed A/B comparisons or propose future A/B tests (`comparisons_json`), grounded in evidence available at the request's `as_of` cutoff date.

---

## 2. Problem Statement Explanation

### What Problem Are We Solving?
Marketing teams run multiple ad variants across different markets, audiences, and placements. Raw top-of-funnel metrics (impressions, clicks) can be misleading when downstream qualifying outcomes (e.g., fulfilled orders, confirmed downloads, retained purchases) or secondary guardrail metrics (e.g., 7-day uninstall rate, rejection rate, late fulfillment rate, return rate) diverge, or when reports have not yet settled by the decision cutoff (`as_of`).

The agency must allocate each request's remaining `budget_usd` across eligible ad–scope pairs to optimize the client's `objective` (`cost_per_outcome`, `net_value`, or `max_confirmed_outcomes`) while strictly respecting:
1. Scope eligibility and spend caps (`case_scopes.sqlite`),
2. Ad-specific spend and capacity limits (`ad_limits.sqlite`),
3. The client's secondary metric constraint (`secondary_metric`, `secondary_operator`, `secondary_limit_pct`), and
4. The `as_of` reporting cutoff (distinguishing settled `confirmed` metrics from `pending`, `unavailable`, `partial_window`, or `projected` metrics).

### What Must the AI Agent Do?
1. **Retrieve Context & Briefs:** Read the campaign brief (`campaign_id`) and request constraints (`case_id`, `question`, `as_of`, `decision_deadline`, `budget_usd`, `objective`, `success_event`, `outcome_value_usd`, `incentive_cost_usd`, and secondary limit fields).
2. **Query Structured Performance Evidence (Respecting `as_of`):**
   - Identify eligible scopes for the `case_id` (`case_scopes.sqlite`) and ad-level limits (`ad_limits.sqlite`).
   - Join `delivery_report.sqlite` to `ads.sqlite` via `ad_id` (`ad_source` = `'campaign'` or `'peer'`).
   - Match each `delivery_id` to `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ab_tests.sqlite`, and `video_segment_metrics.sqlite`, filtering strictly by what is reported/settled by `as_of`.
3. **Inspect Creative & Multimodal Details:** Inspect ad copy, CTAs (`ads.sqlite`), images (`.jpg`), and videos (`.mp4`) under `dataset/media/` plus timestamped segment engagement (`video_segment_metrics.sqlite`) when creative details could affect funding, creative edits, or test design. Use peer ads only as benchmarks/inspiration when goal, audience, and measurement window are comparable.
4. **Analyze & Propose A/B Comparisons:**
   - For completed A/B tests (`ab_tests.sqlite`) available by `as_of`, use both arms to report what varied, what was held fixed, how primary/secondary metrics moved, and whether the result changes the recommendation.
   - When more evidence is needed, propose a future A/B test stating arms, varied element, held-fixed factors, and `decision_rule`. If test pricing or a test-result deadline is given in the request, evaluate `estimated_cost_usd` (both arms + one-time fees) against remaining budget after rollout (`available_for_test_usd`) and check delivery + reporting timing against the deadline (`fits_deadline`).
5. **Produce a Budget-Reconciled Campaign Plan:** Output one structured row per `case_id` in `output.csv` with allocations, unallocated budget, decision metrics, creative recommendations, comparisons, evidence citations (`evidence_refs_json`), and `rationale`.

### What Are the Submission Requirements?
Three artifacts must be prepared at the repository root (and kept out of version control):
1. **`code.zip`**: Runnable agent, evaluator, and tool code; prompts; configuration templates; dependency manifests/lockfiles; solution `README.md` (with setup, one command to reproduce `output.csv`, comparison logic, evaluator overview, and model costs/nondeterminism); scored agent traces; `evaluation/evaluation.md`; and `evaluation/usage_report.md`. Must exclude installed dependencies (`.venv/`, `node_modules/`), caches (`__pycache__/`), `.git/`, supplied `dataset/`, generated submissions, and secrets/API keys.
2. **`output.csv`**: Generated directly by running the solution against `dataset/marketing_requests.csv` via its API (no manual editing, row patching, or post-processing). Must contain the exact header and 500 data rows.
3. **`chat_transcript.zip`**: Contains `log.txt` and `agent-trace.zip` directly at the archive root (no enclosing directory).

### How Does the Evaluation System Work?
- **Participant-Built Evaluator (`code/evaluation/`):** Must evaluate the agent across the full scored run (developed using the 37 sample requests/worked plans in `sample_marketing_requests.csv` and `sample_output.csv`), producing one verdict per scored `case_id` in `evaluation/evaluation.md` covering:
  1. **Evidence:** Relevant brief and scope records retrieved; `as_of` cutoff respected.
  2. **Reasoning:** Metrics calculated from the right records; creative claims supported by evidence; proposed test designs answer the client's question and address cost/timing when specified.
  3. **Decision:** Final plan follows client objective and respects eligibility, budget, and secondary metric limits.
- **Official Challenge Scoring:** Evaluates eligible ads/placements, budget reconciliation, alignment with client objective and secondary limit, and whether metrics, creative recommendations, comparison findings/test proposals, citations, and rationale follow from evidence available by `as_of`.

### What Are the AI Interview Requirements?
Local repository documentation (`README.md` and `SUBMISSION.md`) only states:
- *"After final submission, complete the AI interview before its deadline."* (`README.md`)
- *"Follow any interview instructions shown for the challenge."* (`SUBMISSION.md`)

Specific AI interview format, questions, duration, and deadline details are **not** present in the repository files and must be retrieved from the official HackerRank December challenge page or live Orchestrate MCP context.

---

## 3. Technical Requirements

### Required CSV Files (`dataset/`)
1. `dataset/marketing_requests.csv` — **500 scored requests**. Columns:
   `case_id,campaign_id,question,as_of,decision_deadline,budget_usd,objective,success_event,outcome_value_usd,incentive_cost_usd,secondary_metric,secondary_operator,secondary_limit_pct`
   - Observed `objective` distribution in `marketing_requests.csv`: `cost_per_outcome` (418), `net_value` (52), `max_confirmed_outcomes` (30).
   - Observed `secondary_operator` values: `<=` (490), `>=` (10).
   - `outcome_value_usd` populated in 36 rows; `incentive_cost_usd` populated in 10 rows.
2. `dataset/sample_marketing_requests.csv` — **37 sample requests** (same schema) for development and evaluator calibration.
3. `dataset/sample_output.csv` — **37 worked plans** matching the 37 sample `case_id`s.
4. `dataset/output.csv` — Blank header-only template defining the exact output columns.

### Required SQLite Databases (`dataset/`)
Inspected schemas and row counts:
1. `dataset/ads.sqlite` — Table `ads` (221 rows): `ad_id` (PK), `campaign_id`, `ad_copy`, `cta`, `media_path`, `ad_source` (`'campaign'` | `'peer'`), `brand`.
2. `dataset/case_scopes.sqlite` — Table `case_scopes` (1,239 rows): `scope_id` (PK), `case_id`, `country`, `region`, `audience`, `platform`, `channel`, `device`, `os`, `language`, `age_band`, `eligible` (`0` | `1`), `max_spend_usd`.
3. `dataset/ad_limits.sqlite` — Table `ad_limits` (792 rows): `limit_id` (PK), `scope_id`, `ad_id`, `max_spend_usd`, `remaining_capacity`, `effective_on`, `reported_on`, `reason`.
4. `dataset/delivery_report.sqlite` — Table `delivery_report` (2,155 rows): `delivery_id` (PK), `scope_id`, `delivery_date`, `impressions`, `clicks`, `interactions`, `video_starts`, `spend_usd`, `ad_id`.
5. `dataset/outcome_reports.sqlite` — Table `outcome_reports` (4,571 rows): `report_id` (PK), `delivery_id`, `event`, `stage` (`'funnel'` | `'outcome'`), `count`, `reported_on`, `settles_on`, `measurement_definition`. (When `settles_on` is non-null, `count` is `NULL` and `settles_on >= reported_on`.)
6. `dataset/secondary_reports.sqlite` — Table `secondary_reports` (2,193 rows): `report_id` (PK), `delivery_id`, `metric`, `numerator`, `denominator`, `window_days`, `reported_on`, `settles_on`. (When `settles_on` is non-null, `numerator` is `NULL` and `settles_on >= reported_on`.)
7. `dataset/ab_tests.sqlite` — Table `ab_tests` (210 rows): `comparison_id`, `arm_id`, `delivery_id`, `assignment_method`, `changed_element`, `held_fixed`, `reported_on`.
8. `dataset/video_segment_metrics.sqlite` — Table `video_segment_metrics` (594 rows): `segment_report_id` (PK), `delivery_id`, `segment_start_ms`, `segment_end_ms`, `playbacks_at_start`, `playbacks_at_end`, `cta_clicks`, `reported_on`.

### Campaign Briefs and Media Assets
- `dataset/campaign_briefs/` — **30 Markdown files** (one per campaign, e.g., `starbucks.md`), specifying `Campaign ID`, campaign description, `Primary metric`, `Qualifying outcome` / attribution windows, `Total budget`, `Testing allowance`, and `Decision deadline`.
- `dataset/media/` — Brand-organized creative assets referenced by `ads.media_path`: **60 `.jpg` images** and **28 `.mp4` videos**.

### Exact `output.csv` Schema & Formatting Rules
Exact header order (8 columns):
```text
case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale
```
- **Row count:** Exactly **500 data rows** (plus 1 header row = 501 lines), one per `case_id` in `dataset/marketing_requests.csv`.
- **Encoding & formatting:** UTF-8, LF (`\n`) line endings, compact single-line JSON in each `_json` cell.
- **JSON conventions:** Every `_json` cell is a JSON array of objects (`[]` when empty). Use JSON `null` for pending/undefined values, and numeric `0` for measured zero.

### Required JSON Structures (`dataset/output_json.md`)
1. **`allocations_json`**: Array of `{"ad_variant_id": str, "scope": {"scope_id": str}, "allocation_usd": number}`.
2. **`decision_metrics_json`**: Array of objects per relevant `(ad_variant_id, scope)` with:
   - `ad_variant_id`, `scope: {"scope_id": ...}`
   - `primary`: `{"name": str, "value": number|null, "unit": str, "status": "confirmed"|"pending"|"unavailable"|"partial_window"|"projected"}`
   - `secondary`: `{"name": str, "value": number|null, "unit": str, "status": ..., "operator": str, "limit": number, "meets_limit": true|false|null}`
   - *(Note: `sample_output.csv` also includes `spend_usd` and `qualifying_outcomes` on rows like `case_02`–`case_04`; see Section 9.)*
3. **`creative_recommendations_json`**: Array of `{"ad_variant_id": str|null, "element": str, "proposed_change": str, "reference": str}` (use `null` for `ad_variant_id` when proposing a brand-new creative; include timestamps like `00:03–00:04`, image details, or exact copy lines in `reference`, and cite in `evidence_refs_json`).
4. **`comparisons_json`**: Array of comparison objects:
   - Common fields: `status` (`"analyzed"` | `"proposed"`), `comparison_id` (ID string or `null`), `arms` (list of strings), `varied` (list of strings), `held_fixed` (list of strings).
   - For `"analyzed"`: `finding` (primary & secondary results per arm, secondary limit pass/fail, pending status, underlying spend/outcomes/counts; pool across deliveries if spanning multiple deliveries).
   - For `"proposed"`: `decision_rule`, plus optional feasibility fields when prices/deadlines are provided in the request: `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline` (only when a test-result deadline is given), sample sizes, and timing.
5. **`evidence_refs_json`**: Array of `{"source_id": str, "detail": str}` citing report IDs, comparison IDs, case/scope/ad-limit/delivery/video-segment IDs, or creative sources.

### Evaluation & Token Usage Requirements (`code/evaluation/`)
- `evaluation/evaluation.md` (inside `code.zip`): One evaluator verdict per scored `case_id` with reason and relevant steps across Evidence, Reasoning, and Decision.
- `evaluation/usage_report.md` (inside `code.zip`): Single token usage & cost report from the **final full-dataset run** that produced the submitted `output.csv`, containing:
  - Model providers and model names used,
  - Number of model calls, input tokens, output tokens,
  - Total tokens and average tokens per request (averaged over the run's request count),
  - Estimated total cost and estimated cost per request,
  - Per-model breakdowns and overall totals if multiple models are used.

### Chat Transcript and Agent Trace Requirements
- **`log.txt`** (beside `AGENTS.md` at repo root): Append-only, UTF-8 with LF line endings. Must start with a `## [ISO-8601 timestamp] SESSION START` block (`tool=`, `model=`, `Repo Root`, `Branch`, `Worktree`, `Parent Agent`) followed by one dated entry per user turn with exact plain-text sections in order: `User Prompt:`, `Agent Response Summary:`, `Actions:`, `Context:`. Mark any summaries, omissions, and redactions; exclude secrets/private data.
- **`agent-trace.zip`** (inside `chat_transcript.zip`): Staged under `agent-trace/<tool-name>/` (for Google Antigravity: `agent-trace/antigravity/<conversation-id>/` containing `.system_generated/logs/transcript.jsonl` and relevant conversation files/attachments after closing finished sessions). Must be checked for secrets/credentials before zipping.
- **`chat_transcript.zip`**: Must contain `log.txt` and `agent-trace.zip` directly at its root.

### Restrictions and Important Rules
- **Cutoff rule (`as_of`):** Never use evidence reported or settled after `as_of` for today's allocation decision.
- **No manual editing of `output.csv`:** Participants and coding agents must never hand-edit, patch rows, fill missing results, or post-process `output.csv` to force a match. Fix the solution and rerun via its API.
- **Keep `dataset/` intact:** Do not modify kickoff input files under `dataset/`.
- **Rollout-only `unallocated_budget_usd`:** `unallocated_budget_usd` is computed from rollout `allocations_json` alone (`budget_usd - sum(allocation_usd)`), NOT by subtracting proposed future test costs.
- **Credential hygiene:** Keep API keys, `.env` credential files, tokens, cookies, and private data out of `code.zip`, `output.csv`, `log.txt`, and `agent-trace.zip`.
- **Version control hygiene:** Keep `log.txt`, staged traces, and generated submission files (`code.zip`, `output.csv`, `chat_transcript.zip`, `agent-trace.zip`) out of git commits.

---

## 4. Existing Project Structure Inspection

Current repository layout (verified without modifying any existing file):
- Root documentation & templates:
  - `README.md` — Challenge summary, quick start (`python3 code/main.py`), dataset table, output/evaluation/submission instructions, Orchestrate MCP upload flow.
  - `problem_statement.md` — Full challenge specification, comparison/creative/test rules, file inventory, `output.csv` contract, `evaluation.md` and `usage_report.md` requirements.
  - `AGENTS.md` — Mandatory rules, pre-completion checks, `log.txt` format specification, and submission guidelines.
  - `SUBMISSION.md` — Packaging and verification rules for `code.zip`, `output.csv`, and `chat_transcript.zip`.
  - `agent_trace_instructions.md` — Export instructions for Claude Code, OpenAI Codex, Google Antigravity, OpenCode, and other tools.
- `code/` starter files (all currently **empty, 0-byte placeholders**):
  - `code/main.py` — Empty Python entrypoint (`python3 code/main.py` documented in `README.md` as the runner to generate `output.csv`).
  - `code/evaluation/main.py` — Empty Python entrypoint for the evaluator.
  - `code/evaluation/evaluation.md` — Empty placeholder for per-case evaluator verdicts (500 scored cases).
  - `code/evaluation/usage_report.md` — Empty placeholder for the final full-run token & cost report.
- `dataset/`: All 4 CSVs, 8 SQLite DBs, 30 Markdown campaign briefs, and 88 media files (60 `.jpg`, 28 `.mp4`).

---

## 5. Input and Output Specifications Summary

| Aspect | Specification |
| --- | --- |
| Primary scored input | `dataset/marketing_requests.csv` (500 rows) |
| Development/calibration input | `dataset/sample_marketing_requests.csv` (37 rows) & `dataset/sample_output.csv` (37 rows) |
| Join keys | `case_id` → `case_scopes.sqlite` (`scope_id`) → `delivery_report.sqlite` (`delivery_id`, `ad_id`) → `ads.sqlite` (`ad_id`), `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite`; `(scope_id, ad_id)` → `ad_limits.sqlite`; `campaign_id` → `dataset/campaign_briefs/*.md` |
| Scored output file | `output.csv` at repository root (header + 500 rows, UTF-8, LF) |
| Required output columns | `case_id`, `allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`, `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, `rationale` |

---

## 6. Evaluation Criteria Summary

1. **Deterministic & Policy Checks:**
   - Exact CSV header, 500 `case_id` coverage, valid compact JSON arrays.
   - Budget conservation: `sum(allocation_usd) + unallocated_budget_usd == budget_usd`.
   - Scope eligibility (`eligible == 1`), scope `max_spend_usd`, and `ad_limits` (`max_spend_usd`, `remaining_capacity`, `effective_on`/`reported_on <= as_of`).
   - Secondary limit compliance (`meets_limit == true` for funded placements) and `as_of` cutoff enforcement (`reported_on <= as_of`, settled vs. pending handling).
2. **Analytical & Multimodal Reasoning Checks:**
   - Correct primary metric calculation (`cost_per_outcome`, `net_value` using `outcome_value_usd`/`incentive_cost_usd` or signed contribution terms in question/brief, `max_confirmed_outcomes`).
   - Accurate A/B comparison findings (including multi-delivery arm pooling when supported) and valid proposed test designs (cost & deadline feasibility when specified).
   - Grounded creative recommendations referencing real copy, image details, or exact video timestamps/segments.
   - Accurate `evidence_refs_json` citations matching retrieved records.

---

## 7. Submission Checklist

- [ ] Solution implemented in `code/` with `README.md`, dependency manifest (e.g., `requirements.txt` / `pyproject.toml`), prompts, config templates, agent, and evaluator.
- [ ] `output.csv` generated at repository root by running `code/` via its API (`500` scored rows, valid UTF-8 LF, no manual edits).
- [ ] `code/evaluation/evaluation.md` populated with one verdict per scored `case_id` from the full scored run.
- [ ] `code/evaluation/usage_report.md` populated with exact model calls, input/output tokens, averages per request, and cost breakdown from the final full run.
- [ ] Scored agent traces included in `code.zip` (see Section 9 for exact placement check).
- [ ] `code.zip` packaged cleanly (contents of `code/` at root of ZIP, excluding `.venv/`, `__pycache__/`, `.git/`, `dataset/`, secrets) and verified by extracting to a clean directory and re-running.
- [ ] `log.txt` complete with session-start and per-turn entries; `agent-trace.zip` exported cleanly and verified for zero leaked secrets.
- [ ] `chat_transcript.zip` created with `log.txt` and `agent-trace.zip` at root (`python3 -m zipfile -l chat_transcript.zip`).
- [ ] All three files (`code.zip`, `output.csv`, `chat_transcript.zip`) uploaded to HackerRank (browser or Orchestrate MCP) and AI interview completed before deadline.

---

## 8. Important Implementation Restrictions

1. **Strict Temporal Cutoff (`as_of`):** Do not leak post-`as_of` outcome reports, secondary reports, A/B tests, or ad limits into decisions.
2. **No Hardcoding or Manual CSV Patching:** `output.csv` must come exclusively from the programmatic run of the agent pipeline.
3. **Read-Only Dataset:** Never alter files under `dataset/`.
4. **Separate Rollout Budget vs. Proposed Test Cost:** Do not deduct proposed A/B test costs from `unallocated_budget_usd`.
5. **Reproducibility & Transparency:** Document exact setup, single reproduction command, comparison handling, evaluator logic, and any nondeterminism/costs in `code/README.md`.
6. **Secret Protection:** Never commit or archive API keys or credentials in `code.zip`, `log.txt`, or `agent-trace.zip`.

---

## 9. Unclear Requirements & Questions Requiring Further Investigation

1. **Exact Format/Location of "Scored Agent Traces" in `code.zip`:** `AGENTS.md`, `README.md`, and `SUBMISSION.md` require including *"the scored agent traces"* inside `code.zip`, whereas `agent_trace_instructions.md` only details `agent-trace.zip` (the coding-agent traces inside `chat_transcript.zip`). Need to check the live December challenge page / Orchestrate MCP context (or design a clean `code/evaluation/traces/` directory) to confirm expected format/path for campaign-agent run traces.
2. **Extra Fields in `decision_metrics_json` and `creative_recommendations_json`:** `dataset/output_json.md` shows minimal schemas, while `dataset/sample_output.csv` includes additional keys (`spend_usd`, `qualifying_outcomes` in `decision_metrics_json`; `reason`, `source_id` in `creative_recommendations_json`). Need to inspect all 37 rows of `sample_output.csv` to catalog all schema variants used in worked plans.
3. **Details of `outcome_value_usd`, `incentive_cost_usd`, and `net_value` / `max_confirmed_outcomes` Cases:** In `marketing_requests.csv`, 52 rows have `objective == 'net_value'`, yet only 36 rows have non-empty `outcome_value_usd` (some rows like `case_36` and `case_44` state per-unit contribution terms inside `question` prose). Need to inspect all `net_value` and `max_confirmed_outcomes` requests and `sample_output.csv` examples to handle both structured columns and brief/question-embedded economic terms reliably.
4. **AI Interview Format, Logistics, and Submission Deadlines:** Not specified in local repo files; must be verified on the official HackerRank December challenge page or via Orchestrate MCP when available.
5. **Peer Benchmark & `ad_limits` Edge Cases:** Need to inspect how `ad_limits.effective_on` / `reported_on` interact with `as_of`, how multi-delivery pooling in `ab_tests.sqlite` works in `sample_output.csv`, and how `case_scopes` with `case_id IS NULL` (peer scopes) link to peer deliveries.
