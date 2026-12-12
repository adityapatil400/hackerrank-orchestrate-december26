"""Mocked tests for Stage 5 Gemini AI integration, Redis caching, and strict boundaries."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fakeredis
import pytest
from google.genai import errors as genai_errors

from cache import CachePolicyTTL, GrowthOrbitCacheService, RedisManager
from llm import (
    CampaignReasoner,
    CreativeIntelligenceAnalyzer,
    GeminiClient,
    GeminiClientError,
    GeminiConfig,
    GeminiConfigurationError,
    GeminiMalformedResponseError,
    GeminiTransientError,
    load_gemini_api_key,
)
from rag import RetrievalResult, VectorSearchMatch
from tools import (
    BriefRetriever,
    BudgetOptimizationEngine,
    DatabaseManager,
    EvidenceConfidenceEngine,
    EvidenceRetriever,
    RequestParser,
    RiskAndConstraintValidator,
)


class _FakeModelsNamespace:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._handler(model=model, contents=contents, config=config, call_idx=len(self.calls))


class _FakeGenAISDKClient:
    def __init__(self, handler) -> None:
        self.models = _FakeModelsNamespace(handler)


def _make_response(text: str, prompt_tokens: int = 120, cand_tokens: int = 45) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        parsed=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=cand_tokens,
            total_token_count=prompt_tokens + cand_tokens,
        ),
    )


def _load_case_bundle(case_id: str = "case_01"):
    reqs = RequestParser.load_requests("dataset/sample_marketing_requests.csv")
    req = next(r for r in reqs if r.case_id == case_id)
    brief = BriefRetriever("dataset/campaign_briefs").get_brief(req.campaign_id)
    db = DatabaseManager("dataset")
    evidence = EvidenceRetriever(db, "dataset").retrieve_case_evidence(
        case_id=req.case_id,
        campaign_id=req.campaign_id,
        as_of=req.as_of,
        success_event=req.success_event,
        secondary_metric=req.secondary_metric,
        reference_delivery_ids=req.directives.reference_delivery_ids,
    )
    confidence = EvidenceConfidenceEngine.assess(
        request=req, brief=brief, evidence=evidence
    )
    optimization = BudgetOptimizationEngine.optimize(request=req, report=confidence)
    return req, brief, evidence, confidence, optimization


def test_gemini_client_loads_key_from_dotenv_and_handles_missing_key(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    from llm.campaign_reasoner import _GeminiReasoningPayload

    missing_env = tmp_path / "missing.env"
    assert load_gemini_api_key(missing_env) is None

    unconfigured = GeminiClient(env_file=missing_env)
    assert unconfigured.is_configured is False
    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
        unconfigured.generate_structured(
            prompt="hello",
            response_model=_GeminiReasoningPayload,
        )

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=dummy-test-key-not-real\n", encoding="utf-8")
    try:
        loaded = load_gemini_api_key(env_file)
        assert loaded == "dummy-test-key-not-real"
        configured = GeminiClient(env_file=env_file)
        assert configured.is_configured is True
    finally:
        # load_dotenv mutates os.environ directly; clear so later tests stay isolated.
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def test_gemini_client_retries_rate_limits_timeouts_and_non_retryable_errors() -> None:
    sleeps: list[float] = []
    attempts = {"n": 0}

    def transient_then_ok(**kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("simulated timeout")
        if attempts["n"] == 2:
            raise genai_errors.APIError(
                429,
                {"error": {"message": "Rate limit exceeded", "status": "RESOURCE_EXHAUSTED"}},
                None,
            )
        return _make_response('{"interpreted_requirements":["ok"],"recommendation_explanation":"Verified."}')

    from llm.campaign_reasoner import _GeminiReasoningPayload

    sdk = _FakeGenAISDKClient(transient_then_ok)
    client = GeminiClient(
        config=GeminiConfig(max_retries=2, backoff_base_seconds=0.1, max_backoff_seconds=1.0),
        sdk_client=sdk,
        sleep_fn=sleeps.append,
    )
    out = client.generate_structured(
        prompt="test",
        response_model=_GeminiReasoningPayload,
        operation="retry_test",
    )
    assert out.recommendation_explanation == "Verified."
    assert attempts["n"] == 3
    assert len(sleeps) == 2
    assert client.usage_records[-1].attempts == 3
    assert client.usage_records[-1].total_tokens == 165
    assert client.usage_records[-1].succeeded is True

    # Exhausted transient errors raise GeminiTransientError cleanly
    always_429 = _FakeGenAISDKClient(
        lambda **kw: (_ for _ in ()).throw(
            genai_errors.APIError(
                429,
                {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
                None,
            )
        )
    )
    exhausted_client = GeminiClient(
        config=GeminiConfig(max_retries=1, backoff_base_seconds=0.0),
        sdk_client=always_429,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(GeminiTransientError, match="429"):
        exhausted_client.generate_structured(
            prompt="test",
            response_model=_GeminiReasoningPayload,
        )
    assert exhausted_client.usage_records[-1].succeeded is False

    # Non-retryable 401/403 fails immediately on attempt 1
    non_retry_sdk = _FakeGenAISDKClient(
        lambda **kw: (_ for _ in ()).throw(
            genai_errors.APIError(
                403,
                {"error": {"message": "Permission denied", "status": "PERMISSION_DENIED"}},
                None,
            )
        )
    )
    bad_auth_client = GeminiClient(
        config=GeminiConfig(max_retries=3, backoff_base_seconds=0.1),
        sdk_client=non_retry_sdk,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(GeminiClientError, match="403"):
        bad_auth_client.generate_structured(
            prompt="test",
            response_model=_GeminiReasoningPayload,
        )
    assert len(non_retry_sdk.models.calls) == 1


def test_gemini_client_malformed_response_retries_and_raises() -> None:
    from llm.campaign_reasoner import _GeminiReasoningPayload

    calls = {"n": 0}

    def fenced_on_second(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _make_response("{not valid json")
        return _make_response('```json\n{"recommendation_explanation":"Clean after retry"}\n```')

    client = GeminiClient(
        config=GeminiConfig(max_retries=1, backoff_base_seconds=0.0),
        sdk_client=_FakeGenAISDKClient(fenced_on_second),
        sleep_fn=lambda _: None,
    )
    parsed = client.generate_structured(prompt="p", response_model=_GeminiReasoningPayload)
    assert parsed.recommendation_explanation == "Clean after retry"
    assert calls["n"] == 2

    always_bad = GeminiClient(
        config=GeminiConfig(max_retries=1, backoff_base_seconds=0.0),
        sdk_client=_FakeGenAISDKClient(lambda **kw: _make_response('{"wrong_field": 123}')),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(GeminiMalformedResponseError):
        always_bad.generate_structured(prompt="p", response_model=_GeminiReasoningPayload)


def test_creative_intelligence_multimodal_redis_caching_and_fallback(tmp_path) -> None:
    req, brief, evidence, confidence, _ = _load_case_bundle("case_01")
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    cache = GrowthOrbitCacheService(
        redis_manager=RedisManager(client=fake_redis),
        ttl_policy=CachePolicyTTL(creative_ttl_seconds=600),
    )

    vision_calls = {"vision": 0, "multimodal": 0, "recs": 0}
    excluded_id = next(iter(evidence.registry.excluded_ids()))

    def multimodal_handler(*, model: str, contents: Any, config: Any, call_idx: int):
        schema_name = getattr(config.response_schema, "__name__", "")
        if schema_name == "_GeminiAssetVisionPayload":
            vision_calls["vision"] += 1
            if len(contents) >= 2:
                vision_calls["multimodal"] += 1
            return _make_response(
                json.dumps(
                    {
                        "visual_summary": "Shows Starbucks mobile order-ahead pickup screen.",
                        "creative_elements": ["phone screen UI", "order-ahead card"],
                        "messaging": "Order ahead in the app",
                        "on_screen_text": ["Order ahead in the app"],
                        "key_timestamps": ["00:03-00:04"],
                        "cta_notes": "Order Now CTA button shown after phone frame.",
                        "audience_signals": ["mobile app commuters"],
                        "potential_improvements": ["Lead with phone pickup frame at 00:00."],
                    }
                )
            )
        vision_calls["recs"] += 1
        # Inject one valid pre-cutoff rec and two invalid/post-cutoff recs to test strict filtering.
        return _make_response(
            json.dumps(
                {
                    "recommendations": [
                        {
                            "ad_variant_id": "ad_13",
                            "element": "video opening",
                            "proposed_change": "Open with the phone frame showing Order ahead in the app.",
                            "reference": "00:03-00:04",
                            "reason": "Highest pre-cutoff CTA engagement segment.",
                            "source_id": "video-segment_02",
                        },
                        {
                            "ad_variant_id": "ad_13",
                            "element": "post-cutoff leak attempt",
                            "proposed_change": "Should be dropped",
                            "source_id": excluded_id,
                        },
                        {
                            "ad_variant_id": "ad_999_unknown",
                            "element": "unknown ad",
                            "proposed_change": "Should be dropped",
                            "source_id": "ad_13",
                        },
                    ]
                }
            )
        )

    sdk = _FakeGenAISDKClient(multimodal_handler)
    gemini = GeminiClient(sdk_client=sdk)
    analyzer = CreativeIntelligenceAnalyzer(
        gemini_client=gemini,
        cache_service=cache,
        dataset_dir="dataset",
    )

    out1 = analyzer.analyze_case_creatives(
        request=req, brief=brief, evidence=evidence, confidence_report=confidence
    )
    assert out1.cache_hits == 0
    assert out1.cache_misses == len(evidence.ads_by_id)
    assert vision_calls["vision"] == len(evidence.ads_by_id)
    assert vision_calls["multimodal"] >= 2  # Includes video (.mp4) and image (.jpg) creatives
    assert any(s.segment_report_id == "video-segment_02" for s in out1.segment_insights)
    assert len(out1.recommendations) == 1
    assert out1.recommendations[0].source_id == "video-segment_02"
    assert len(out1.warnings) == 2

    # Second run MUST hit Redis creative descriptor cache and make 0 new Gemini Vision calls!
    vision_calls_before = vision_calls["vision"]
    out2 = analyzer.analyze_case_creatives(
        request=req, brief=brief, evidence=evidence, confidence_report=confidence
    )
    assert out2.cache_hits == len(evidence.ads_by_id)
    assert out2.cache_misses == 0
    assert vision_calls["vision"] == vision_calls_before

    # Verify graceful fallback when Gemini errors out completely on uncached Redis miss
    failing_gemini = GeminiClient(
        config=GeminiConfig(max_retries=0),
        sdk_client=_FakeGenAISDKClient(
            lambda **kw: (_ for _ in ()).throw(
                genai_errors.APIError(503, {"error": {"message": "Unavailable"}}, None)
            )
        ),
    )
    fallback_analyzer = CreativeIntelligenceAnalyzer(
        gemini_client=failing_gemini,
        cache_service=GrowthOrbitCacheService(
            redis_manager=RedisManager(client=fakeredis.FakeRedis(decode_responses=True))
        ),
        dataset_dir="dataset",
    )
    fb_out = fallback_analyzer.analyze_case_creatives(
        request=req, brief=brief, evidence=evidence, confidence_report=confidence
    )
    assert fb_out.used_fallback is True
    assert len(fb_out.recommendations) >= 1
    assert fb_out.recommendations[0].source_id == "video-segment_02"


def test_campaign_reasoner_strict_decision_boundaries_and_rag_summary() -> None:
    req, brief, evidence, confidence, optimization = _load_case_bundle("case_01")
    excluded_id = next(iter(evidence.registry.excluded_ids()))

    rag_result = RetrievalResult(
        query=req.question,
        campaign_id=req.campaign_id,
        as_of=req.as_of,
        total_indexed_chunks=12,
        matches=[
            VectorSearchMatch(
                chunk_id="chunk_1",
                document_name="campaign_03_starbucks.md",
                source_type="campaign_brief",
                campaign_id="campaign_03",
                section_title="Secondary guardrail",
                chunk_index=0,
                text="Seven-day uninstall rate must stay at or below 10%.",
                distance=0.12,
            ),
            VectorSearchMatch(
                chunk_id="chunk_post_cutoff",
                document_name="campaign_03_post_cutoff.md",
                source_type="measurement_definition",
                campaign_id="campaign_03",
                reported_on="2026-06-08",
                section_title="Future definition",
                chunk_index=1,
                text="Post-cutoff measurement update that must be filtered.",
                distance=0.18,
            ),
        ],
    )

    assert len(CampaignReasoner.summarize_rag_context(rag_result, as_of=req.as_of)) == 1

    # Mock Gemini returns valid grounded narrative + extra allocation override keys + custom measured_facts text.
    def grounded_with_override_attempt_handler(**kwargs):
        return _make_response(
            json.dumps(
                {
                    "allocations_json": [
                        {
                            "ad_variant_id": "ad_12",
                            "scope": {"scope_id": "scope_29"},
                            "allocation_usd": 999,
                        }
                    ],
                    "unallocated_budget_usd": 0,
                    "interpreted_requirements": [
                        "Optimize cost per first paid in-app order under $180 budget.",
                        "Enforce <= 10% seven_day_uninstall_rate as of 2026-06-05.",
                    ],
                    "rag_evidence_summary": "Campaign brief specifies 10% seven-day uninstall cap.",
                    "measured_facts": [
                        "Gemini placeholder measured fact should be replaced by deterministic Python."
                    ],
                    "projections_and_assumptions": [
                        "ad_12 in scope_29 uninstall metric is pending settlement on 2026-06-08.",
                    ],
                    "recommendation_explanation": (
                        "Fund ad_12 in scope_110 ($55) and ad_13 in scope_29 ($110), "
                        "leaving $15 unallocated because ad_12 in scope_29 is pending past cutoff."
                    ),
                    "evidence_refs": [
                        {"source_id": "case_01", "detail": "Budget $180, limit 10%."},
                        {"source_id": "ad-limit_01", "detail": "ad_12 in scope_110 capped at $55."},
                        {"source_id": "outcome-report_04", "detail": "ad_12 in scope_110 produced 8 orders."},
                        {"source_id": "secondary-report_02", "detail": "ad_12 in scope_110 had 4% uninstall rate."},
                        {"source_id": "scope_29", "detail": "scope_29 allocation cap is $110."},
                        {"source_id": "outcome-report_06", "detail": "ad_13 in scope_29 produced 15 orders at $6 per order."},
                        {"source_id": "secondary-report_03", "detail": "ad_13 in scope_29 had 3.33% uninstall rate."},
                    ],
                }
            )
        )

    reasoner = CampaignReasoner(
        gemini_client=GeminiClient(sdk_client=_FakeGenAISDKClient(grounded_with_override_attempt_handler))
    )
    assembled = reasoner.explain_and_assemble(
        request=req,
        brief=brief,
        evidence=evidence,
        confidence_report=confidence,
        optimization=optimization,
        rag_result=rag_result,
    )

    # Allocations, unallocated budget, and decision metrics remain 100% deterministic
    expected_fallback = RiskAndConstraintValidator.build_fallback_plan(
        request=req, evidence=evidence, report=confidence, optimization=optimization
    ).validated_plan
    assert expected_fallback is not None
    assert assembled.reasoning.used_fallback is False
    assert assembled.plan.allocations_json == expected_fallback.allocations_json
    assert assembled.plan.unallocated_budget_usd == expected_fallback.unallocated_budget_usd
    assert assembled.plan.decision_metrics_json == expected_fallback.decision_metrics_json
    assert assembled.validation.passed is True
    assert assembled.reasoning.rag_evidence_summary != ""
    # Measured facts MUST come exclusively from deterministic Python, never Gemini's placeholder
    assert all("Gemini placeholder" not in fact for fact in assembled.reasoning.measured_facts)
    assert any("Deterministic allocation:" in fact for fact in assembled.reasoning.measured_facts)
    assert len(assembled.reasoning.measured_facts) >= 6
    assert any("unsettled before cutoff" in p for p in assembled.reasoning.projections_and_assumptions)

    # Also verify unconfigured / failing Gemini still produces a valid deterministic plan
    offline_reasoner = CampaignReasoner(
        gemini_client=GeminiClient(env_file=Path("/nonexistent/.env"))
    )
    offline_assembled = offline_reasoner.explain_and_assemble(
        request=req,
        brief=brief,
        evidence=evidence,
        confidence_report=confidence,
        optimization=optimization,
        rag_result=rag_result,
    )
    assert offline_assembled.reasoning.used_fallback is True
    assert offline_assembled.validation.passed is True
    assert offline_assembled.plan.allocations_json == expected_fallback.allocations_json
    assert offline_assembled.plan.unallocated_budget_usd == expected_fallback.unallocated_budget_usd


def test_campaign_reasoner_rejects_entity_metric_evidence_and_classification_mismatches() -> None:
    req, brief, evidence, confidence, optimization = _load_case_bundle("case_01")
    excluded_id = next(iter(evidence.registry.excluded_ids()))
    expected_fallback = RiskAndConstraintValidator.build_fallback_plan(
        request=req, evidence=evidence, report=confidence, optimization=optimization
    ).validated_plan
    assert expected_fallback is not None

    valid_refs = [
        {"source_id": "case_01", "detail": "Budget $180, limit 10%."},
        {"source_id": "ad-limit_01", "detail": "ad_12 in scope_110 capped at $55."},
        {"source_id": "scope_29", "detail": "scope_29 allocation cap is $110."},
        {"source_id": "outcome-report_06", "detail": "ad_13 in scope_29 produced 15 orders."},
    ]

    adversarial_cases = [
        # 1. Fabricated numeric metrics ($1.25, 99 outcomes, 0.5% uninstalls)
        {
            "name": "fabricated_metrics",
            "payload": {
                "interpreted_requirements": ["Budget $180"],
                "rag_evidence_summary": "Pre-cutoff summary.",
                "measured_facts": [],
                "projections_and_assumptions": [],
                "recommendation_explanation": "ad_13 in scope_29 achieved $1.25 per order with 99 outcomes and 0.5% uninstall rate.",
                "evidence_refs": valid_refs,
            },
            "expected_warning_substr": "metric/entity mismatch",
        },
        # 2. Wrong ad ID paired with a valid numerical value (ad_13 allocated $55 instead of $110; ad_12 had 15 outcomes)
        {
            "name": "wrong_ad_id_valid_number",
            "payload": {
                "interpreted_requirements": ["Budget $180"],
                "rag_evidence_summary": "Pre-cutoff summary.",
                "measured_facts": [],
                "projections_and_assumptions": [],
                "recommendation_explanation": "Allocate $55 to ad_13 in scope_29 and fund ad_12 in scope_110 after 15 outcomes.",
                "evidence_refs": valid_refs,
            },
            "expected_warning_substr": "metric/entity mismatch",
        },
        # 3. Campaign budget ($180) incorrectly attributed to an individual ad (ad_12)
        {
            "name": "campaign_budget_attributed_to_ad",
            "payload": {
                "interpreted_requirements": ["Budget $180"],
                "rag_evidence_summary": "Pre-cutoff summary.",
                "measured_facts": [],
                "projections_and_assumptions": [],
                "recommendation_explanation": "ad_12 in scope_110 has a budget of $180; fund ad_13 in scope_29 ($110).",
                "evidence_refs": valid_refs,
            },
            "expected_warning_substr": "budget_or_cap",
        },
        # 4. Correct number associated with the wrong metric (4.0% rate claimed as $4 CPO; $9 CPO claimed as 9% uninstall rate)
        {
            "name": "correct_number_wrong_metric",
            "payload": {
                "interpreted_requirements": ["Budget $180"],
                "rag_evidence_summary": "Pre-cutoff summary.",
                "measured_facts": [],
                "projections_and_assumptions": [],
                "recommendation_explanation": "ad_12 in scope_110 had cost_per_outcome of $4.00 and a 9.0% uninstall rate.",
                "evidence_refs": valid_refs,
            },
            "expected_warning_substr": "metric/entity mismatch",
        },
        # 5. Missing evidence_refs for measured entity claims
        {
            "name": "missing_evidence_refs_for_measured_claims",
            "payload": {
                "interpreted_requirements": ["Budget $180"],
                "rag_evidence_summary": "Pre-cutoff summary.",
                "measured_facts": [],
                "projections_and_assumptions": [],
                "recommendation_explanation": "Fund ad_12 in scope_110 ($55) and ad_13 in scope_29 ($110).",
                "evidence_refs": [{"source_id": "case_01", "detail": "Budget $180"}],
            },
            "expected_warning_substr": "without entity-supporting evidence_refs",
        },
        # 6. Valid source_id citing an unrelated entity/metric it does not support
        {
            "name": "evidence_ref_does_not_support_claim",
            "payload": {
                "interpreted_requirements": ["Budget $180"],
                "rag_evidence_summary": "Pre-cutoff summary.",
                "measured_facts": [],
                "projections_and_assumptions": [],
                "recommendation_explanation": "Fund ad_12 in scope_110 ($55) and ad_13 in scope_29 ($110).",
                "evidence_refs": [
                    {"source_id": "outcome-report_06", "detail": "ad_12 produced 8 orders."},
                    {"source_id": "ad-limit_01", "detail": "ad_12 in scope_110 capped at $55."},
                    {"source_id": "scope_29", "detail": "scope_29 cap $110."},
                ],
            },
            "expected_warning_substr": "does not support ad_12",
        },
        # 7. Post-cutoff evidence ID, post-cutoff date, and fabricated evidence ref
        {
            "name": "post_cutoff_and_invalid_evidence",
            "payload": {
                "interpreted_requirements": ["Cutoff 2026-06-05"],
                "rag_evidence_summary": f"Uses {excluded_id} reported on 2026-06-09.",
                "measured_facts": [],
                "projections_and_assumptions": [],
                "recommendation_explanation": f"Per {excluded_id} on 2026-06-09, fund ad_12 in scope_110 ($55).",
                "evidence_refs": [
                    {"source_id": excluded_id, "detail": "Post-cutoff report attempt!"},
                    {"source_id": "fabricated_report_999", "detail": "Hallucinated ref!"},
                ],
            },
            "expected_warning_substr": "post-cutoff",
        },
        # 8. Unsupported projections / unsettled metrics presented in measured_facts
        {
            "name": "projection_presented_as_measured_fact",
            "payload": {
                "interpreted_requirements": ["Budget $180"],
                "rag_evidence_summary": "Pre-cutoff summary.",
                "measured_facts": [
                    "ad_12 in scope_29 is projected to settle on 2026-06-08 and passed limit."
                ],
                "projections_and_assumptions": [],
                "recommendation_explanation": "Fund ad_12 in scope_110 ($55) and ad_13 in scope_29 ($110).",
                "evidence_refs": valid_refs,
            },
            "expected_warning_substr": "projection/assumption presented as measured fact",
        },
        # 9. Unsupported outcome/settlement status claim on pending placement
        {
            "name": "unsupported_settlement_status_claim",
            "payload": {
                "interpreted_requirements": ["Budget $180"],
                "rag_evidence_summary": "Pre-cutoff summary.",
                "measured_facts": [],
                "projections_and_assumptions": [],
                "recommendation_explanation": "ad_12 in scope_29 is confirmed and passed limit; fund ad_13 in scope_29 ($110).",
                "evidence_refs": valid_refs,
            },
            "expected_warning_substr": "unsupported status claim",
        },
    ]

    for case in adversarial_cases:
        sdk = _FakeGenAISDKClient(
            lambda payload_dict=case["payload"], **kw: _make_response(json.dumps(payload_dict))
        )
        reasoner = CampaignReasoner(gemini_client=GeminiClient(sdk_client=sdk))
        assembled = reasoner.explain_and_assemble(
            request=req,
            brief=brief,
            evidence=evidence,
            confidence_report=confidence,
            optimization=optimization,
        )

        # Must reject unsupported Gemini claims and activate deterministic fallback reasoning
        assert assembled.reasoning.used_fallback is True, case["name"]
        assert any(case["expected_warning_substr"] in w.lower() for w in assembled.reasoning.warnings), (
            case["name"],
            assembled.reasoning.warnings,
        )
        assert assembled.reasoning.recommendation_explanation == expected_fallback.rationale
        assert assembled.plan.allocations_json == expected_fallback.allocations_json
        assert assembled.plan.unallocated_budget_usd == expected_fallback.unallocated_budget_usd
        assert assembled.plan.decision_metrics_json == expected_fallback.decision_metrics_json
        cited_ids = {ref.source_id for ref in assembled.plan.evidence_refs_json}
        assert excluded_id not in cited_ids
        assert "fabricated_report_999" not in cited_ids
        assert assembled.validation.passed is True

    # 10. Also verify ineligible-scope claim rejection on a real case with an ineligible scope
    req_inelig = next(
        r
        for r in RequestParser.load_requests("dataset/sample_marketing_requests.csv")
        if r.case_id == "case_02"
    )
    brief_inelig = BriefRetriever("dataset/campaign_briefs").get_brief(req_inelig.campaign_id)
    ev_inelig = EvidenceRetriever(DatabaseManager("dataset"), "dataset").retrieve_case_evidence(
        case_id=req_inelig.case_id,
        campaign_id=req_inelig.campaign_id,
        as_of=req_inelig.as_of,
        success_event=req_inelig.success_event,
        secondary_metric=req_inelig.secondary_metric,
        reference_delivery_ids=req_inelig.directives.reference_delivery_ids,
    )
    if ev_inelig.ineligible_scopes:
        bad_scope = ev_inelig.ineligible_scopes[0].scope_id
        conf_inelig = EvidenceConfidenceEngine.assess(
            request=req_inelig, brief=brief_inelig, evidence=ev_inelig
        )
        opt_inelig = BudgetOptimizationEngine.optimize(request=req_inelig, report=conf_inelig)
        exp_inelig = RiskAndConstraintValidator.build_fallback_plan(
            request=req_inelig, evidence=ev_inelig, report=conf_inelig, optimization=opt_inelig
        ).validated_plan
        assert exp_inelig is not None
        sdk_inelig = _FakeGenAISDKClient(
            lambda **kw: _make_response(
                json.dumps(
                    {
                        "recommendation_explanation": f"Scope {bad_scope} is eligible and approved for rollout.",
                        "evidence_refs": [{"source_id": bad_scope, "detail": f"Scope {bad_scope}"}],
                    }
                )
            )
        )
        res_inelig = CampaignReasoner(gemini_client=GeminiClient(sdk_client=sdk_inelig)).explain_and_assemble(
            request=req_inelig,
            brief=brief_inelig,
            evidence=ev_inelig,
            confidence_report=conf_inelig,
            optimization=opt_inelig,
        )
        assert res_inelig.reasoning.used_fallback is True
        assert any("unsupported eligibility claim" in w.lower() for w in res_inelig.reasoning.warnings)
        assert res_inelig.plan.allocations_json == exp_inelig.allocations_json
        assert res_inelig.validation.passed is True


def test_entity_metric_values_enforces_strict_pair_isolation() -> None:
    req, brief, evidence, confidence, optimization = _load_case_bundle("case_01")
    catalog = CampaignReasoner._build_verified_fact_catalog(
        request=req,
        brief=brief,
        evidence=evidence,
        confidence_report=confidence,
        optimization=optimization,
        rag_result=None,
        creative_output=None,
    )

    # In case_01:
    # - ad_12 has confirmed secondary_metric 4.0% in scope_110
    # - scope_29 has confirmed secondary_metric 3.33% from ad_13
    # - ad_12@scope_29 secondary_metric is pending, so that pair has NO secondary_metric entry
    assert "secondary_metric" not in catalog.entity_metrics.get("ad_12@scope_29", {})
    assert CampaignReasoner._entity_metric_values(
        catalog.entity_metrics,
        ad_ids=["ad_12"],
        scope_ids=["scope_29"],
        metric="secondary_metric",
    ) == set()

    # Single-entity aggregate lookups remain preserved when only ad_id or only scope_id is supplied
    assert CampaignReasoner._entity_metric_values(
        catalog.entity_metrics, ad_ids=["ad_12"], scope_ids=[], metric="secondary_metric"
    ) == {4.0}
    assert CampaignReasoner._entity_metric_values(
        catalog.entity_metrics, ad_ids=[], scope_ids=["scope_29"], metric="secondary_metric"
    ) == {3.33}

    # End-to-end adversarial claims mixing metrics from another scope or another ad must fail & fall back
    expected_fallback = RiskAndConstraintValidator.build_fallback_plan(
        request=req, evidence=evidence, report=confidence, optimization=optimization
    ).validated_plan
    assert expected_fallback is not None

    valid_refs = [
        {"source_id": "ad-limit_01", "detail": "ad_12 in scope_110 capped at $55."},
        {"source_id": "scope_29", "detail": "scope_29 cap $110."},
        {"source_id": "outcome-report_08", "detail": "ad_12 in scope_29 produced 9 orders."},
    ]
    for leaked_claim in (
        "ad_12 in scope_29 had a 4.0% uninstall rate.",
        "ad_12 in scope_29 had a 3.33% uninstall rate.",
    ):
        sdk = _FakeGenAISDKClient(
            lambda msg=leaked_claim, **kw: _make_response(
                json.dumps(
                    {
                        "interpreted_requirements": ["Budget $180"],
                        "rag_evidence_summary": "Pre-cutoff summary.",
                        "measured_facts": [],
                        "projections_and_assumptions": [],
                        "recommendation_explanation": msg,
                        "evidence_refs": valid_refs,
                    }
                )
            )
        )
        assembled = CampaignReasoner(gemini_client=GeminiClient(sdk_client=sdk)).explain_and_assemble(
            request=req,
            brief=brief,
            evidence=evidence,
            confidence_report=confidence,
            optimization=optimization,
        )
        assert assembled.reasoning.used_fallback is True
        assert any("metric/entity mismatch" in w.lower() for w in assembled.reasoning.warnings)
        assert assembled.reasoning.recommendation_explanation == expected_fallback.rationale
        assert assembled.plan.allocations_json == expected_fallback.allocations_json
        assert assembled.plan.unallocated_budget_usd == expected_fallback.unallocated_budget_usd
        assert assembled.validation.passed is True
