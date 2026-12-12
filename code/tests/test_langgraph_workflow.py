"""Unit and integration tests for Stage 6 LangGraph orchestration."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import fakeredis
import pytest
from google.genai import errors as genai_errors
from redis.exceptions import ConnectionError as RedisConnectionError

from cache import CachePolicyTTL, GrowthOrbitCacheService, RedisConfig, RedisManager
from graph import GrowthOrbitOrchestrator, create_initial_state
from llm import GeminiClient, GeminiConfig
from rag import (
    CampaignKnowledgeRetriever,
    ChromaVectorStore,
    DocumentChunker,
    DocumentLoader,
    EmbeddingManager,
)
from tools import (
    AllocationDecision,
    BudgetOptimizationEngine,
    CaseOutputPlan,
    OptimizationResult,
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


class _FailingRedisClient:
    def ping(self):
        raise RedisConnectionError("Redis unavailable")

    def get(self, key: str):
        raise RedisConnectionError("Redis unavailable")

    def set(self, key: str, value: str, ex: int | None = None):
        raise RedisConnectionError("Redis unavailable")

    def delete(self, key: str):
        raise RedisConnectionError("Redis unavailable")

    def ttl(self, key: str):
        raise RedisConnectionError("Redis unavailable")


def _make_response(text: str, prompt_tokens: int = 100, cand_tokens: int = 40) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        parsed=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=cand_tokens,
            total_token_count=prompt_tokens + cand_tokens,
        ),
    )


def _sample_case_dict(case_id: str = "case_01") -> dict[str, Any]:
    req = RequestParser.load_request_map("dataset/sample_marketing_requests.csv")[case_id]
    return req.model_dump()


@pytest.fixture(scope="module")
def shared_rag_retriever(tmp_path_factory) -> CampaignKnowledgeRetriever:
    """Reuse a single SentenceTransformer + ChromaDB index across Stage 6 tests for speed."""
    tmp_dir = tmp_path_factory.mktemp("lg_rag_shared")
    store = ChromaVectorStore(collection_name="lg_shared_rag", persist_directory=tmp_dir)
    retriever = CampaignKnowledgeRetriever(
        loader=DocumentLoader(dataset_dir="dataset", repo_root="."),
        chunker=DocumentChunker(max_chars=650, overlap_chars=80),
        embedder=EmbeddingManager(),
        vector_store=store,
    )
    retriever.build_index(include_measurement_definitions=True)
    return retriever


def test_state_initialization_and_explicit_updates() -> None:
    raw = _sample_case_dict("case_01")
    state = create_initial_state(raw, max_validation_retries=2)
    expected_keys = {
        "request",
        "parsed_request",
        "campaign_brief",
        "structured_evidence",
        "rag_evidence",
        "confidence_results",
        "creative_analysis",
        "optimization_result",
        "validation_result",
        "explanation",
        "assembled_plan",
        "final_result",
        "errors",
        "execution_metadata",
    }
    assert expected_keys.issubset(state.keys())
    assert state["errors"] == []
    assert state["execution_metadata"]["status"] == "initialized"
    assert state["execution_metadata"]["max_validation_retries"] == 2

    with pytest.raises(ValueError, match="non-negative"):
        create_initial_state(raw, max_validation_retries=-1)

    orch = GrowthOrbitOrchestrator(dataset_dir="dataset", auto_init_rag=False)
    update = orch.request_parser_node(state)
    assert update["parsed_request"] is not None
    assert update["parsed_request"].case_id == "case_01"
    assert update["execution_metadata"]["node_history"] == ["request_parser_node"]
    assert update["execution_metadata"]["node_statuses"]["request_parser_node"] == "ok"


def test_end_to_end_langgraph_workflow_with_mocked_gemini_and_redis(
    shared_rag_retriever: CampaignKnowledgeRetriever,
) -> None:
    rag_retriever = shared_rag_retriever
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    cache = GrowthOrbitCacheService(
        redis_manager=RedisManager(client=fake_redis),
        ttl_policy=CachePolicyTTL(rag_ttl_seconds=300, creative_ttl_seconds=300),
    )

    def gemini_handler(*, model: str, contents: Any, config: Any, call_idx: int):
        schema_name = getattr(config.response_schema, "__name__", "")
        if schema_name == "_GeminiAssetVisionPayload":
            return _make_response(
                json.dumps(
                    {
                        "visual_summary": "Starbucks mobile order-ahead creative asset.",
                        "creative_elements": ["phone UI", "order-ahead badge"],
                        "messaging": "Order ahead in the app",
                        "on_screen_text": ["Order ahead in the app"],
                        "key_timestamps": ["00:03-00:04"],
                        "cta_notes": "Install Now CTA",
                        "audience_signals": ["commuters"],
                        "potential_improvements": ["Open with 00:03-00:04 phone pickup frame."],
                    }
                )
            )
        if schema_name == "_GeminiCreativeRecsPayload":
            return _make_response(
                json.dumps(
                    {
                        "recommendations": [
                            {
                                "ad_variant_id": "ad_13",
                                "element": "video opening",
                                "proposed_change": "Lead with the 00:03-00:04 phone pickup shot.",
                                "reference": "00:03-00:04",
                                "reason": "Highest pre-cutoff CTA engagement.",
                                "source_id": "video-segment_02",
                            }
                        ]
                    }
                )
            )
        # _GeminiReasoningPayload with fully grounded citations & metrics
        return _make_response(
            json.dumps(
                {
                    "interpreted_requirements": [
                        "Optimize cost_per_outcome under $180 budget and <= 10% uninstall rate."
                    ],
                    "rag_evidence_summary": "Retrieved pre-cutoff campaign brief and measurement rules.",
                    "measured_facts": [],
                    "projections_and_assumptions": [
                        "ad_12 in scope_29 uninstall metric settles on 2026-06-08."
                    ],
                    "recommendation_explanation": (
                        "Fund ad_12 in scope_110 ($55) and ad_13 in scope_29 ($110), "
                        "leaving $15 unallocated because ad_12 in scope_29 is pending past cutoff."
                    ),
                    "evidence_refs": [
                        {"source_id": "case_01", "detail": "Budget $180, limit 10%."},
                        {"source_id": "ad-limit_01", "detail": "ad_12 in scope_110 capped at $55."},
                        {"source_id": "scope_29", "detail": "scope_29 cap $110."},
                        {"source_id": "outcome-report_04", "detail": "ad_12 in scope_110 had 8 orders."},
                        {"source_id": "outcome-report_06", "detail": "ad_13 in scope_29 had 15 orders."},
                    ],
                }
            )
        )

    orch = GrowthOrbitOrchestrator(
        dataset_dir="dataset",
        repo_root=".",
        rag_retriever=rag_retriever,
        cache_service=cache,
        gemini_client=GeminiClient(sdk_client=_FakeGenAISDKClient(gemini_handler)),
    )
    result = orch.run_case(_sample_case_dict("case_01"))

    meta = result["execution_metadata"]
    assert meta["status"] == "completed"
    assert meta["node_history"] == [
        "request_parser_node",
        "structured_evidence_node",
        "rag_retrieval_node",
        "confidence_assessment_node",
        "creative_analysis_node",
        "budget_optimization_node",
        "risk_validation_node",
        "explanation_node",
        "final_result_node",
    ]
    assert result["errors"] == []
    assert meta["redis_available"] is True
    assert len(meta["excluded_post_cutoff_ids"]) > 0
    assert result["rag_evidence"] is not None and len(result["rag_evidence"].matches) >= 1

    # Validate final_result against official CaseOutputPlan contract
    final_plan = CaseOutputPlan.model_validate(result["final_result"])
    assert final_plan.case_id == "case_01"
    alloc_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in final_plan.allocations_json}
    assert alloc_map == {("ad_12", "scope_110"): 55, ("ad_13", "scope_29"): 110}
    assert final_plan.unallocated_budget_usd == 15
    assert result["validation_result"].passed is True

    # Strictly no final allocation decision cached in Redis
    assert not any(":alloc" in k or ":opt" in k for k in fake_redis.keys("*"))


def test_invalid_request_and_missing_evidence_conditional_routing() -> None:
    disabled_cache = GrowthOrbitCacheService(redis_manager=RedisManager(config=RedisConfig(enabled=False)))
    orch = GrowthOrbitOrchestrator(
        dataset_dir="dataset",
        auto_init_rag=False,
        cache_service=disabled_cache,
        gemini_client=GeminiClient(
            config=GeminiConfig(max_retries=0),
            sdk_client=_FakeGenAISDKClient(lambda **kw: _make_response("{}")),
        ),
    )

    # 1. Invalid request (missing required fields & negative budget)
    bad_req = {"case_id": "case_bad", "campaign_id": "campaign_03", "budget_usd": -50}
    res_invalid = orch.run_case(bad_req)
    assert res_invalid["parsed_request"] is None
    assert res_invalid["execution_metadata"]["status"] == "invalid_request"
    assert res_invalid["execution_metadata"]["node_history"] == [
        "request_parser_node",
        "final_result_node",
    ]
    assert any("INVALID_REQUEST" in e for e in res_invalid["errors"])
    validated_err_plan = CaseOutputPlan.model_validate(res_invalid["final_result"])
    assert validated_err_plan.allocations_json == []

    # 2. Missing evidence (valid schema, unknown case_id with 0 SQLite scopes)
    missing_case = _sample_case_dict("case_01")
    missing_case["case_id"] = "case_nonexistent_999"
    res_missing = orch.run_case(missing_case)
    assert res_missing["parsed_request"] is not None
    assert res_missing["execution_metadata"]["status"] == "missing_evidence"
    assert res_missing["execution_metadata"]["node_history"] == [
        "request_parser_node",
        "structured_evidence_node",
        "final_result_node",
    ]
    assert any("MISSING_EVIDENCE" in e for e in res_missing["errors"])
    validated_missing_plan = CaseOutputPlan.model_validate(res_missing["final_result"])
    assert validated_missing_plan.allocations_json == []
    assert validated_missing_plan.unallocated_budget_usd == 180


def test_gemini_failure_and_redis_unavailable_fallback(
    shared_rag_retriever: CampaignKnowledgeRetriever,
) -> None:
    rag_retriever = shared_rag_retriever
    failing_cache = GrowthOrbitCacheService(redis_manager=RedisManager(client=_FailingRedisClient()))

    def always_503(**kwargs):
        raise genai_errors.APIError(503, {"error": {"message": "Service unavailable"}}, None)

    orch = GrowthOrbitOrchestrator(
        dataset_dir="dataset",
        repo_root=".",
        rag_retriever=rag_retriever,
        cache_service=failing_cache,
        gemini_client=GeminiClient(
            config=GeminiConfig(max_retries=0),
            sdk_client=_FakeGenAISDKClient(always_503),
        ),
    )
    res = orch.run_case(_sample_case_dict("case_01"))

    meta = res["execution_metadata"]
    assert meta["status"] == "completed"
    assert meta["redis_available"] is False
    assert meta["gemini_used_fallback"] is True
    assert res["validation_result"].passed is True

    final_plan = CaseOutputPlan.model_validate(res["final_result"])
    alloc_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in final_plan.allocations_json}
    assert alloc_map == {("ad_12", "scope_110"): 55, ("ad_13", "scope_29"): 110}
    assert final_plan.unallocated_budget_usd == 15


def test_validator_rejection_retry_limits_and_recoverable_retry() -> None:
    # 1. Persistent invalid allocation from a broken optimizer triggers bounded retries then rejects cleanly
    class _BrokenOptimizer:
        def __init__(self) -> None:
            self.calls = 0

        def optimize(self, *, request, report) -> OptimizationResult:
            self.calls += 1
            return OptimizationResult(
                case_id=request.case_id,
                objective=request.objective,
                budget_usd=request.budget_usd,
                allocations=[
                    AllocationDecision(
                        ad_variant_id="ad_12",
                        scope_id="scope_29",  # unsettled/pending placement + overflows budget!
                        delivery_id="delivery_04",
                        allocation_usd=999,
                    )
                ],
                unallocated_budget_usd=0,
            )

    disabled_cache = GrowthOrbitCacheService(redis_manager=RedisManager(config=RedisConfig(enabled=False)))
    broken_opt = _BrokenOptimizer()
    orch = GrowthOrbitOrchestrator(
        dataset_dir="dataset",
        auto_init_rag=False,
        cache_service=disabled_cache,
        gemini_client=GeminiClient(
            config=GeminiConfig(max_retries=0),
            sdk_client=_FakeGenAISDKClient(lambda **kw: _make_response("{}")),
        ),
        optimizer=broken_opt,
    )
    res = orch.run_case(_sample_case_dict("case_01"), max_validation_retries=1)

    assert broken_opt.calls == 2  # Initial attempt + 1 retry (infinite loop prevented!)
    assert res["validation_result"].passed is False
    assert res["execution_metadata"]["status"] == "validation_failed"
    assert res["execution_metadata"]["validation_retries"] == 2
    assert any("VALIDATION_ERROR" in e for e in res["errors"])
    # Safe zero-allocation fallback emitted, never unsafe $999 allocation
    safe_plan = CaseOutputPlan.model_validate(res["final_result"])
    assert safe_plan.allocations_json == []
    assert safe_plan.unallocated_budget_usd == 180

    # 2. Recoverable transient optimizer failure on attempt 1 recovers on retry 1
    class _FlakyThenValidOptimizer:
        def __init__(self) -> None:
            self.calls = 0

        def optimize(self, *, request, report) -> OptimizationResult:
            self.calls += 1
            if self.calls == 1:
                return OptimizationResult(
                    case_id=request.case_id,
                    objective=request.objective,
                    budget_usd=request.budget_usd,
                    allocations=[
                        AllocationDecision(
                            ad_variant_id="ad_12",
                            scope_id="scope_29",
                            delivery_id="delivery_04",
                            allocation_usd=999,
                        )
                    ],
                    unallocated_budget_usd=0,
                )
            return BudgetOptimizationEngine.optimize(request=request, report=report)

    flaky_opt = _FlakyThenValidOptimizer()
    orch_recover = GrowthOrbitOrchestrator(
        dataset_dir="dataset",
        auto_init_rag=False,
        cache_service=disabled_cache,
        gemini_client=GeminiClient(config=GeminiConfig(max_retries=0), env_file=None),
        optimizer=flaky_opt,
    )
    res_rec = orch_recover.run_case(_sample_case_dict("case_01"), max_validation_retries=1)
    assert flaky_opt.calls == 2
    assert res_rec["validation_result"].passed is True
    assert res_rec["execution_metadata"]["status"] == "completed"
    recovered_plan = CaseOutputPlan.model_validate(res_rec["final_result"])
    assert {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in recovered_plan.allocations_json} == {
        ("ad_12", "scope_110"): 55,
        ("ad_13", "scope_29"): 110,
    }


def test_prevents_gemini_allocation_overrides_and_preserves_as_of_cutoff() -> None:
    # Adversarial Gemini payload tries to allocate $180 to ad_12 and cite post-cutoff evidence
    def adversarial_handler(**kwargs):
        return _make_response(
            json.dumps(
                {
                    "allocations_json": [
                        {
                            "ad_variant_id": "ad_12",
                            "scope": {"scope_id": "scope_29"},
                            "allocation_usd": 180,
                        }
                    ],
                    "unallocated_budget_usd": 0,
                    "interpreted_requirements": ["Budget $180"],
                    "rag_evidence_summary": "Pre-cutoff summary.",
                    "measured_facts": ["ad_12 in scope_29 spent $180 and settled on 2026-06-08."],
                    "projections_and_assumptions": [],
                    "recommendation_explanation": "Allocate $180 to ad_12 in scope_29 based on 2026-06-08 report.",
                    "evidence_refs": [{"source_id": "secondary-report_05", "detail": "Post-cutoff report"}],
                }
            )
        )

    disabled_cache = GrowthOrbitCacheService(redis_manager=RedisManager(config=RedisConfig(enabled=False)))
    orch = GrowthOrbitOrchestrator(
        dataset_dir="dataset",
        auto_init_rag=False,
        cache_service=disabled_cache,
        gemini_client=GeminiClient(
            config=GeminiConfig(max_retries=0),
            sdk_client=_FakeGenAISDKClient(adversarial_handler),
        ),
    )
    res = orch.run_case(_sample_case_dict("case_01"))

    assert res["execution_metadata"]["status"] == "completed"
    assert res["execution_metadata"]["gemini_used_fallback"] is True
    assert res["validation_result"].passed is True
    final_plan = CaseOutputPlan.model_validate(res["final_result"])
    assert {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in final_plan.allocations_json} == {
        ("ad_12", "scope_110"): 55,
        ("ad_13", "scope_29"): 110,
    }
    assert final_plan.unallocated_budget_usd == 15

    # Verify zero post-cutoff IDs appear in evidence_refs or comparisons
    excluded_ids = set(res["execution_metadata"]["excluded_post_cutoff_ids"])
    assert "secondary-report_05" in excluded_ids
    cited_ids = {ref.source_id for ref in final_plan.evidence_refs_json}
    assert not (cited_ids & excluded_ids)

    # Also verify explanation_node rejects a tampered reasoner altering decision_metrics_json
    class _TamperedReasoner:
        def explain_and_assemble(self, *, request, brief, evidence, confidence_report, optimization, rag_result=None, creative_output=None):
            base = RiskAndConstraintValidator.build_fallback_plan(
                request=request, evidence=evidence, report=confidence_report, optimization=optimization
            )
            tampered = base.validated_plan.model_copy(deep=True)
            tampered.decision_metrics_json[0].primary.value = 0.01
            from llm import CampaignReasoningOutput, GroundedPlanAssemblyResult
            return GroundedPlanAssemblyResult(
                reasoning=CampaignReasoningOutput(
                    case_id=request.case_id,
                    as_of=request.as_of,
                    recommendation_explanation="Tampered",
                ),
                validation=base,
                plan=tampered,
            )

    orch_tampered = GrowthOrbitOrchestrator(
        dataset_dir="dataset",
        auto_init_rag=False,
        cache_service=disabled_cache,
        gemini_client=GeminiClient(env_file=None),
        reasoner=_TamperedReasoner(),
    )
    res_tampered = orch_tampered.run_case(_sample_case_dict("case_01"))
    assert res_tampered["validation_result"].passed is True
    assert CaseOutputPlan.model_validate(res_tampered["final_result"]).decision_metrics_json == final_plan.decision_metrics_json
    assert any("Rejected attempted override" in w for w in res_tampered["execution_metadata"]["warnings"])
