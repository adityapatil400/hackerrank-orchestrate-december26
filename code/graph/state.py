"""Typed LangGraph workflow state definition for GrowthOrbit AI (Stage 6)."""

from __future__ import annotations

from typing import Any, TypedDict

from llm.campaign_reasoner import CampaignReasoningOutput
from llm.creative_intelligence import CreativeIntelligenceOutput
from rag.retriever import RetrievalResult
from tools.brief_retriever import CampaignBriefRecord
from tools.confidence_engine import ConfidenceAssessmentReport
from tools.evidence_retriever import RetrievedCaseEvidence
from tools.optimizer import OptimizationResult
from tools.request_parser import MarketingRequestRecord
from tools.validator import CaseOutputPlan, ValidationResult


class GrowthOrbitGraphState(TypedDict, total=False):
    """Explicit, typed state passed across all 9 GrowthOrbit LangGraph nodes."""

    request: dict[str, Any] | MarketingRequestRecord
    parsed_request: MarketingRequestRecord | None
    campaign_brief: CampaignBriefRecord | None
    structured_evidence: RetrievedCaseEvidence | None
    rag_evidence: RetrievalResult | None
    confidence_results: ConfidenceAssessmentReport | None
    creative_analysis: CreativeIntelligenceOutput | None
    optimization_result: OptimizationResult | None
    validation_result: ValidationResult | None
    explanation: CampaignReasoningOutput | None
    assembled_plan: CaseOutputPlan | None
    final_result: dict[str, Any] | None
    errors: list[str]
    execution_metadata: dict[str, Any]


def create_initial_state(
    request: dict[str, Any] | MarketingRequestRecord,
    *,
    max_validation_retries: int = 1,
) -> GrowthOrbitGraphState:
    """Create a cleanly initialized LangGraph state dictionary with bounded retry policy."""
    if max_validation_retries < 0:
        raise ValueError("max_validation_retries must be non-negative.")

    return GrowthOrbitGraphState(
        request=request,
        parsed_request=None,
        campaign_brief=None,
        structured_evidence=None,
        rag_evidence=None,
        confidence_results=None,
        creative_analysis=None,
        optimization_result=None,
        validation_result=None,
        explanation=None,
        assembled_plan=None,
        final_result=None,
        errors=[],
        execution_metadata={
            "status": "initialized",
            "node_history": [],
            "node_statuses": {},
            "validation_retries": 0,
            "max_validation_retries": max_validation_retries,
            "excluded_post_cutoff_ids": [],
            "redis_available": None,
            "gemini_used_fallback": False,
            "warnings": [],
        },
    )
