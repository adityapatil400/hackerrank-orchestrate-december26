"""Gemini Campaign Reasoning Engine with strict deterministic decision boundaries."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from llm.creative_intelligence import CreativeIntelligenceOutput
from llm.gemini_client import GeminiClient, GeminiClientError
from rag.retriever import RetrievalResult
from tools.brief_retriever import CampaignBriefRecord
from tools.confidence_engine import ConfidenceAssessmentReport
from tools.evidence_retriever import RetrievedCaseEvidence
from tools.optimizer import OptimizationResult
from tools.request_parser import MarketingRequestRecord, ParsedDirectives
from tools.validator import (
    CaseOutputPlan,
    ComparisonItem,
    CreativeRecommendationItem,
    EvidenceRefItem,
    RiskAndConstraintValidator,
    ValidationResult,
)

_REASONING_SYSTEM_PROMPT = """You are GrowthOrbit AI's Campaign Reasoning Assistant.
Your role is strictly ADVISORY and EXPLANATORY.

STRICT DECISION BOUNDARIES:
1. Deterministic Python has ALREADY computed all metric values, eligibility gates, budget allocations, and unallocated budget. You MUST NOT alter, invent, round differently, or override any allocation, spend cap, outcome count, metric value, or unallocated budget.
2. Only use facts available before or on the request's as_of cutoff date. Never cite excluded post-cutoff sources.
3. Every evidence_refs item MUST use an exact source_id from allowed_source_ids.
4. Clearly separate measured facts (confirmed pre-cutoff counts, rates, caps) from predictions/assumptions (pending snapshots, projected reservations, what-if scenarios, qualitative creative hypotheses).
5. Never invent metrics, A/B arms, or media details not present in the supplied inputs."""


class _GeminiReasoningPayload(BaseModel):
    interpreted_requirements: list[str] = Field(default_factory=list)
    rag_evidence_summary: str = ""
    measured_facts: list[str] = Field(default_factory=list)
    projections_and_assumptions: list[str] = Field(default_factory=list)
    recommendation_explanation: str = Field(min_length=1)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)


class CampaignReasoningOutput(BaseModel):
    """Advisory reasoning summary strictly separating measured facts from projections."""

    case_id: str
    as_of: str
    interpreted_requirements: list[str] = Field(default_factory=list)
    rag_evidence_summary: str = ""
    measured_facts: list[str] = Field(default_factory=list)
    projections_and_assumptions: list[str] = Field(default_factory=list)
    recommendation_explanation: str
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    used_fallback: bool = False
    warnings: list[str] = Field(default_factory=list)


class GroundedPlanAssemblyResult(BaseModel):
    """Final boundary-enforced CaseOutputPlan paired with advisory reasoning and validator verdict."""

    reasoning: CampaignReasoningOutput
    validation: ValidationResult
    plan: CaseOutputPlan


class _SourceSupport(BaseModel):
    """Exact entities and metric values supported by a single pre-cutoff source_id."""

    source_id: str
    is_global: bool = False
    ads: set[str] = Field(default_factory=set)
    scopes: set[str] = Field(default_factory=set)
    deliveries: set[str] = Field(default_factory=set)
    numbers: set[float] = Field(default_factory=set)


class _VerifiedFactCatalog(BaseModel):
    """Entity-scoped, metric-scoped, and source-bound catalog of verified deterministic facts."""

    campaign_budget: set[float] = Field(default_factory=set)
    allocated_total: set[float] = Field(default_factory=set)
    unallocated_budget: set[float] = Field(default_factory=set)
    secondary_limits: set[float] = Field(default_factory=set)
    min_outcomes: set[float] = Field(default_factory=set)
    shared_cap_amounts: set[float] = Field(default_factory=set)
    shared_cap_ads: set[str] = Field(default_factory=set)
    all_confirmed_primary: set[float] = Field(default_factory=set)
    all_confirmed_secondary: set[float] = Field(default_factory=set)
    all_confirmed_outcomes: set[float] = Field(default_factory=set)
    all_projected_numbers: set[float] = Field(default_factory=set)
    text_numbers: set[float] = Field(default_factory=set)

    # Indexed by entity key ("ad_12", "scope_110", or "ad_12@scope_110") -> metric -> values
    entity_metrics: dict[str, dict[str, set[float]]] = Field(default_factory=dict)
    projected_metrics: dict[str, dict[str, set[float]]] = Field(default_factory=dict)

    source_support: dict[str, _SourceSupport] = Field(default_factory=dict)
    allowed_future_dates: set[str] = Field(default_factory=set)
    valid_ids: set[str] = Field(default_factory=set)


class CampaignReasoner:
    """Interprets campaign context and explains deterministic decisions without overriding them."""

    _ENTITY_ID_RE = re.compile(
        r"\b(?:ad|scope|delivery|outcome-report|secondary-report|ad-limit|ab-test|video-segment|case|campaign)_\d+\b"
    )
    _AD_ID_RE = re.compile(r"\bad_\d+\b")
    _SCOPE_ID_RE = re.compile(r"\bscope_\d+\b")
    _DELIVERY_ID_RE = re.compile(r"\bdelivery_\d+\b")
    _ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
    _CURRENCY_RE = re.compile(r"\$\s*([0-9]+(?:\.[0-9]+)?)")
    _PERCENT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*%")
    _METRIC_NUM_BEFORE_RE = re.compile(
        r"\b(?:spend|spent|cost|budget|allocat\w*|outcome\w*|order\w*|click\w*|impression\w*|"
        r"cap|limit|rate|net[_\s]?value|cpo|roi|conversion\w*|return\w*|uninstall\w*|"
        r"install\w*|projected|confirmed|settled)\b[^0-9.\n]{0,20}([0-9]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    )
    _METRIC_NUM_AFTER_RE = re.compile(
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:qualifying\s+)?(?:outcomes?|orders?|clicks?|impressions?|"
        r"dollars?|usd|per\s+order|per\s+outcome|installs?|uninstalls?|returns?|rejections?)\b",
        re.IGNORECASE,
    )
    _NEGATION_RE = re.compile(
        r"\b(?:not|never|no|without|ineligible|excluded|blocked|pending|unsettled|"
        r"unavailable|fails?|missed|cannot|can't|late|even\s+if)\b",
        re.IGNORECASE,
    )
    _PROJECTION_IN_MEASURED_RE = re.compile(
        r"\b(?:projected|forecast|assumption|hypothesis|what-if|if\s+one|might|could|"
        r"expected\s+to|settles?\s+on|pending\s+settlement|proposed\s+test|arrives)\b",
        re.IGNORECASE,
    )

    def __init__(self, *, gemini_client: GeminiClient | None = None) -> None:
        self.gemini = gemini_client or GeminiClient()

    @staticmethod
    def summarize_rag_context(
        rag_result: RetrievalResult | None,
        *,
        as_of: str | None = None,
    ) -> list[dict[str, Any]]:
        """Serialize pre-cutoff RAG chunks concisely for grounded summarization."""
        if rag_result is None or not rag_result.matches:
            return []
        cutoff = as_of.strip() if as_of else None
        chunks: list[dict[str, Any]] = []
        for m in rag_result.matches:
            if cutoff and m.source_type == "measurement_definition":
                rep = (m.reported_on or "").strip()
                if not rep or rep > cutoff:
                    continue
            chunks.append(
                {
                    "document_name": m.document_name,
                    "source_type": m.source_type,
                    "campaign_id": m.campaign_id,
                    "reported_on": m.reported_on,
                    "section_title": m.section_title,
                    "text": m.text[:500],
                }
            )
        return chunks

    @staticmethod
    def _build_deterministic_facts_and_projections(
        *,
        request: MarketingRequestRecord,
        confidence_report: ConfidenceAssessmentReport,
        optimization: OptimizationResult,
        creative_output: CreativeIntelligenceOutput | None,
    ) -> tuple[list[str], list[str]]:
        """Build measured_facts and projections_and_assumptions strictly from deterministic Python."""
        measured: list[str] = []
        projections: list[str] = []
        for cand in confidence_report.candidates:
            if cand.primary.status == "confirmed":
                measured.append(
                    f"{cand.ad_variant_id} @ {cand.scope_id}: spend=${cand.spend_usd:g}, "
                    f"outcomes={cand.qualifying_outcomes}, {cand.primary.name}={cand.primary.value} "
                    f"(confirmed as of {request.as_of})."
                )
            elif cand.primary.status == "projected":
                projections.append(
                    f"{cand.ad_variant_id} @ {cand.scope_id}: projected outcomes={cand.projected_outcomes}, "
                    f"projected {cand.primary.name}={cand.primary.value} (forecast assumption)."
                )
            else:
                projections.append(
                    f"{cand.ad_variant_id} @ {cand.scope_id}: primary {cand.primary.name} status={cand.primary.status}."
                )

            if cand.secondary.status == "confirmed":
                measured.append(
                    f"{cand.ad_variant_id} @ {cand.scope_id}: {cand.secondary.name}={cand.secondary.value}% "
                    f"(meets_limit={cand.secondary.meets_limit}, confirmed)."
                )
            else:
                projections.append(
                    f"{cand.ad_variant_id} @ {cand.scope_id}: {cand.secondary.name} status={cand.secondary.status} "
                    "(unsettled before cutoff)."
                )

            if not cand.scope_eligible:
                measured.append(
                    f"{cand.ad_variant_id} @ {cand.scope_id}: scope is ineligible (eligible=0)."
                )

        if optimization.allocations:
            for alloc in optimization.allocations:
                measured.append(
                    f"Deterministic allocation: {alloc.ad_variant_id} @ {alloc.scope_id} = "
                    f"${alloc.allocation_usd:g} (unallocated=${optimization.unallocated_budget_usd:g})."
                )
        else:
            measured.append(
                f"Deterministic allocation: $0 allocated; full ${request.budget_usd:g} budget unallocated."
            )

        for wi in optimization.what_if_findings:
            projections.append(f"What-If ({wi.scenario_type}): {wi.summary}")
        if creative_output and creative_output.recommendations:
            for rec in creative_output.recommendations:
                projections.append(
                    f"Creative hypothesis ({rec.ad_variant_id or 'campaign'}): {rec.proposed_change}"
                )
        if not projections:
            projections.append("No pending projections or counterfactual assumptions were required.")
        return measured, projections

    @staticmethod
    def _add_entity_metric(
        store: dict[str, dict[str, set[float]]],
        entity_key: str,
        metric: str,
        value: float | int | None,
    ) -> None:
        if value is None:
            return
        store.setdefault(entity_key, {}).setdefault(metric, set()).add(float(value))

    @staticmethod
    def _num_matches(val: float, allowed: set[float]) -> bool:
        return any(abs(val - ok) <= 0.011 for ok in allowed)

    @classmethod
    def _build_verified_fact_catalog(
        cls,
        *,
        request: MarketingRequestRecord,
        brief: CampaignBriefRecord,
        evidence: RetrievedCaseEvidence,
        confidence_report: ConfidenceAssessmentReport,
        optimization: OptimizationResult,
        rag_result: RetrievalResult | None,
        creative_output: CreativeIntelligenceOutput | None,
    ) -> _VerifiedFactCatalog:
        """Build an entity-scoped, metric-scoped, and source-bound catalog of verified facts."""
        cat = _VerifiedFactCatalog()
        cat.campaign_budget.add(float(request.budget_usd))
        for val in (brief.total_budget_usd, brief.testing_allowance_usd):
            if val is not None:
                cat.campaign_budget.add(float(val))

        cat.unallocated_budget.add(float(optimization.unallocated_budget_usd))
        cat.allocated_total.add(float(request.budget_usd) - float(optimization.unallocated_budget_usd))
        cat.secondary_limits.add(float(request.secondary_limit_pct))

        if request.directives.min_confirmed_outcomes is not None:
            cat.min_outcomes.add(float(request.directives.min_confirmed_outcomes))
        if request.directives.shared_cap is not None:
            cat.shared_cap_amounts.add(float(request.directives.shared_cap.max_spend_usd))
            cat.shared_cap_ads.update(request.directives.shared_cap.ad_ids)
        for v in request.directives.question_ad_contributions.values():
            cat.text_numbers.add(float(v))
        for val in (request.outcome_value_usd, request.incentive_cost_usd):
            if val is not None:
                cat.text_numbers.add(float(val))

        # Text numbers ONLY from question, brief prose, pre-cutoff RAG, and creative recs
        verified_texts = [request.question, brief.raw_markdown]
        if rag_result:
            for chunk in cls.summarize_rag_context(rag_result, as_of=request.as_of):
                verified_texts.append(str(chunk["text"]))
        if creative_output:
            for rec in creative_output.recommendations:
                verified_texts.extend(
                    x for x in (rec.proposed_change, rec.reference, rec.reason) if x
                )
            for seg in creative_output.segment_insights:
                for val in (
                    seg.playbacks_at_start,
                    seg.playbacks_at_end,
                    seg.retention_pct,
                    seg.cta_clicks,
                    seg.cta_clicks_per_100_starts,
                ):
                    if val is not None:
                        cat.all_projected_numbers.add(float(val))
        for txt in verified_texts:
            scrub = cls._ENTITY_ID_RE.sub(" ", cls._ISO_DATE_RE.sub(" ", txt))
            for tok in re.findall(r"\b[0-9]+(?:\.[0-9]+)?\b", scrub):
                cat.text_numbers.add(float(tok))

        # Per-candidate & per-entity confirmed vs projected facts
        alloc_by_pair: dict[tuple[str, str], float] = {
            (a.ad_variant_id, a.scope_id): float(a.allocation_usd)
            for a in optimization.allocations
        }
        alloc_by_ad: dict[str, set[float]] = {}
        alloc_by_scope: dict[str, set[float]] = {}
        for (ad_id, scope_id), amt in alloc_by_pair.items():
            alloc_by_ad.setdefault(ad_id, set()).add(amt)
            alloc_by_scope.setdefault(scope_id, set()).add(amt)

        for cand in confidence_report.candidates:
            ad_id = cand.ad_variant_id
            scope_id = cand.scope_id
            pair_key = f"{ad_id}@{scope_id}"
            keys = (ad_id, scope_id, pair_key)

            for k in keys:
                cls._add_entity_metric(cat.entity_metrics, k, "spend", cand.spend_usd)
                cls._add_entity_metric(cat.entity_metrics, k, "secondary_limit", cand.secondary.limit)

            # Caps belong cleanly to their respective entity (scope vs ad_limit vs shared_cap)
            if cand.scope_max_spend_usd is not None:
                cls._add_entity_metric(cat.entity_metrics, scope_id, "cap", cand.scope_max_spend_usd)
                cls._add_entity_metric(cat.entity_metrics, pair_key, "cap", cand.scope_max_spend_usd)
            if cand.ad_limit_max_spend_usd is not None:
                cls._add_entity_metric(cat.entity_metrics, ad_id, "cap", cand.ad_limit_max_spend_usd)
                cls._add_entity_metric(cat.entity_metrics, pair_key, "cap", cand.ad_limit_max_spend_usd)
            if cand.effective_cap_usd is not None:
                cls._add_entity_metric(cat.entity_metrics, pair_key, "cap", cand.effective_cap_usd)
                if cand.ad_limit_max_spend_usd is None and ad_id not in cat.shared_cap_ads:
                    # Only treat effective_cap as an ad cap when not exceeded by campaign budget
                    cls._add_entity_metric(cat.entity_metrics, ad_id, "cap", cand.effective_cap_usd)
            if ad_id in cat.shared_cap_ads and request.directives.shared_cap is not None:
                cls._add_entity_metric(
                    cat.entity_metrics, ad_id, "cap", request.directives.shared_cap.max_spend_usd
                )
            if cand.remaining_capacity is not None:
                for k in keys:
                    cls._add_entity_metric(cat.entity_metrics, k, "cap", cand.remaining_capacity)

            # Allocations
            pair_alloc = alloc_by_pair.get((ad_id, scope_id), 0.0)
            cls._add_entity_metric(cat.entity_metrics, pair_key, "allocation", pair_alloc)
            cls._add_entity_metric(cat.entity_metrics, ad_id, "allocation", pair_alloc)
            cls._add_entity_metric(cat.entity_metrics, scope_id, "allocation", pair_alloc)
            if (ad_id, scope_id) in alloc_by_pair:
                # Allow allocated amount as "allocated budget" for that specific ad/scope only
                cls._add_entity_metric(cat.entity_metrics, pair_key, "allocated_budget", pair_alloc)
                cls._add_entity_metric(cat.entity_metrics, ad_id, "allocated_budget", pair_alloc)

            # Outcomes & primary metric (strict separation between confirmed and projected)
            if cand.primary.status == "confirmed":
                cat.all_confirmed_outcomes.add(float(cand.qualifying_outcomes or 0))
                if cand.primary.value is not None:
                    cat.all_confirmed_primary.add(float(cand.primary.value))
                for k in keys:
                    cls._add_entity_metric(cat.entity_metrics, k, "outcomes", cand.qualifying_outcomes)
                    cls._add_entity_metric(cat.entity_metrics, k, "primary_metric", cand.primary.value)
            else:
                if cand.qualifying_outcomes is not None:
                    cat.all_confirmed_outcomes.add(float(cand.qualifying_outcomes))
                    for k in keys:
                        cls._add_entity_metric(cat.entity_metrics, k, "outcomes", cand.qualifying_outcomes)
                if cand.projected_outcomes is not None:
                    cat.all_projected_numbers.add(float(cand.projected_outcomes))
                    for k in keys:
                        cls._add_entity_metric(cat.projected_metrics, k, "outcomes", cand.projected_outcomes)
                if cand.primary.value is not None:
                    if cand.primary.status == "projected":
                        cat.all_projected_numbers.add(float(cand.primary.value))
                        for k in keys:
                            cls._add_entity_metric(cat.projected_metrics, k, "primary_metric", cand.primary.value)
                    else:
                        for k in keys:
                            cls._add_entity_metric(cat.entity_metrics, k, "primary_metric", cand.primary.value)

            # Secondary metrics
            if cand.secondary.status == "confirmed" and cand.secondary.value is not None:
                cat.all_confirmed_secondary.add(float(cand.secondary.value))
                for k in keys:
                    cls._add_entity_metric(cat.entity_metrics, k, "secondary_metric", cand.secondary.value)
            for chk in cand.all_secondary_checks:
                cat.secondary_limits.add(float(chk.result.limit))
                for k in keys:
                    cls._add_entity_metric(cat.entity_metrics, k, "secondary_limit", chk.result.limit)
                if chk.result.status == "confirmed" and chk.result.value is not None:
                    cat.all_confirmed_secondary.add(float(chk.result.value))
                    for k in keys:
                        cls._add_entity_metric(cat.entity_metrics, k, "secondary_metric", chk.result.value)

        for wi in optimization.what_if_findings:
            wi_keys = (wi.ad_variant_id, wi.scope_id, f"{wi.ad_variant_id}@{wi.scope_id}")
            for val in (wi.baseline_value, wi.simulated_value):
                if val is not None:
                    cat.all_projected_numbers.add(float(val))
                    for k in wi_keys:
                        cls._add_entity_metric(cat.projected_metrics, k, "what_if", val)

        for ab in confidence_report.ab_comparisons:
            for arm in ab.arms:
                for ad_id in arm.ad_ids:
                    for val, mname in (
                        (arm.spend_usd, "spend"),
                        (arm.qualifying_outcomes, "outcomes"),
                        (arm.primary.value, "primary_metric"),
                        (arm.secondary.value, "secondary_metric"),
                    ):
                        cls._add_entity_metric(cat.entity_metrics, ad_id, mname, val)
                if ab.comparison_id:
                    sup = cat.source_support.setdefault(ab.comparison_id, _SourceSupport(source_id=ab.comparison_id))
                    sup.ads.update(arm.ad_ids)
                    sup.deliveries.update(arm.delivery_ids)
                    for val in (arm.spend_usd, arm.qualifying_outcomes, arm.primary.value, arm.secondary.value):
                        if val is not None:
                            sup.numbers.add(float(val))

        # Populate per-source_id support records strictly from pre-cutoff evidence
        cat.source_support[request.case_id] = _SourceSupport(
            source_id=request.case_id,
            is_global=True,
            numbers={float(request.budget_usd), float(request.secondary_limit_pct)},
        )
        cat.source_support[request.campaign_id] = _SourceSupport(
            source_id=request.campaign_id,
            is_global=True,
            numbers={
                float(x)
                for x in (request.budget_usd, brief.total_budget_usd, brief.testing_allowance_usd)
                if x is not None
            },
        )
        for s in evidence.scopes:
            s_nums: set[float] = set()
            if s.max_spend_usd is not None:
                s_nums.add(float(s.max_spend_usd))
            if s.scope_id in alloc_by_scope:
                s_nums.update(alloc_by_scope[s.scope_id])
            cat.source_support[s.scope_id] = _SourceSupport(
                source_id=s.scope_id,
                scopes={s.scope_id},
                numbers=s_nums,
            )

        delivery_map = {d.delivery_id: d for d in evidence.deliveries}
        for d in evidence.deliveries:
            d_nums = {
                float(x)
                for x in (d.impressions, d.clicks, d.interactions, d.video_starts, d.spend_usd)
                if x is not None
            }
            cat.source_support[d.delivery_id] = _SourceSupport(
                source_id=d.delivery_id,
                ads={d.ad_id},
                scopes={d.scope_id},
                deliveries={d.delivery_id},
                numbers=d_nums,
            )
            cls._add_entity_metric(cat.entity_metrics, d.ad_id, "spend", d.spend_usd)
            cls._add_entity_metric(cat.entity_metrics, d.scope_id, "spend", d.spend_usd)
            cls._add_entity_metric(cat.entity_metrics, f"{d.ad_id}@{d.scope_id}", "spend", d.spend_usd)

        for did, out_snap in evidence.outcome_by_delivery.items():
            d_rec = delivery_map.get(did)
            cand_match = next((c for c in confidence_report.candidates if c.delivery_id == did), None)
            o_nums: set[float] = set()
            if out_snap.count is not None:
                o_nums.add(float(out_snap.count))
            if cand_match and cand_match.primary.value is not None:
                o_nums.add(float(cand_match.primary.value))
            if d_rec:
                o_nums.add(float(d_rec.spend_usd))
            cat.source_support[out_snap.report_id] = _SourceSupport(
                source_id=out_snap.report_id,
                ads={d_rec.ad_id} if d_rec else set(),
                scopes={d_rec.scope_id} if d_rec else set(),
                deliveries={did},
                numbers=o_nums,
            )

        for did, sec_snap in evidence.secondary_by_delivery.items():
            d_rec = delivery_map.get(did)
            cand_match = next((c for c in confidence_report.candidates if c.delivery_id == did), None)
            sec_nums: set[float] = {float(sec_snap.window_days), float(request.secondary_limit_pct)}
            if sec_snap.numerator is not None:
                sec_nums.add(float(sec_snap.numerator))
            if sec_snap.denominator is not None:
                sec_nums.add(float(sec_snap.denominator))
            if cand_match and cand_match.secondary.value is not None:
                sec_nums.add(float(cand_match.secondary.value))
            cat.source_support[sec_snap.report_id] = _SourceSupport(
                source_id=sec_snap.report_id,
                ads={d_rec.ad_id} if d_rec else set(),
                scopes={d_rec.scope_id} if d_rec else set(),
                deliveries={did},
                numbers=sec_nums,
            )

        for (scope_id, ad_id), lim in evidence.active_limits.items():
            l_nums: set[float] = set()
            if lim.max_spend_usd is not None:
                l_nums.add(float(lim.max_spend_usd))
            if lim.remaining_capacity is not None:
                l_nums.add(float(lim.remaining_capacity))
            cat.source_support[lim.limit_id] = _SourceSupport(
                source_id=lim.limit_id,
                ads={ad_id},
                scopes={scope_id},
                numbers=l_nums,
            )

        for did, segs in evidence.video_segments_by_delivery.items():
            d_rec = delivery_map.get(did)
            for seg in segs:
                seg_nums = {
                    float(x)
                    for x in (seg.playbacks_at_start, seg.playbacks_at_end, seg.cta_clicks)
                    if x is not None
                }
                cat.source_support[seg.segment_report_id] = _SourceSupport(
                    source_id=seg.segment_report_id,
                    ads={d_rec.ad_id} if d_rec else set(),
                    scopes={d_rec.scope_id} if d_rec else set(),
                    deliveries={did},
                    numbers=seg_nums,
                )

        for aid, ad_rec in evidence.ads_by_id.items():
            cat.source_support[aid] = _SourceSupport(
                source_id=aid,
                ads={aid},
                numbers=alloc_by_ad.get(aid, set()),
            )

        cat.allowed_future_dates = {request.decision_deadline.strip()}
        for snap in list(evidence.outcome_by_delivery.values()) + list(evidence.secondary_by_delivery.values()):
            if snap.settles_on:
                cat.allowed_future_dates.add(snap.settles_on.strip())
        for rows in list(evidence.all_outcomes_by_delivery.values()) + list(evidence.all_secondary_by_delivery.values()):
            for snap in rows:
                if snap.settles_on:
                    cat.allowed_future_dates.add(snap.settles_on.strip())

        cat.valid_ids = (
            set(evidence.registry.eligible_ids())
            | set(evidence.ads_by_id.keys())
            | {request.case_id, request.campaign_id}
        )
        return cat

    @classmethod
    def _validate_evidence_refs(
        cls,
        *,
        payload: _GeminiReasoningPayload,
        evidence: RetrievedCaseEvidence,
        catalog: _VerifiedFactCatalog,
        all_segments: list[tuple[str, str]],
    ) -> list[str]:
        """Verify every measured claim has valid supporting evidence_refs with no post-cutoff citations."""
        issues: list[str] = []
        excluded_ids = evidence.registry.excluded_ids()
        valid_refs: list[EvidenceRefItem] = []

        for ref in payload.evidence_refs:
            if ref.source_id in excluded_ids:
                issues.append(f"Rejected post-cutoff evidence reference '{ref.source_id}'.")
                continue
            if not evidence.registry.is_valid_citation(ref.source_id):
                issues.append(f"Rejected ungrounded evidence reference '{ref.source_id}'.")
                continue

            sup = catalog.source_support.get(ref.source_id)
            if sup is not None and not sup.is_global:
                detail_scrub = cls._ENTITY_ID_RE.sub(" ", cls._ISO_DATE_RE.sub(" ", ref.detail))
                for ref_ad in cls._AD_ID_RE.findall(ref.detail):
                    if sup.ads and ref_ad not in sup.ads:
                        issues.append(
                            f"Rejected mismatched evidence reference '{ref.source_id}': "
                            f"does not support {ref_ad}."
                        )
                for ref_scope in cls._SCOPE_ID_RE.findall(ref.detail):
                    if sup.scopes and ref_scope not in sup.scopes:
                        issues.append(
                            f"Rejected mismatched evidence reference '{ref.source_id}': "
                            f"does not support {ref_scope}."
                        )
                for ref_deliv in cls._DELIVERY_ID_RE.findall(ref.detail):
                    if sup.deliveries and ref_deliv not in sup.deliveries:
                        issues.append(
                            f"Rejected mismatched evidence reference '{ref.source_id}': "
                            f"does not support {ref_deliv}."
                        )
                for regex in (
                    cls._CURRENCY_RE,
                    cls._PERCENT_RE,
                    cls._METRIC_NUM_BEFORE_RE,
                    cls._METRIC_NUM_AFTER_RE,
                ):
                    for num_str in regex.findall(detail_scrub):
                        if sup.numbers and not cls._num_matches(float(num_str), sup.numbers):
                            issues.append(
                                f"Rejected unsupported value '{num_str}' in evidence_ref detail for '{ref.source_id}'."
                            )
            valid_refs.append(ref)

        # Require supporting valid evidence_refs whenever Gemini makes ad/placement measured claims.
        mentioned_entity_claims = {
            eid
            for _, txt in all_segments
            for eid in (cls._AD_ID_RE.findall(txt) + cls._SCOPE_ID_RE.findall(txt))
        }
        if mentioned_entity_claims and not valid_refs:
            issues.append("Rejected narrative making measured entity claims without valid evidence_refs.")
        elif mentioned_entity_claims and valid_refs:
            covered_ads: set[str] = set()
            covered_scopes: set[str] = set()
            has_non_global = False
            for ref in valid_refs:
                sup = catalog.source_support.get(ref.source_id)
                if sup and not sup.is_global:
                    has_non_global = True
                    covered_ads.update(sup.ads)
                    covered_scopes.update(sup.scopes)
            if not has_non_global:
                issues.append(
                    "Rejected narrative making ad/placement metric claims without entity-supporting evidence_refs."
                )
            else:
                for ad_id in cls._AD_ID_RE.findall(payload.recommendation_explanation):
                    if ad_id in catalog.valid_ids and ad_id not in covered_ads:
                        issues.append(
                            f"Rejected claim about '{ad_id}' lacking supporting evidence_ref for that ad."
                        )
                for scope_id in cls._SCOPE_ID_RE.findall(payload.recommendation_explanation):
                    if scope_id in catalog.valid_ids and scope_id not in covered_scopes:
                        issues.append(
                            f"Rejected claim about '{scope_id}' lacking supporting evidence_ref for that placement."
                        )
        return issues

    @classmethod
    def _entity_metric_values(
        cls,
        store: dict[str, dict[str, set[float]]],
        *,
        ad_ids: list[str],
        scope_ids: list[str],
        metric: str,
    ) -> set[float]:
        """Look up allowed values for the bound entity without cross-placement fallback."""
        unique_ads = list(dict.fromkeys(ad_ids))
        unique_scopes = list(dict.fromkeys(scope_ids))
        if len(unique_ads) == 1 and len(unique_scopes) == 1:
            return set(store.get(f"{unique_ads[0]}@{unique_scopes[0]}", {}).get(metric, set()))
        vals: set[float] = set()
        for ad_id in unique_ads:
            vals.update(store.get(ad_id, {}).get(metric, set()))
        for scope_id in unique_scopes:
            vals.update(store.get(scope_id, {}).get(metric, set()))
        return vals

    @classmethod
    def _validate_sentence_numeric_claims(
        cls,
        *,
        sentence: str,
        field_name: str,
        catalog: _VerifiedFactCatalog,
        request: MarketingRequestRecord,
    ) -> list[str]:
        """Validate every typed numeric claim in a sentence against its exact entity and metric."""
        issues: list[str] = []
        sent_ads = cls._AD_ID_RE.findall(sentence)
        sent_scopes = cls._SCOPE_ID_RE.findall(sentence)

        # Split sentence into clause spans around commas / conjunctions so multi-ad sentences bind locally.
        clause_spans: list[tuple[int, int]] = []
        last = 0
        for sep in re.finditer(r"(?:\s*,\s*|\s+(?:and|while|whereas|because)\s+)", sentence, re.IGNORECASE):
            clause_spans.append((last, sep.start()))
            last = sep.end()
        clause_spans.append((last, len(sentence)))

        def _clause_for(pos: int) -> tuple[str, int, int, int]:
            for idx, (cs, ce) in enumerate(clause_spans):
                if cs <= pos <= ce:
                    return sentence[cs:ce], idx, cs, ce
            return sentence, 0, 0, len(sentence)

        # Collect numeric tokens with positions (skip numbers embedded in entity IDs or ISO dates).
        protected_ranges: list[tuple[int, int]] = [
            (m.start(), m.end()) for m in cls._ENTITY_ID_RE.finditer(sentence)
        ] + [(m.start(), m.end()) for m in cls._ISO_DATE_RE.finditer(sentence)]

        def _in_protected(s_idx: int, e_idx: int) -> bool:
            return any(not (e_idx <= ps or s_idx >= pe) for ps, pe in protected_ranges)

        token_matches: list[tuple[float, int, int, str]] = []
        seen_spans: set[tuple[int, int]] = set()
        for kind, regex in (
            ("currency", cls._CURRENCY_RE),
            ("percent", cls._PERCENT_RE),
            ("metric_before", cls._METRIC_NUM_BEFORE_RE),
            ("metric_after", cls._METRIC_NUM_AFTER_RE),
        ):
            for m in regex.finditer(sentence):
                ns, ne = m.span(1)
                if _in_protected(ns, ne) or (ns, ne) in seen_spans:
                    continue
                seen_spans.add((ns, ne))
                token_matches.append((float(m.group(1)), ns, ne, kind))

        allow_projections = field_name != "measured_facts"

        for val, ns, ne, kind in token_matches:
            clause_txt, clause_idx, cs, ce = _clause_for(ns)
            clause_ads = cls._AD_ID_RE.findall(clause_txt)
            clause_scopes = cls._SCOPE_ID_RE.findall(clause_txt)

            # Inherit leading action verb from preceding clause when joined by "and" (e.g. "Fund ad_12 ($55) and ad_13 ($110)").
            prev_clause = (
                sentence[clause_spans[clause_idx - 1][0] : clause_spans[clause_idx - 1][1]]
                if clause_idx > 0
                else ""
            )
            win = sentence[max(cs, ns - 48) : min(ce, ne + 42)].lower()
            clause_low = clause_txt.lower()
            prev_low = prev_clause.lower()

            # Determine bound entities: prefer immediate clause, fall back to sentence unless clearly global/campaign-level.
            local_ads = clause_ads or (sent_ads if len(sent_ads) == 1 else [])
            local_scopes = clause_scopes or (sent_scopes if len(sent_scopes) == 1 else [])

            is_unallocated_ctx = "unallocated" in clause_low
            is_alloc_ctx = any(
                w in clause_low for w in ("allocate", "allocated", "allocation", "fund", "funding")
            ) or (bool(clause_ads) and any(w in prev_low for w in ("allocate", "allocated", "fund", "funding")))
            is_spend_ctx = any(w in win for w in ("spend", "spent", "spending")) and "cap" not in win and "max" not in win
            is_budget_or_cap_ctx = (
                kind == "currency"
                and any(w in win for w in ("budget", "cap", "maximum", "allowance"))
                and not is_unallocated_ctx
            )
            is_outcome_ctx = (
                kind != "currency"
                and kind != "percent"
                and any(
                    w in win
                    for w in ("outcome", "outcomes", "order", "orders", "conversion", "conversions", "install", "installs")
                )
                and "per order" not in win
                and "per outcome" not in win
            )
            is_primary_ctx = (
                any(
                    w in win
                    for w in ("per order", "per outcome", "cpo", "cost_per_outcome", "cost per", "net_value", "net value", "roi")
                )
                or (kind == "currency" and not (is_unallocated_ctx or is_alloc_ctx or is_spend_ctx or is_budget_or_cap_ctx))
            )
            is_secondary_ctx = (
                kind == "percent"
                or request.secondary_metric.lower() in win
                or any(w in win for w in ("uninstall", "rejection", "misrouting", "rate"))
            )

            allowed_for_claim: set[float] = set()
            claim_label = kind

            if is_unallocated_ctx:
                claim_label = "unallocated_budget"
                allowed_for_claim = set(catalog.unallocated_budget)
            elif is_alloc_ctx:
                claim_label = "allocation"
                if "across" in clause_low or "total" in clause_low or not (local_ads or local_scopes):
                    allowed_for_claim = set(catalog.allocated_total)
                else:
                    allowed_for_claim = cls._entity_metric_values(
                        catalog.entity_metrics, ad_ids=local_ads, scope_ids=local_scopes, metric="allocation"
                    )
            elif is_spend_ctx:
                claim_label = "spend"
                if local_ads or local_scopes:
                    allowed_for_claim = cls._entity_metric_values(
                        catalog.entity_metrics, ad_ids=local_ads, scope_ids=local_scopes, metric="spend"
                    )
                else:
                    allowed_for_claim = set(catalog.allocated_total)
            elif is_budget_or_cap_ctx:
                claim_label = "budget_or_cap"
                if clause_ads:
                    # Budget/cap attributed specifically to an ad MUST match that ad's cap or allocated budget, NOT campaign budget!
                    allowed_for_claim = cls._entity_metric_values(
                        catalog.entity_metrics, ad_ids=clause_ads, scope_ids=local_scopes, metric="cap"
                    ) | cls._entity_metric_values(
                        catalog.entity_metrics, ad_ids=clause_ads, scope_ids=local_scopes, metric="allocated_budget"
                    )
                elif local_scopes:
                    allowed_for_claim = cls._entity_metric_values(
                        catalog.entity_metrics, ad_ids=[], scope_ids=local_scopes, metric="cap"
                    )
                else:
                    allowed_for_claim = set(catalog.campaign_budget)
            elif is_outcome_ctx:
                claim_label = "outcomes"
                if local_ads or local_scopes:
                    allowed_for_claim = cls._entity_metric_values(
                        catalog.entity_metrics, ad_ids=local_ads, scope_ids=local_scopes, metric="outcomes"
                    )
                    if allow_projections:
                        allowed_for_claim |= cls._entity_metric_values(
                            catalog.projected_metrics, ad_ids=local_ads, scope_ids=local_scopes, metric="outcomes"
                        )
                else:
                    allowed_for_claim = set(catalog.all_confirmed_outcomes) | set(catalog.min_outcomes)
                    if allow_projections:
                        allowed_for_claim |= set(catalog.all_projected_numbers)
            elif is_primary_ctx:
                claim_label = "primary_metric"
                if local_ads or local_scopes:
                    allowed_for_claim = cls._entity_metric_values(
                        catalog.entity_metrics, ad_ids=local_ads, scope_ids=local_scopes, metric="primary_metric"
                    )
                    if allow_projections:
                        allowed_for_claim |= cls._entity_metric_values(
                            catalog.projected_metrics, ad_ids=local_ads, scope_ids=local_scopes, metric="primary_metric"
                        )
                else:
                    allowed_for_claim = set(catalog.all_confirmed_primary)
                    if allow_projections:
                        allowed_for_claim |= set(catalog.all_projected_numbers)
            elif is_secondary_ctx:
                claim_label = "secondary_metric"
                is_limit_comparison = any(
                    w in win
                    for w in ("limit", "threshold", "at or below", "at most", "at least", "<=", ">=", "cap", "maximum")
                )
                if is_limit_comparison and not any(
                    w in win for w in ("had ", "recorded ", "rate of ", "at ")
                ):
                    allowed_for_claim = set(catalog.secondary_limits)
                elif local_ads or local_scopes:
                    allowed_for_claim = cls._entity_metric_values(
                        catalog.entity_metrics, ad_ids=local_ads, scope_ids=local_scopes, metric="secondary_metric"
                    )
                    if is_limit_comparison:
                        allowed_for_claim |= cls._entity_metric_values(
                            catalog.entity_metrics, ad_ids=local_ads, scope_ids=local_scopes, metric="secondary_limit"
                        )
                    if allow_projections:
                        allowed_for_claim |= cls._entity_metric_values(
                            catalog.projected_metrics, ad_ids=local_ads, scope_ids=local_scopes, metric="what_if"
                        )
                else:
                    allowed_for_claim = set(catalog.all_confirmed_secondary) | set(catalog.secondary_limits)
                    if allow_projections:
                        allowed_for_claim |= set(catalog.all_projected_numbers)
            else:
                # Generic verified text/question number fallback (e.g., window_days like "7-day")
                allowed_for_claim = set(catalog.text_numbers)
                if allow_projections:
                    allowed_for_claim |= set(catalog.all_projected_numbers)

            if not cls._num_matches(val, allowed_for_claim):
                target_desc = ",".join(local_ads + local_scopes) or "campaign"
                issues.append(
                    f"Rejected {claim_label} value '{val:g}' for {target_desc} in {field_name} "
                    "(metric/entity mismatch or unsupported number)."
                )
        return issues

    @classmethod
    def _validate_gemini_narrative(
        cls,
        *,
        payload: _GeminiReasoningPayload,
        request: MarketingRequestRecord,
        brief: CampaignBriefRecord,
        evidence: RetrievedCaseEvidence,
        confidence_report: ConfidenceAssessmentReport,
        optimization: OptimizationResult,
        rag_result: RetrievalResult | None,
        creative_output: CreativeIntelligenceOutput | None,
    ) -> list[str]:
        """Verify Gemini narrative at metric, entity, evidence, classification, and as_of levels."""
        issues: list[str] = []
        excluded_ids = evidence.registry.excluded_ids()
        catalog = cls._build_verified_fact_catalog(
            request=request,
            brief=brief,
            evidence=evidence,
            confidence_report=confidence_report,
            optimization=optimization,
            rag_result=rag_result,
            creative_output=creative_output,
        )

        all_segments: list[tuple[str, str]] = [
            ("recommendation_explanation", payload.recommendation_explanation),
            ("rag_evidence_summary", payload.rag_evidence_summary),
            *[("interpreted_requirements", item) for item in payload.interpreted_requirements],
            *[("measured_facts", item) for item in payload.measured_facts],
            *[("projections_and_assumptions", item) for item in payload.projections_and_assumptions],
        ]

        # 1. Evidence-level validation (valid pre-cutoff refs supporting each claimed entity/value).
        issues.extend(
            cls._validate_evidence_refs(
                payload=payload,
                evidence=evidence,
                catalog=catalog,
                all_segments=all_segments,
            )
        )

        ineligible_scopes = {s.scope_id for s in evidence.ineligible_scopes}
        unsettled_pairs = {
            (c.ad_variant_id, c.scope_id)
            for c in confidence_report.candidates
            if not c.is_fundable
            and (
                c.secondary.status in {"pending", "unavailable"}
                or c.primary.status in {"pending", "unavailable"}
            )
        }
        projected_pairs = {
            (c.ad_variant_id, c.scope_id)
            for c in confidence_report.candidates
            if c.primary.status == "projected"
        }
        pending_ads_without_confirmed = {ad_id for ad_id, _ in unsettled_pairs}
        confirmed_ads = {
            c.ad_variant_id
            for c in confidence_report.candidates
            if c.is_fundable
        }
        strictly_unsettled_ads = pending_ads_without_confirmed - confirmed_ads

        for field_name, text in all_segments:
            if not text:
                continue

            # 2. Entity & provenance ID validation in prose.
            for eid in cls._ENTITY_ID_RE.findall(text):
                if eid in excluded_ids:
                    issues.append(f"Rejected post-cutoff source ID '{eid}' in {field_name}.")
                elif eid not in catalog.valid_ids:
                    issues.append(f"Rejected unknown source/entity ID '{eid}' in {field_name}.")

            # 3. Date & post-cutoff validation.
            for dt in cls._ISO_DATE_RE.findall(text):
                if dt > request.as_of:
                    if field_name == "measured_facts" or dt not in catalog.allowed_future_dates:
                        issues.append(
                            f"Rejected post-cutoff date '{dt}' (as_of={request.as_of}) in {field_name}."
                        )

            # 4. Claim classification check: reject projections/assumptions presented in measured_facts.
            if field_name == "measured_facts":
                if cls._PROJECTION_IN_MEASURED_RE.search(text):
                    issues.append(
                        f"Rejected projection/assumption presented as measured fact: '{text[:80]}'."
                    )
                for ad_id, scope_id in projected_pairs:
                    if re.search(rf"\b{re.escape(ad_id)}\b", text) and re.search(
                        rf"\b{re.escape(scope_id)}\b", text
                    ):
                        issues.append(
                            f"Rejected projected candidate ({ad_id}, {scope_id}) presented in measured_facts."
                        )

            # 5. Sentence-level metric/entity binding + eligibility & status contradiction checks.
            for sentence in re.split(r"[.!?;\n]+", text):
                s_low = sentence.lower()
                if not s_low.strip():
                    continue
                issues.extend(
                    cls._validate_sentence_numeric_claims(
                        sentence=sentence,
                        field_name=field_name,
                        catalog=catalog,
                        request=request,
                    )
                )
                for scope_id in ineligible_scopes:
                    if (
                        re.search(rf"\b{re.escape(scope_id)}\b", sentence)
                        and any(w in s_low for w in ("eligible", "funded", "allocate", "approved"))
                        and not cls._NEGATION_RE.search(sentence)
                    ):
                        issues.append(
                            f"Rejected unsupported eligibility claim for ineligible {scope_id} in {field_name}."
                        )
                for ad_id in strictly_unsettled_ads:
                    if (
                        re.search(rf"\b{re.escape(ad_id)}\b", sentence)
                        and any(w in s_low for w in ("settled", "confirmed", "meets_limit=true", "passed limit"))
                        and not cls._NEGATION_RE.search(sentence)
                    ):
                        issues.append(
                            f"Rejected unsupported settlement/confirmation claim for unsettled {ad_id} in {field_name}."
                        )
                for ad_id, scope_id in unsettled_pairs:
                    if (
                        re.search(rf"\b{re.escape(ad_id)}\b", sentence)
                        and re.search(rf"\b{re.escape(scope_id)}\b", sentence)
                        and any(
                            w in s_low
                            for w in ("settled", "confirmed", "fundable", "eligible", "meets_limit=true", "passed limit")
                        )
                        and not cls._NEGATION_RE.search(sentence)
                    ):
                        issues.append(
                            f"Rejected unsupported status claim for unsettled ({ad_id}, {scope_id}) in {field_name}."
                        )

        return issues

    @classmethod
    def _build_deterministic_reasoning(
        cls,
        *,
        request: MarketingRequestRecord,
        brief: CampaignBriefRecord,
        evidence: RetrievedCaseEvidence,
        confidence_report: ConfidenceAssessmentReport,
        optimization: OptimizationResult,
        rag_result: RetrievalResult | None,
        creative_output: CreativeIntelligenceOutput | None,
        fallback_plan: CaseOutputPlan,
        warnings: list[str] | None = None,
        used_fallback: bool = False,
    ) -> CampaignReasoningOutput:
        directives: ParsedDirectives = request.directives
        reqs = [
            f"Campaign: {brief.title} ({request.campaign_id})",
            f"Objective: {request.objective}; Budget: ${request.budget_usd:g}; Cutoff as_of: {request.as_of}; Decision deadline: {request.decision_deadline}",
            f"Secondary guardrail: {request.secondary_metric} {request.secondary_operator} {request.secondary_limit_pct}%",
        ]
        if directives.min_confirmed_outcomes is not None:
            reqs.append(f"Minimum confirmed outcomes required: {directives.min_confirmed_outcomes}")
        if directives.shared_cap is not None:
            reqs.append(
                f"Shared cap across {', '.join(directives.shared_cap.ad_ids)}: "
                f"${directives.shared_cap.max_spend_usd:g}"
            )
        if directives.full_budget_reservations_only:
            reqs.append("Mutually exclusive full-budget reservation alternatives only.")

        rag_summary = "No retrieved RAG knowledge chunks supplied."
        rag_chunks = cls.summarize_rag_context(rag_result, as_of=request.as_of)
        if rag_chunks:
            docs = sorted({f"{c['document_name']} ({c['source_type']})" for c in rag_chunks})
            rag_summary = (
                f"Retrieved {len(rag_chunks)} pre-cutoff RAG chunk(s) from: "
                + ", ".join(docs)
                + "."
            )

        measured, projections = cls._build_deterministic_facts_and_projections(
            request=request,
            confidence_report=confidence_report,
            optimization=optimization,
            creative_output=creative_output,
        )

        return CampaignReasoningOutput(
            case_id=request.case_id,
            as_of=request.as_of,
            interpreted_requirements=reqs,
            rag_evidence_summary=rag_summary,
            measured_facts=measured,
            projections_and_assumptions=projections,
            recommendation_explanation=fallback_plan.rationale,
            evidence_refs=fallback_plan.evidence_refs_json,
            used_fallback=used_fallback,
            warnings=warnings or [],
        )

    def explain_and_assemble(
        self,
        *,
        request: MarketingRequestRecord,
        brief: CampaignBriefRecord,
        evidence: RetrievedCaseEvidence,
        confidence_report: ConfidenceAssessmentReport,
        optimization: OptimizationResult,
        rag_result: RetrievalResult | None = None,
        creative_output: CreativeIntelligenceOutput | None = None,
        comparisons_override: list[ComparisonItem] | None = None,
    ) -> GroundedPlanAssemblyResult:
        """Generate grounded reasoning and merge strictly with deterministic Python decisions."""
        # Build the authoritative deterministic baseline plan first; allocations and metrics come ONLY from Python.
        baseline_validation = RiskAndConstraintValidator.build_fallback_plan(
            request=request,
            evidence=evidence,
            report=confidence_report,
            optimization=optimization,
        )
        assert baseline_validation.validated_plan is not None
        baseline_plan = baseline_validation.validated_plan

        allowed_ids = sorted(evidence.registry.eligible_ids())
        excluded_ids = evidence.registry.excluded_ids()
        warnings: list[str] = []

        # Default deterministic creative recommendations & comparisons.
        grounded_recs: list[CreativeRecommendationItem] = (
            list(creative_output.recommendations) if creative_output else []
        )
        grounded_comparisons: list[ComparisonItem] = (
            list(comparisons_override)
            if comparisons_override is not None
            else list(baseline_plan.comparisons_json)
        )

        reasoning: CampaignReasoningOutput | None = None
        if self.gemini.is_configured:
            deterministic_snapshot = {
                "case_id": request.case_id,
                "campaign_id": request.campaign_id,
                "question": request.question,
                "as_of": request.as_of,
                "decision_deadline": request.decision_deadline,
                "objective": request.objective,
                "budget_usd": request.budget_usd,
                "secondary_guardrail": {
                    "metric": request.secondary_metric,
                    "operator": request.secondary_operator,
                    "limit_pct": request.secondary_limit_pct,
                },
                "brief_title": brief.title,
                "brief_about": brief.about,
                "parsed_directives": request.directives.model_dump(mode="json"),
                "locked_allocations": [a.model_dump(mode="json") for a in baseline_plan.allocations_json],
                "locked_unallocated_budget_usd": baseline_plan.unallocated_budget_usd,
                "locked_decision_metrics": [m.model_dump(mode="json") for m in baseline_plan.decision_metrics_json],
                "what_if_findings": [w.model_dump(mode="json") for w in optimization.what_if_findings],
                "rejected_candidates": [r.model_dump(mode="json") for r in optimization.rejected_candidates],
                "rag_chunks": self.summarize_rag_context(rag_result, as_of=request.as_of),
                "creative_recommendations": [r.model_dump(mode="json") for r in grounded_recs],
                "allowed_source_ids": allowed_ids,
                "excluded_post_cutoff_ids": sorted(excluded_ids),
            }
            prompt = (
                "Produce an advisory CampaignReasoning JSON response for the following verified pre-cutoff bundle.\n"
                "Do NOT modify locked_allocations, locked_unallocated_budget_usd, or locked_decision_metrics.\n"
                f"Context JSON:\n{json.dumps(deterministic_snapshot)}"
            )
            try:
                payload = self.gemini.generate_structured(
                    prompt=prompt,
                    response_model=_GeminiReasoningPayload,
                    system_instruction=_REASONING_SYSTEM_PROMPT,
                    model_name=self.gemini.config.reasoning_model,
                    operation="campaign_reasoning",
                )
                claim_issues = self._validate_gemini_narrative(
                    payload=payload,
                    request=request,
                    brief=brief,
                    evidence=evidence,
                    confidence_report=confidence_report,
                    optimization=optimization,
                    rag_result=rag_result,
                    creative_output=creative_output,
                )
                if claim_issues:
                    warnings.extend(claim_issues)
                    warnings.append(
                        "Rejected unsupported Gemini claims; activated deterministic fallback reasoning."
                    )
                else:
                    # Merge verified Gemini evidence refs with deterministic baseline provenance.
                    valid_refs = list(payload.evidence_refs)
                    seen_sids = {r.source_id for r in valid_refs}
                    for base_ref in baseline_plan.evidence_refs_json:
                        if base_ref.source_id not in seen_sids:
                            seen_sids.add(base_ref.source_id)
                            valid_refs.append(base_ref)

                    # Measured facts ALWAYS come exclusively from deterministic Python.
                    det_measured, det_projections = self._build_deterministic_facts_and_projections(
                        request=request,
                        confidence_report=confidence_report,
                        optimization=optimization,
                        creative_output=creative_output,
                    )
                    merged_projections = list(det_projections)
                    seen_proj = set(merged_projections)
                    for item in payload.projections_and_assumptions:
                        cleaned = item.strip()
                        if cleaned and cleaned not in seen_proj:
                            seen_proj.add(cleaned)
                            merged_projections.append(cleaned)

                    reasoning = CampaignReasoningOutput(
                        case_id=request.case_id,
                        as_of=request.as_of,
                        interpreted_requirements=payload.interpreted_requirements,
                        rag_evidence_summary=payload.rag_evidence_summary,
                        measured_facts=det_measured,
                        projections_and_assumptions=merged_projections,
                        recommendation_explanation=payload.recommendation_explanation,
                        evidence_refs=valid_refs,
                        used_fallback=False,
                        warnings=warnings,
                    )
            except GeminiClientError as exc:
                warnings.append(f"Gemini campaign reasoning fallback activated: {exc}")

        if reasoning is None:
            reasoning = self._build_deterministic_reasoning(
                request=request,
                brief=brief,
                evidence=evidence,
                confidence_report=confidence_report,
                optimization=optimization,
                rag_result=rag_result,
                creative_output=creative_output,
                fallback_plan=baseline_plan,
                warnings=warnings,
                used_fallback=True,
            )

        # Merge creative evidence_refs safely.
        combined_refs = list(reasoning.evidence_refs)
        seen_ref_ids = {r.source_id for r in combined_refs}
        if creative_output:
            for cref in creative_output.evidence_refs:
                if (
                    cref.source_id not in seen_ref_ids
                    and cref.source_id not in excluded_ids
                    and evidence.registry.is_valid_citation(cref.source_id)
                ):
                    seen_ref_ids.add(cref.source_id)
                    combined_refs.append(cref)

        # Strict Decision Boundary: ALWAYS lock allocations_json, unallocated_budget_usd,
        # and decision_metrics_json to the deterministic Python baseline_plan.
        candidate_plan = CaseOutputPlan(
            case_id=baseline_plan.case_id,
            allocations_json=baseline_plan.allocations_json,
            unallocated_budget_usd=baseline_plan.unallocated_budget_usd,
            decision_metrics_json=baseline_plan.decision_metrics_json,
            creative_recommendations_json=grounded_recs,
            comparisons_json=grounded_comparisons,
            evidence_refs_json=combined_refs,
            rationale=reasoning.recommendation_explanation,
        )

        # Final deterministic gatekeeper: RiskAndConstraintValidator verifies or falls back cleanly.
        validation = RiskAndConstraintValidator.validate_or_fallback(
            raw_plan=candidate_plan,
            request=request,
            evidence=evidence,
            report=confidence_report,
            optimization=optimization,
        )
        assert validation.validated_plan is not None
        return GroundedPlanAssemblyResult(
            reasoning=reasoning,
            validation=validation,
            plan=validation.validated_plan,
        )
