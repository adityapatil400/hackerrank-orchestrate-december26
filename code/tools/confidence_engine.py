"""Deterministic Evidence Confidence Engine for GrowthOrbit AI (Stage 3A)."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from tools.brief_retriever import CampaignBriefRecord
from tools.evidence_registry import EvidenceRegistry
from tools.evidence_retriever import (
    CaseScopeRecord,
    OutcomeSnapshotRecord,
    RetrievedCaseEvidence,
    SecondarySnapshotRecord,
)
from tools.metric_calculator import (
    ABComparisonMetrics,
    MetricCalculator,
    PrimaryMetricResult,
    SecondaryMetricResult,
)
from tools.request_parser import MarketingRequestRecord, SharedCapDirective


class SecondaryGuardrailCheck(BaseModel):
    """Single evaluated secondary guardrail constraint for a candidate."""

    metric: str
    result: SecondaryMetricResult
    report_id: str | None = None
    is_primary_request_guardrail: bool = True


class CandidateConfidenceRecord(BaseModel):
    """Complete evidence confidence and funding eligibility record for an (ad, scope) pair."""

    delivery_id: str
    ad_variant_id: str
    scope_id: str
    scope_eligible: bool
    spend_usd: float
    qualifying_outcomes: int | None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    all_secondary_checks: list[SecondaryGuardrailCheck] = Field(default_factory=list)
    scope_max_spend_usd: float | None = None
    ad_limit_max_spend_usd: float | None = None
    effective_cap_usd: float | None = None
    remaining_capacity: int | None = None
    remaining_capacity_note: str | None = None
    net_value_mode: str | None = None
    is_projected_reservation: bool = False
    projected_outcomes: int | None = None
    signed_unit_value_usd: float | None = None
    is_fundable: bool
    evidence_status: Literal["confirmed", "projected", "pending", "unavailable", "blocked"]
    blocking_reasons: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    selected_outcome_report_id: str | None = None
    selected_secondary_report_id: str | None = None
    active_limit_id: str | None = None
    provenance_source_ids: list[str] = Field(default_factory=list)


class ConfidenceAssessmentReport(BaseModel):
    """Case-level evidence confidence assessment consumed by the Stage 3B Budget Optimizer."""

    case_id: str
    campaign_id: str
    as_of: str
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    budget_usd: float
    candidates: list[CandidateConfidenceRecord] = Field(default_factory=list)
    fundable_candidates: list[CandidateConfidenceRecord] = Field(default_factory=list)
    blocked_candidates: list[CandidateConfidenceRecord] = Field(default_factory=list)
    ab_comparisons: list[ABComparisonMetrics] = Field(default_factory=list)
    shared_cap: SharedCapDirective | None = None
    full_budget_reservations_only: bool = False
    min_confirmed_outcomes: int | None = None
    extra_secondary_rules: list[str] = Field(default_factory=list)
    request_conditions: list[str] = Field(default_factory=list)
    has_any_fundable: bool = False
    excluded_post_cutoff_ids: list[str] = Field(default_factory=list)
    registry: EvidenceRegistry


class EvidenceConfidenceEngine:
    """Deterministically assesses evidence completeness, guardrails, caveats, and funding eligibility."""

    _ZERO_MISROUTE_RE = re.compile(
        r"zero\s+live-mode\s+misroutes|clean\s+live-mode\s+audit",
        re.IGNORECASE,
    )
    _PREFER_SIGNED_RECON_RE = re.compile(
        r"latest\s+signed\s+seven-day\s+reconciliation.*replaces\s+earlier\s+signed\s+snapshots",
        re.IGNORECASE,
    )
    _ZERO_SETTLED_TEST_RE = re.compile(
        r"only if the current cohort has a settled count of zero",
        re.IGNORECASE,
    )
    _OPERATIONAL_EXPORT_MARKERS = (
        "operational dashboard export",
        "provisional browser-session",
        "dashboard placeholder",
    )

    @classmethod
    def _resolve_outcome_snapshot(
        cls,
        *,
        delivery_id: str,
        success_event: str,
        request_question: str,
        evidence: RetrievedCaseEvidence,
    ) -> tuple[OutcomeSnapshotRecord | None, list[str]]:
        """Select authoritative pre-cutoff outcome snapshot and surface measurement caveats."""
        caveats: list[str] = []
        primary_snap = evidence.outcome_by_delivery.get(delivery_id)
        if primary_snap is None:
            return None, caveats

        md = (primary_snap.measurement_definition or "").strip()
        md_lower = md.lower()

        # Check whether a provisional/operational dashboard export supersedes an earlier signed snapshot.
        is_operational = any(marker in md_lower for marker in cls._OPERATIONAL_EXPORT_MARKERS)
        if is_operational:
            caveats.append(f"Latest snapshot {primary_snap.report_id} caveat: {md}")
            history = [
                h
                for h in evidence.pre_cutoff_outcome_history.get(delivery_id, [])
                if h.event == success_event and h.stage == "outcome"
            ]
            signed_priors = [
                h
                for h in history
                if h.report_id != primary_snap.report_id
                and h.measurement_definition
                and "signed" in h.measurement_definition.lower()
                and not any(m in h.measurement_definition.lower() for m in cls._OPERATIONAL_EXPORT_MARKERS)
            ]
            if signed_priors and (
                cls._PREFER_SIGNED_RECON_RE.search(request_question)
                or "operational dashboard export" in md_lower
            ):
                # history is already sorted reported_on DESC, report_id DESC.
                chosen = signed_priors[0]
                caveats.append(
                    f"Using signed reconciliation {chosen.report_id} (reported {chosen.reported_on}, "
                    f"count={chosen.count}) over operational export {primary_snap.report_id}."
                )
                return chosen, caveats

        if md:
            if "incomplete" in md_lower or "still open" in md_lower or "pending" in md_lower:
                caveats.append(f"Measurement caveat ({primary_snap.report_id}): {md}")

        return primary_snap, caveats

    @classmethod
    def _detect_extra_secondary_rules(
        cls,
        request: MarketingRequestRecord,
        evidence: RetrievedCaseEvidence,
    ) -> list[str]:
        """Detect additional secondary guardrail rules explicitly requested in question prose."""
        rules: list[str] = []
        if cls._ZERO_MISROUTE_RE.search(request.question):
            has_misroute = any(
                snap.metric == "live_mode_misrouting_rate"
                for snaps in evidence.all_secondary_by_delivery.values()
                for snap in snaps
            )
            if has_misroute and request.secondary_metric != "live_mode_misrouting_rate":
                rules.append("live_mode_misrouting_rate<=0.0")
        return rules

    @classmethod
    def _detect_request_conditions(cls, request: MarketingRequestRecord) -> list[str]:
        """Record qualitative request conditions without inventing numeric thresholds."""
        conditions: list[str] = []
        if cls._ZERO_SETTLED_TEST_RE.search(request.question):
            conditions.append("propose_creative_test_only_if_settled_count_is_zero")
        if request.directives.shared_cap is not None:
            sc = request.directives.shared_cap
            conditions.append(
                f"shared_cap:{'+'.join(sc.ad_ids)}<={sc.max_spend_usd}"
            )
        if request.directives.full_budget_reservations_only:
            conditions.append("reservations_are_mutually_exclusive_full_budget_alternatives")
        return conditions

    @classmethod
    def assess(
        cls,
        *,
        request: MarketingRequestRecord,
        evidence: RetrievedCaseEvidence,
        brief: CampaignBriefRecord | None = None,
    ) -> ConfidenceAssessmentReport:
        """Assess every candidate (ad_variant_id, scope_id) deterministically."""
        del brief  # Brief context reserved for downstream reasoning/audit enrichment.
        scopes_by_id: dict[str, CaseScopeRecord] = {s.scope_id: s for s in evidence.scopes}
        extra_rules = cls._detect_extra_secondary_rules(request, evidence)
        request_conditions = cls._detect_request_conditions(request)

        candidates: list[CandidateConfidenceRecord] = []

        for d in evidence.deliveries:
            scope = scopes_by_id[d.scope_id]
            limit = evidence.active_limits.get((d.scope_id, d.ad_id))
            out_snap, caveats = cls._resolve_outcome_snapshot(
                delivery_id=d.delivery_id,
                success_event=request.success_event,
                request_question=request.question,
                evidence=evidence,
            )

            primary, nv_mode, proj_out, unit_val = MetricCalculator.compute_primary(
                request=request,
                ad_id=d.ad_id,
                spend_usd=d.spend_usd,
                outcome_snapshot=out_snap,
                active_limit=limit,
            )

            # Primary requested secondary guardrail.
            sec_snap = evidence.secondary_by_delivery.get(d.delivery_id)
            primary_sec_res = MetricCalculator.compute_secondary(
                metric_name=request.secondary_metric,
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
                snapshot=sec_snap,
            )
            all_sec_checks: list[SecondaryGuardrailCheck] = [
                SecondaryGuardrailCheck(
                    metric=request.secondary_metric,
                    result=primary_sec_res,
                    report_id=sec_snap.report_id if sec_snap else None,
                    is_primary_request_guardrail=True,
                )
            ]

            # Additional secondary guardrails explicitly required by the request.
            deliv_sec_by_metric: dict[str, SecondarySnapshotRecord] = {
                s.metric: s for s in evidence.all_secondary_by_delivery.get(d.delivery_id, [])
            }
            for rule in extra_rules:
                if rule == "live_mode_misrouting_rate<=0.0":
                    extra_snap = deliv_sec_by_metric.get("live_mode_misrouting_rate")
                    extra_res = MetricCalculator.compute_secondary(
                        metric_name="live_mode_misrouting_rate",
                        operator="<=",
                        limit_pct=0.0,
                        snapshot=extra_snap,
                    )
                    all_sec_checks.append(
                        SecondaryGuardrailCheck(
                            metric="live_mode_misrouting_rate",
                            result=extra_res,
                            report_id=extra_snap.report_id if extra_snap else None,
                            is_primary_request_guardrail=False,
                        )
                    )

            scope_cap = scope.max_spend_usd
            limit_cap = limit.max_spend_usd if limit else None
            caps = [c for c in (scope_cap, limit_cap) if c is not None]
            effective_cap = min(caps) if caps else None

            rem_cap = limit.remaining_capacity if limit else None
            rem_cap_note: str | None = None
            if rem_cap is not None and rem_cap > 0:
                rem_cap_note = (
                    f"remaining_capacity={rem_cap} recorded on {limit.limit_id}; "
                    "unit is unverified as USD and not converted."
                )

            reasons: list[str] = []
            if scope.eligible != 1:
                reasons.append("scope_ineligible")

            if primary.status == "pending":
                reasons.append("primary_pending")
            elif primary.status == "unavailable":
                reasons.append("primary_unavailable")

            for chk in all_sec_checks:
                tag = chk.metric if not chk.is_primary_request_guardrail else "secondary"
                if chk.result.status == "pending":
                    reasons.append(f"{tag}_pending")
                elif chk.result.status == "unavailable":
                    reasons.append(f"{tag}_unavailable")
                elif chk.result.meets_limit is False:
                    reasons.append(f"{tag}_limit_failed")

            if effective_cap is not None and effective_cap <= 0:
                reasons.append("spend_cap_zero")
            if rem_cap is not None and rem_cap <= 0:
                reasons.append("remaining_capacity_zero")

            min_out = request.directives.min_confirmed_outcomes
            if min_out is not None:
                if out_snap is None or out_snap.settles_on is not None or out_snap.count is None:
                    reasons.append("below_min_confirmed_outcomes_unsettled")
                elif out_snap.count < min_out:
                    reasons.append(f"below_min_confirmed_outcomes:{out_snap.count}<{min_out}")

            is_proj_res = nv_mode == "reservation_projection"
            if is_proj_res:
                if primary.value is None or primary.value <= 0:
                    reasons.append("non_positive_projected_net_value")
                caveats.append(
                    "Projected full-budget reservation net_value (kept separate from confirmed historical performance)."
                )

            is_fundable = len(reasons) == 0
            if not is_fundable:
                if primary.status == "pending" or any(c.result.status == "pending" for c in all_sec_checks):
                    ev_status: Literal["confirmed", "projected", "pending", "unavailable", "blocked"] = "pending"
                elif primary.status == "unavailable" or any(c.result.status == "unavailable" for c in all_sec_checks):
                    ev_status = "unavailable"
                else:
                    ev_status = "blocked"
            elif is_proj_res:
                ev_status = "projected"
            else:
                ev_status = "confirmed"

            prov_ids = [request.case_id, scope.scope_id, d.ad_id, d.delivery_id]
            if out_snap is not None:
                prov_ids.append(out_snap.report_id)
            for chk in all_sec_checks:
                if chk.report_id is not None:
                    prov_ids.append(chk.report_id)
            if limit is not None:
                prov_ids.append(limit.limit_id)

            # Verify every provenance ID exists and is eligible in the EvidenceRegistry.
            for pid in prov_ids:
                if not evidence.registry.is_valid_citation(pid):
                    raise ValueError(
                        f"Provenance violation in {request.case_id}: '{pid}' is not cutoff-eligible."
                    )

            candidates.append(
                CandidateConfidenceRecord(
                    delivery_id=d.delivery_id,
                    ad_variant_id=d.ad_id,
                    scope_id=d.scope_id,
                    scope_eligible=(scope.eligible == 1),
                    spend_usd=d.spend_usd,
                    qualifying_outcomes=out_snap.count if out_snap else None,
                    primary=primary,
                    secondary=primary_sec_res,
                    all_secondary_checks=all_sec_checks,
                    scope_max_spend_usd=scope_cap,
                    ad_limit_max_spend_usd=limit_cap,
                    effective_cap_usd=effective_cap,
                    remaining_capacity=rem_cap,
                    remaining_capacity_note=rem_cap_note,
                    net_value_mode=nv_mode,
                    is_projected_reservation=is_proj_res,
                    projected_outcomes=proj_out,
                    signed_unit_value_usd=unit_val,
                    is_fundable=is_fundable,
                    evidence_status=ev_status,
                    blocking_reasons=reasons,
                    caveats=caveats,
                    selected_outcome_report_id=out_snap.report_id if out_snap else None,
                    selected_secondary_report_id=sec_snap.report_id if sec_snap else None,
                    active_limit_id=limit.limit_id if limit else None,
                    provenance_source_ids=prov_ids,
                )
            )

        fundable = [c for c in candidates if c.is_fundable]
        blocked = [c for c in candidates if not c.is_fundable]
        ab_comparisons = MetricCalculator.compute_ab_comparisons(request, evidence)

        return ConfidenceAssessmentReport(
            case_id=request.case_id,
            campaign_id=request.campaign_id,
            as_of=request.as_of,
            objective=request.objective,
            budget_usd=request.budget_usd,
            candidates=candidates,
            fundable_candidates=fundable,
            blocked_candidates=blocked,
            ab_comparisons=ab_comparisons,
            shared_cap=request.directives.shared_cap,
            full_budget_reservations_only=request.directives.full_budget_reservations_only,
            min_confirmed_outcomes=request.directives.min_confirmed_outcomes,
            extra_secondary_rules=extra_rules,
            request_conditions=request_conditions,
            has_any_fundable=len(fundable) > 0,
            excluded_post_cutoff_ids=sorted(evidence.registry.excluded_ids()),
            registry=evidence.registry,
        )
