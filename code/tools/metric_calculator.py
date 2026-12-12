"""Deterministic metric calculator for primary, secondary, net_value, and A/B metrics."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, Field

from tools.evidence_retriever import (
    ABTestRowRecord,
    AdLimitRecord,
    CaseScopeRecord,
    DeliveryRecord,
    OutcomeSnapshotRecord,
    RetrievedCaseEvidence,
    SecondarySnapshotRecord,
)
from tools.request_parser import MarketingRequestRecord

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class PrimaryMetricResult(BaseModel):
    name: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    value: float | int | None
    unit: Literal["USD", "count"]
    status: MetricStatus


class SecondaryMetricResult(BaseModel):
    name: str
    value: float | None
    unit: Literal["percent"]
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None


class CandidateMetricEvaluation(BaseModel):
    """Deterministic evaluation for a single (delivery_id, ad_id, scope_id)."""

    delivery_id: str
    ad_variant_id: str
    scope_id: str
    scope_eligible: bool
    spend_usd: float
    qualifying_outcomes: int | None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    effective_cap_usd: float | None
    remaining_capacity: int | None
    net_value_mode: str | None = None
    projected_outcomes: int | None = None
    signed_unit_value_usd: float | None = None
    is_fundable: bool
    blocking_reasons: list[str] = Field(default_factory=list)
    measurement_definition: str | None = None


class ABArmMetrics(BaseModel):
    arm_id: str
    delivery_ids: list[str]
    ad_ids: list[str]
    spend_usd: float
    qualifying_outcomes: int | None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    has_pending: bool


class ABComparisonMetrics(BaseModel):
    comparison_id: str
    arms: list[ABArmMetrics]
    changed_elements: list[str]
    held_fixed_notes: list[str]
    assignment_methods: list[str]
    reported_on: str


class MetricCalculator:
    """Pure deterministic metric calculations across all challenge objectives and limits."""

    _LIMIT_CONTRIB_RE = re.compile(
        r"Contribution is \$(\d+(?:\.\d+)?)\s+per qualifying",
        re.IGNORECASE,
    )

    @classmethod
    def extract_signed_contribution_from_limit(cls, limit: AdLimitRecord | None) -> float | None:
        """Extract signed per-order contribution from ad_limits.reason when present."""
        if limit is None:
            return None
        match = cls._LIMIT_CONTRIB_RE.search(limit.reason)
        return float(match.group(1)) if match else None

    @classmethod
    def compute_secondary(
        cls,
        *,
        metric_name: str,
        operator: Literal["<=", ">="],
        limit_pct: float,
        snapshot: SecondarySnapshotRecord | None,
    ) -> SecondaryMetricResult:
        """Compute secondary percentage and check <= or >= constraint."""
        if snapshot is None:
            return SecondaryMetricResult(
                name=metric_name,
                value=None,
                unit="percent",
                status="unavailable",
                operator=operator,
                limit=limit_pct,
                meets_limit=None,
            )
        if snapshot.settles_on is not None or snapshot.numerator is None:
            return SecondaryMetricResult(
                name=metric_name,
                value=None,
                unit="percent",
                status="pending",
                operator=operator,
                limit=limit_pct,
                meets_limit=None,
                numerator=snapshot.numerator,
                denominator=snapshot.denominator,
            )
        if snapshot.denominator is None or snapshot.denominator == 0:
            return SecondaryMetricResult(
                name=metric_name,
                value=None,
                unit="percent",
                status="unavailable",
                operator=operator,
                limit=limit_pct,
                meets_limit=None,
                numerator=snapshot.numerator,
                denominator=snapshot.denominator,
            )

        rate = round(100.0 * snapshot.numerator / snapshot.denominator, 2)
        meets = (rate <= limit_pct) if operator == "<=" else (rate >= limit_pct)
        return SecondaryMetricResult(
            name=metric_name,
            value=rate,
            unit="percent",
            status="confirmed",
            operator=operator,
            limit=limit_pct,
            meets_limit=meets,
            numerator=snapshot.numerator,
            denominator=snapshot.denominator,
        )

    @classmethod
    def compute_primary(
        cls,
        *,
        request: MarketingRequestRecord,
        ad_id: str,
        spend_usd: float,
        outcome_snapshot: OutcomeSnapshotRecord | None,
        active_limit: AdLimitRecord | None = None,
    ) -> tuple[PrimaryMetricResult, str | None, int | None, float | None]:
        """Compute primary metric across cost_per_outcome, max_confirmed_outcomes, and 3 net_value modes."""
        obj = request.objective
        if outcome_snapshot is None:
            unit: Literal["USD", "count"] = "count" if obj == "max_confirmed_outcomes" else "USD"
            return (
                PrimaryMetricResult(name=obj, value=None, unit=unit, status="unavailable"),
                None,
                None,
                None,
            )
        if outcome_snapshot.settles_on is not None or outcome_snapshot.count is None:
            unit = "count" if obj == "max_confirmed_outcomes" else "USD"
            return (
                PrimaryMetricResult(name=obj, value=None, unit=unit, status="pending"),
                None,
                None,
                None,
            )

        count = outcome_snapshot.count

        if obj == "max_confirmed_outcomes":
            return (
                PrimaryMetricResult(
                    name="max_confirmed_outcomes",
                    value=count,
                    unit="count",
                    status="confirmed",
                ),
                None,
                None,
                None,
            )

        if obj == "cost_per_outcome":
            if count == 0:
                return (
                    PrimaryMetricResult(
                        name="cost_per_outcome",
                        value=None,
                        unit="USD",
                        status="unavailable",
                    ),
                    None,
                    None,
                    None,
                )
            return (
                PrimaryMetricResult(
                    name="cost_per_outcome",
                    value=round(spend_usd / count, 2),
                    unit="USD",
                    status="confirmed",
                ),
                None,
                None,
                None,
            )

        # Objective == "net_value": handle all 3 verified modes.
        # Mode 1: uniform outcome_value_usd on request.
        if request.outcome_value_usd is not None:
            val = round(count * request.outcome_value_usd - spend_usd, 2)
            return (
                PrimaryMetricResult(name="net_value", value=val, unit="USD", status="confirmed"),
                "uniform_outcome_value",
                None,
                request.outcome_value_usd,
            )

        # Mode 2: per-ad signed contribution stated in question.
        if ad_id in request.directives.question_ad_contributions:
            unit_val = request.directives.question_ad_contributions[ad_id]
            val = round(count * unit_val - spend_usd, 2)
            return (
                PrimaryMetricResult(name="net_value", value=val, unit="USD", status="confirmed"),
                "question_per_ad_contribution",
                None,
                unit_val,
            )

        # Mode 3: full-budget reservation projection with incentive_cost_usd + ad_limits.reason.
        limit_contrib = cls.extract_signed_contribution_from_limit(active_limit)
        if limit_contrib is not None and request.incentive_cost_usd is not None:
            if spend_usd <= 0:
                return (
                    PrimaryMetricResult(name="net_value", value=None, unit="USD", status="unavailable"),
                    "reservation_projection",
                    None,
                    limit_contrib,
                )
            reservation_price = request.budget_usd
            proj_outcomes = math.floor(reservation_price * (count / spend_usd))
            net_unit = limit_contrib - request.incentive_cost_usd
            proj_net = round(proj_outcomes * net_unit - reservation_price, 2)
            return (
                PrimaryMetricResult(name="net_value", value=proj_net, unit="USD", status="projected"),
                "reservation_projection",
                proj_outcomes,
                limit_contrib,
            )

        return (
            PrimaryMetricResult(name="net_value", value=None, unit="USD", status="unavailable"),
            None,
            None,
            None,
        )

    @classmethod
    def evaluate_case_deliveries(
        cls,
        request: MarketingRequestRecord,
        evidence: RetrievedCaseEvidence,
    ) -> list[CandidateMetricEvaluation]:
        """Evaluate every retrieved case delivery deterministically."""
        scopes_by_id: dict[str, CaseScopeRecord] = {s.scope_id: s for s in evidence.scopes}
        results: list[CandidateMetricEvaluation] = []

        for d in evidence.deliveries:
            scope = scopes_by_id[d.scope_id]
            limit = evidence.active_limits.get((d.scope_id, d.ad_id))
            out_snap = evidence.outcome_by_delivery.get(d.delivery_id)
            sec_snap = evidence.secondary_by_delivery.get(d.delivery_id)

            primary, nv_mode, proj_out, unit_val = cls.compute_primary(
                request=request,
                ad_id=d.ad_id,
                spend_usd=d.spend_usd,
                outcome_snapshot=out_snap,
                active_limit=limit,
            )
            secondary = cls.compute_secondary(
                metric_name=request.secondary_metric,
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
                snapshot=sec_snap,
            )

            caps = [c for c in (scope.max_spend_usd, limit.max_spend_usd if limit else None) if c is not None]
            effective_cap = min(caps) if caps else None
            rem_cap = limit.remaining_capacity if limit else None

            reasons: list[str] = []
            if scope.eligible != 1:
                reasons.append("scope_ineligible")
            if primary.status == "pending":
                reasons.append("primary_pending")
            elif primary.status == "unavailable":
                reasons.append("primary_unavailable")
            if secondary.status == "pending":
                reasons.append("secondary_pending")
            elif secondary.status == "unavailable":
                reasons.append("secondary_unavailable")
            elif secondary.meets_limit is False:
                reasons.append("secondary_limit_failed")
            if effective_cap is not None and effective_cap <= 0:
                reasons.append("spend_cap_zero")
            if rem_cap is not None and rem_cap <= 0:
                reasons.append("remaining_capacity_zero")
            if (
                request.directives.min_confirmed_outcomes is not None
                and (out_snap is None or out_snap.count is None or out_snap.count < request.directives.min_confirmed_outcomes)
            ):
                reasons.append("below_min_confirmed_outcomes")
            if nv_mode == "reservation_projection" and primary.value is not None and primary.value <= 0:
                reasons.append("non_positive_projected_net_value")

            results.append(
                CandidateMetricEvaluation(
                    delivery_id=d.delivery_id,
                    ad_variant_id=d.ad_id,
                    scope_id=d.scope_id,
                    scope_eligible=(scope.eligible == 1),
                    spend_usd=d.spend_usd,
                    qualifying_outcomes=out_snap.count if out_snap else None,
                    primary=primary,
                    secondary=secondary,
                    effective_cap_usd=effective_cap,
                    remaining_capacity=rem_cap,
                    net_value_mode=nv_mode,
                    projected_outcomes=proj_out,
                    signed_unit_value_usd=unit_val,
                    is_fundable=(len(reasons) == 0),
                    blocking_reasons=reasons,
                    measurement_definition=out_snap.measurement_definition if out_snap else None,
                )
            )
        return results

    @classmethod
    def compute_ab_comparisons(
        cls,
        request: MarketingRequestRecord,
        evidence: RetrievedCaseEvidence,
    ) -> list[ABComparisonMetrics]:
        """Pool multi-delivery arms and compute primary/secondary metrics per comparison."""
        if not evidence.ab_test_rows:
            return []

        deliv_by_id: dict[str, DeliveryRecord] = {d.delivery_id: d for d in evidence.deliveries}
        by_comp: dict[str, list[ABTestRowRecord]] = {}
        for row in evidence.ab_test_rows:
            by_comp.setdefault(row.comparison_id, []).append(row)

        comparisons: list[ABComparisonMetrics] = []
        for comp_id, rows in sorted(by_comp.items()):
            by_arm: dict[str, list[ABTestRowRecord]] = {}
            for r in rows:
                by_arm.setdefault(r.arm_id, []).append(r)

            arm_metrics: list[ABArmMetrics] = []
            for arm_id, arm_rows in sorted(by_arm.items()):
                d_ids = [r.delivery_id for r in arm_rows]
                ad_ids = sorted({deliv_by_id[did].ad_id for did in d_ids if did in deliv_by_id})
                total_spend = round(sum(deliv_by_id[did].spend_usd for did in d_ids if did in deliv_by_id), 2)

                out_snaps = [evidence.outcome_by_delivery.get(did) for did in d_ids]
                sec_snaps = [evidence.secondary_by_delivery.get(did) for did in d_ids]

                out_pending = any(s is None or s.settles_on is not None or s.count is None for s in out_snaps)
                pooled_out = None if out_pending else sum(s.count for s in out_snaps if s and s.count is not None)
                pooled_out_snap = (
                    OutcomeSnapshotRecord(
                        report_id="pooled",
                        delivery_id="pooled",
                        event=request.success_event,
                        stage="outcome",
                        count=pooled_out,
                        reported_on=request.as_of,
                        settles_on="pending" if out_pending else None,
                    )
                    if out_snaps
                    else None
                )
                primary, _, _, _ = cls.compute_primary(
                    request=request,
                    ad_id=ad_ids[0] if len(ad_ids) == 1 else "",
                    spend_usd=total_spend,
                    outcome_snapshot=pooled_out_snap,
                )

                sec_pending = any(
                    s is None or s.settles_on is not None or s.numerator is None or s.denominator is None
                    for s in sec_snaps
                )
                if not sec_snaps or any(s is None for s in sec_snaps):
                    pooled_sec_snap = None
                elif sec_pending:
                    pooled_sec_snap = SecondarySnapshotRecord(
                        report_id="pooled",
                        delivery_id="pooled",
                        metric=request.secondary_metric,
                        numerator=None,
                        denominator=sum(s.denominator for s in sec_snaps if s and s.denominator is not None),
                        window_days=max(s.window_days for s in sec_snaps if s),
                        reported_on=request.as_of,
                        settles_on="pending",
                    )
                else:
                    pooled_sec_snap = SecondarySnapshotRecord(
                        report_id="pooled",
                        delivery_id="pooled",
                        metric=request.secondary_metric,
                        numerator=sum(s.numerator for s in sec_snaps if s and s.numerator is not None),
                        denominator=sum(s.denominator for s in sec_snaps if s and s.denominator is not None),
                        window_days=max(s.window_days for s in sec_snaps if s),
                        reported_on=request.as_of,
                        settles_on=None,
                    )

                secondary = cls.compute_secondary(
                    metric_name=request.secondary_metric,
                    operator=request.secondary_operator,
                    limit_pct=request.secondary_limit_pct,
                    snapshot=pooled_sec_snap,
                )

                arm_metrics.append(
                    ABArmMetrics(
                        arm_id=arm_id,
                        delivery_ids=d_ids,
                        ad_ids=ad_ids,
                        spend_usd=total_spend,
                        qualifying_outcomes=pooled_out,
                        primary=primary,
                        secondary=secondary,
                        has_pending=(out_pending or sec_pending),
                    )
                )

            comparisons.append(
                ABComparisonMetrics(
                    comparison_id=comp_id,
                    arms=arm_metrics,
                    changed_elements=sorted({r.changed_element for r in rows}),
                    held_fixed_notes=sorted({r.held_fixed for r in rows}),
                    assignment_methods=[r.assignment_method for r in rows],
                    reported_on=max(r.reported_on for r in rows),
                )
            )
        return comparisons
