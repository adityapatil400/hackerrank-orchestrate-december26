"""Deterministic Risk & Constraint Validation Engine for GrowthOrbit AI (Stage 3C)."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from tools.confidence_engine import CandidateConfidenceRecord, ConfidenceAssessmentReport
from tools.evidence_retriever import RetrievedCaseEvidence
from tools.optimizer import OptimizationResult
from tools.request_parser import MarketingRequestRecord


class ScopeRef(BaseModel):
    scope_id: str = Field(min_length=1)


class AllocationItem(BaseModel):
    ad_variant_id: str = Field(min_length=1)
    scope: ScopeRef
    allocation_usd: float | int = Field(ge=0)


class OutputPrimaryMetric(BaseModel):
    name: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    value: float | int | None
    unit: Literal["USD", "count"]
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class OutputSecondaryMetric(BaseModel):
    name: str = Field(min_length=1)
    value: float | None
    unit: Literal["percent"]
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: bool | None


class DecisionMetricItem(BaseModel):
    ad_variant_id: str = Field(min_length=1)
    scope: ScopeRef
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary: OutputPrimaryMetric
    secondary: OutputSecondaryMetric


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: str | None
    element: str = Field(min_length=1)
    proposed_change: str = Field(min_length=1)
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None
    arms: list[str] = Field(min_length=1)
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    @model_validator(mode="after")
    def _validate_status_fields(self) -> "ComparisonItem":
        if self.status == "analyzed":
            if not self.comparison_id:
                raise ValueError("Analyzed comparison must include comparison_id.")
            if not self.finding or not self.finding.strip():
                raise ValueError("Analyzed comparison must include finding.")
        else:
            if self.comparison_id is not None:
                raise ValueError("Proposed comparison must have comparison_id=None.")
            if not self.decision_rule or not self.decision_rule.strip():
                raise ValueError("Proposed comparison must include decision_rule.")
        return self


class EvidenceRefItem(BaseModel):
    source_id: str = Field(min_length=1)
    detail: str = Field(min_length=1)


class CaseOutputPlan(BaseModel):
    """Exact official 8-column output.csv contract for a single marketing request."""

    case_id: str = Field(min_length=1)
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float | int = Field(ge=0)
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str = Field(min_length=1)

    @staticmethod
    def _compact_json(items: list[BaseModel]) -> str:
        payload = [item.model_dump(exclude_none=False) for item in items]
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def to_csv_row(self) -> dict[str, Any]:
        """Serialize into the exact 8-column compact single-line JSON CSV row."""
        def _dump_list(items: list[BaseModel], drop_optional_nulls: bool = False) -> str:
            if drop_optional_nulls:
                payload = []
                for item in items:
                    d = item.model_dump()
                    # Keep required nullable fields (e.g. ad_variant_id, comparison_id)
                    # while omitting unset optional metadata keys cleanly.
                    cleaned = {}
                    for k, v in d.items():
                        if v is not None or k in {"ad_variant_id", "comparison_id", "value", "meets_limit"}:
                            cleaned[k] = v
                    payload.append(cleaned)
                return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            return json.dumps(
                [item.model_dump() for item in items],
                ensure_ascii=False,
                separators=(",", ":"),
            )

        return {
            "case_id": self.case_id,
            "allocations_json": _dump_list(self.allocations_json),
            "unallocated_budget_usd": self.unallocated_budget_usd,
            "decision_metrics_json": _dump_list(self.decision_metrics_json, drop_optional_nulls=True),
            "creative_recommendations_json": _dump_list(
                self.creative_recommendations_json, drop_optional_nulls=True
            ),
            "comparisons_json": _dump_list(self.comparisons_json, drop_optional_nulls=True),
            "evidence_refs_json": _dump_list(self.evidence_refs_json),
            "rationale": self.rationale,
        }


class ValidationIssue(BaseModel):
    """Specific deterministic rejection or warning detail."""

    code: str
    severity: Literal["error", "warning"] = "error"
    message: str
    ad_variant_id: str | None = None
    scope_id: str | None = None
    source_id: str | None = None


class ValidationResult(BaseModel):
    """Result returned by RiskAndConstraintValidator."""

    case_id: str
    passed: bool
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    used_fallback: bool = False
    validated_plan: CaseOutputPlan | None = None


class RiskAndConstraintValidator:
    """Deterministic gatekeeper enforcing all budget, cap, cutoff, provenance, and schema rules."""

    CSV_HEADER: tuple[str, ...] = (
        "case_id",
        "allocations_json",
        "unallocated_budget_usd",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
        "rationale",
    )

    @staticmethod
    def _clean_number(value: float) -> float | int:
        rounded = round(value, 2)
        if abs(rounded - round(rounded)) < 1e-6:
            return int(round(rounded))
        return rounded

    @classmethod
    def parse_raw_plan(cls, raw: dict[str, Any] | CaseOutputPlan) -> CaseOutputPlan:
        """Parse and strictly validate a raw dict/CSV-like payload or CaseOutputPlan."""
        if isinstance(raw, CaseOutputPlan):
            return CaseOutputPlan.model_validate(raw.model_dump())

        normalized = dict(raw)
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            val = normalized.get(col)
            if isinstance(val, str):
                parsed = json.loads(val)
                if not isinstance(parsed, list):
                    raise ValueError(f"{col} must decode to a JSON array.")
                normalized[col] = parsed
            elif not isinstance(val, list):
                raise ValueError(f"{col} must be a list or JSON array string.")

        return CaseOutputPlan.model_validate(normalized)

    @classmethod
    def validate_plan(
        cls,
        *,
        raw_plan: dict[str, Any] | CaseOutputPlan,
        request: MarketingRequestRecord,
        evidence: RetrievedCaseEvidence,
        report: ConfidenceAssessmentReport,
    ) -> ValidationResult:
        """Run all 11 deterministic validation checks against a proposed CaseOutputPlan."""
        errors: list[ValidationIssue] = []
        warnings: list[ValidationIssue] = []

        try:
            plan = cls.parse_raw_plan(raw_plan)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            errors.append(
                ValidationIssue(
                    code="INVALID_OUTPUT_SCHEMA",
                    message=f"Schema or JSON validation failed: {exc}",
                )
            )
            return ValidationResult(
                case_id=request.case_id,
                passed=False,
                errors=errors,
                warnings=warnings,
            )

        if plan.case_id != request.case_id:
            errors.append(
                ValidationIssue(
                    code="CASE_ID_MISMATCH",
                    message=f"Plan case_id '{plan.case_id}' != request case_id '{request.case_id}'.",
                )
            )

        # 1. Budget conservation check.
        total_alloc = sum(float(a.allocation_usd) for a in plan.allocations_json)
        unalloc = float(plan.unallocated_budget_usd)
        if abs((total_alloc + unalloc) - request.budget_usd) > 1e-6:
            errors.append(
                ValidationIssue(
                    code="BUDGET_CONSERVATION_VIOLATION",
                    message=(
                        f"Allocated ({total_alloc}) + unallocated ({unalloc}) = "
                        f"{total_alloc + unalloc} != request budget ({request.budget_usd})."
                    ),
                )
            )
        if total_alloc > request.budget_usd + 1e-6:
            errors.append(
                ValidationIssue(
                    code="BUDGET_OVERFLOW",
                    message=f"Total allocation ({total_alloc}) exceeds budget ({request.budget_usd}).",
                )
            )

        # Index candidates by (ad_variant_id, scope_id) and resolve caps deterministically.
        cands_by_pair: dict[tuple[str, str], list[CandidateConfidenceRecord]] = {}
        scope_caps: dict[str, float] = {}
        ad_scope_caps: dict[tuple[str, str], float] = {}
        for c in report.candidates:
            pair = (c.ad_variant_id, c.scope_id)
            cands_by_pair.setdefault(pair, []).append(c)
            if c.scope_max_spend_usd is not None:
                if c.scope_id not in scope_caps:
                    scope_caps[c.scope_id] = c.scope_max_spend_usd
                else:
                    scope_caps[c.scope_id] = min(scope_caps[c.scope_id], c.scope_max_spend_usd)
            if c.ad_limit_max_spend_usd is not None:
                if pair not in ad_scope_caps:
                    ad_scope_caps[pair] = c.ad_limit_max_spend_usd
                else:
                    ad_scope_caps[pair] = min(ad_scope_caps[pair], c.ad_limit_max_spend_usd)

        # 2-7. Validate every proposed allocation item.
        seen_alloc_pairs: set[tuple[str, str]] = set()
        alloc_by_pair: dict[tuple[str, str], float] = {}
        alloc_by_scope: dict[str, float] = {}

        for alloc in plan.allocations_json:
            aid = alloc.ad_variant_id
            sid = alloc.scope.scope_id
            amt = float(alloc.allocation_usd)
            pair = (aid, sid)

            if pair in seen_alloc_pairs:
                errors.append(
                    ValidationIssue(
                        code="DUPLICATE_ALLOCATION",
                        ad_variant_id=aid,
                        scope_id=sid,
                        message=f"Duplicate allocation entry for ({aid}, {sid}).",
                    )
                )
            seen_alloc_pairs.add(pair)
            alloc_by_pair[pair] = alloc_by_pair.get(pair, 0.0) + amt
            alloc_by_scope[sid] = alloc_by_scope.get(sid, 0.0) + amt

            matching = cands_by_pair.get(pair, [])
            if not matching:
                errors.append(
                    ValidationIssue(
                        code="UNKNOWN_CANDIDATE",
                        ad_variant_id=aid,
                        scope_id=sid,
                        message=f"Proposed ({aid}, {sid}) has no matching pre-cutoff delivery evidence.",
                    )
                )
                continue

            fundable_matches = [c for c in matching if c.is_fundable]
            if not fundable_matches:
                reasons = sorted({r for c in matching for r in c.blocking_reasons})
                code = "CANDIDATE_NOT_FUNDABLE"
                if "scope_ineligible" in reasons:
                    code = "INELIGIBLE_PLACEMENT"
                elif any("pending" in r for r in reasons):
                    code = "PENDING_EVIDENCE_BLOCKED"
                elif any("limit_failed" in r for r in reasons):
                    code = "SECONDARY_GUARDRAIL_FAILED"
                elif "spend_cap_zero" in reasons or "remaining_capacity_zero" in reasons:
                    code = "ZERO_SPENDING_CAPACITY"
                errors.append(
                    ValidationIssue(
                        code=code,
                        ad_variant_id=aid,
                        scope_id=sid,
                        message=f"({aid}, {sid}) is blocked from funding: {reasons}",
                    )
                )

            # Check ad-level cap.
            if pair in ad_scope_caps and alloc_by_pair[pair] > ad_scope_caps[pair] + 1e-6:
                errors.append(
                    ValidationIssue(
                        code="AD_CAP_EXCEEDED",
                        ad_variant_id=aid,
                        scope_id=sid,
                        message=(
                            f"Allocation {alloc_by_pair[pair]} for ({aid}, {sid}) exceeds "
                            f"ad-level cap {ad_scope_caps[pair]}."
                        ),
                    )
                )

        # Check scope-level caps across aggregated scope allocations.
        for sid, total_scope_amt in alloc_by_scope.items():
            if sid in scope_caps and total_scope_amt > scope_caps[sid] + 1e-6:
                errors.append(
                    ValidationIssue(
                        code="SCOPE_CAP_EXCEEDED",
                        scope_id=sid,
                        message=(
                            f"Total allocation {total_scope_amt} in scope '{sid}' exceeds "
                            f"scope cap {scope_caps[sid]}."
                        ),
                    )
                )

        # Check shared cap directive.
        if report.shared_cap is not None:
            sc_ads = set(report.shared_cap.ad_ids)
            shared_total = sum(
                float(a.allocation_usd) for a in plan.allocations_json if a.ad_variant_id in sc_ads
            )
            if shared_total > report.shared_cap.max_spend_usd + 1e-6:
                errors.append(
                    ValidationIssue(
                        code="SHARED_CAP_EXCEEDED",
                        message=(
                            f"Combined spend {shared_total} across {sorted(sc_ads)} exceeds "
                            f"shared cap {report.shared_cap.max_spend_usd}."
                        ),
                    )
                )

        # 10. Mutually exclusive reservation alternatives.
        is_reservation = report.full_budget_reservations_only or any(
            c.is_projected_reservation for c in report.candidates
        )
        if is_reservation and len(plan.allocations_json) > 0:
            if len(plan.allocations_json) > 1:
                errors.append(
                    ValidationIssue(
                        code="RESERVATION_NOT_MUTUALLY_EXCLUSIVE",
                        message="Full-budget reservation mode allows at most 1 funded alternative.",
                    )
                )
            elif abs(float(plan.allocations_json[0].allocation_usd) - request.budget_usd) > 1e-6:
                errors.append(
                    ValidationIssue(
                        code="RESERVATION_NOT_FULL_BUDGET",
                        ad_variant_id=plan.allocations_json[0].ad_variant_id,
                        scope_id=plan.allocations_json[0].scope.scope_id,
                        message=(
                            f"Full-budget reservation allocation {plan.allocations_json[0].allocation_usd} "
                            f"must equal request budget {request.budget_usd}."
                        ),
                    )
                )

        # 6 & 11. Verify decision_metrics_json matches deterministic calculations (no fabricated metrics).
        for dm in plan.decision_metrics_json:
            pair = (dm.ad_variant_id, dm.scope.scope_id)
            matching = cands_by_pair.get(pair, [])
            if not matching:
                errors.append(
                    ValidationIssue(
                        code="UNSUPPORTED_DECISION_METRIC",
                        ad_variant_id=dm.ad_variant_id,
                        scope_id=dm.scope.scope_id,
                        message=f"Decision metric for ({dm.ad_variant_id}, {dm.scope.scope_id}) has no pre-cutoff evidence.",
                    )
                )
                continue
            # Match against any matching delivery record for that pair.
            matched_exact = False
            for c in matching:
                prim_ok = (
                    dm.primary.name == c.primary.name
                    and dm.primary.status == c.primary.status
                    and (
                        (dm.primary.value is None and c.primary.value is None)
                        or (
                            dm.primary.value is not None
                            and c.primary.value is not None
                            and abs(float(dm.primary.value) - float(c.primary.value)) <= 0.02
                        )
                    )
                )
                sec_ok = (
                    dm.secondary.name == c.secondary.name
                    and dm.secondary.status == c.secondary.status
                    and dm.secondary.operator == c.secondary.operator
                    and dm.secondary.meets_limit == c.secondary.meets_limit
                    and (
                        (dm.secondary.value is None and c.secondary.value is None)
                        or (
                            dm.secondary.value is not None
                            and c.secondary.value is not None
                            and abs(float(dm.secondary.value) - float(c.secondary.value)) <= 0.02
                        )
                    )
                )
                if prim_ok and sec_ok:
                    matched_exact = True
                    break
            if not matched_exact:
                errors.append(
                    ValidationIssue(
                        code="FABRICATED_OR_MISMATCHED_METRIC",
                        ad_variant_id=dm.ad_variant_id,
                        scope_id=dm.scope.scope_id,
                        message=(
                            f"Decision metric for ({dm.ad_variant_id}, {dm.scope.scope_id}) "
                            "does not match deterministic pre-cutoff calculations."
                        ),
                    )
                )

        # 8 & 9. Provenance existence and strict as_of cutoff enforcement.
        excluded_ids = evidence.registry.excluded_ids()
        for ref in plan.evidence_refs_json:
            sid = ref.source_id
            if sid in excluded_ids:
                prov = evidence.registry.get(sid)
                errors.append(
                    ValidationIssue(
                        code="POST_CUTOFF_EVIDENCE_CITED",
                        source_id=sid,
                        message=(
                            f"Source '{sid}' is excluded by as_of cutoff ({request.as_of}): "
                            f"{prov.exclusion_reason if prov else 'excluded'}."
                        ),
                    )
                )
            elif not evidence.registry.is_valid_citation(sid):
                errors.append(
                    ValidationIssue(
                        code="INVALID_EVIDENCE_SOURCE",
                        source_id=sid,
                        message=f"Source '{sid}' does not exist in retrieved pre-cutoff evidence.",
                    )
                )

        for rec in plan.creative_recommendations_json:
            if rec.ad_variant_id is not None and rec.ad_variant_id not in evidence.ads_by_id:
                errors.append(
                    ValidationIssue(
                        code="UNKNOWN_CREATIVE_AD_ID",
                        ad_variant_id=rec.ad_variant_id,
                        message=f"Creative recommendation references unknown ad '{rec.ad_variant_id}'.",
                    )
                )
            if rec.source_id is not None:
                if rec.source_id in excluded_ids:
                    errors.append(
                        ValidationIssue(
                            code="POST_CUTOFF_EVIDENCE_CITED",
                            source_id=rec.source_id,
                            message=f"Creative recommendation cites post-cutoff source '{rec.source_id}'.",
                        )
                    )
                elif not evidence.registry.is_valid_citation(rec.source_id):
                    errors.append(
                        ValidationIssue(
                            code="INVALID_EVIDENCE_SOURCE",
                            source_id=rec.source_id,
                            message=f"Creative recommendation cites unknown source '{rec.source_id}'.",
                        )
                    )

        for comp in plan.comparisons_json:
            if comp.status == "analyzed" and comp.comparison_id is not None:
                if comp.comparison_id in excluded_ids:
                    errors.append(
                        ValidationIssue(
                            code="POST_CUTOFF_EVIDENCE_CITED",
                            source_id=comp.comparison_id,
                            message=f"Comparison '{comp.comparison_id}' is excluded by as_of cutoff.",
                        )
                    )
                elif not evidence.registry.is_valid_citation(comp.comparison_id):
                    errors.append(
                        ValidationIssue(
                            code="INVALID_EVIDENCE_SOURCE",
                            source_id=comp.comparison_id,
                            message=f"Comparison '{comp.comparison_id}' not found in pre-cutoff evidence.",
                        )
                    )
            if comp.status == "proposed" and comp.estimated_cost_usd is not None:
                if comp.available_for_test_usd is not None and abs(
                    float(comp.available_for_test_usd) - unalloc
                ) > 1e-6:
                    errors.append(
                        ValidationIssue(
                            code="TEST_BUDGET_MISMATCH",
                            message=(
                                f"Proposed test available_for_test_usd ({comp.available_for_test_usd}) "
                                f"!= unallocated_budget_usd ({unalloc})."
                            ),
                        )
                    )
                if comp.fits_budget is not None:
                    expected_fits = float(comp.estimated_cost_usd) <= unalloc + 1e-6
                    if comp.fits_budget != expected_fits:
                        errors.append(
                            ValidationIssue(
                                code="TEST_FEASIBILITY_MISMATCH",
                                message=(
                                    f"Proposed test fits_budget={comp.fits_budget} contradicts "
                                    f"estimated_cost_usd={comp.estimated_cost_usd} vs unalloc={unalloc}."
                                ),
                            )
                        )

        return ValidationResult(
            case_id=request.case_id,
            passed=(len(errors) == 0),
            errors=errors,
            warnings=warnings,
            used_fallback=False,
            validated_plan=plan if len(errors) == 0 else None,
        )

    @classmethod
    def build_fallback_plan(
        cls,
        *,
        request: MarketingRequestRecord,
        evidence: RetrievedCaseEvidence,
        report: ConfidenceAssessmentReport,
        optimization: OptimizationResult,
        errors_triggered: list[ValidationIssue] | None = None,
    ) -> ValidationResult:
        """Construct a guaranteed-valid deterministic fallback CaseOutputPlan."""
        alloc_items = [
            AllocationItem(
                ad_variant_id=a.ad_variant_id,
                scope=ScopeRef(scope_id=a.scope_id),
                allocation_usd=a.allocation_usd,
            )
            for a in optimization.allocations
        ]

        # Include decision metrics for eligible-scope candidates (or all if none eligible).
        metric_candidates = [c for c in report.candidates if c.scope_eligible] or report.candidates
        metric_items = [
            DecisionMetricItem(
                ad_variant_id=c.ad_variant_id,
                scope=ScopeRef(scope_id=c.scope_id),
                spend_usd=c.spend_usd,
                qualifying_outcomes=c.qualifying_outcomes,
                primary=OutputPrimaryMetric(
                    name=c.primary.name,
                    value=c.primary.value,
                    unit=c.primary.unit,
                    status=c.primary.status,
                ),
                secondary=OutputSecondaryMetric(
                    name=c.secondary.name,
                    value=c.secondary.value,
                    unit=c.secondary.unit,
                    status=c.secondary.status,
                    operator=c.secondary.operator,
                    limit=c.secondary.limit,
                    meets_limit=c.secondary.meets_limit,
                ),
            )
            for c in metric_candidates
        ]

        # Build valid pre-cutoff evidence references covering case, scopes, reports, and limits.
        ev_refs: list[EvidenceRefItem] = [
            EvidenceRefItem(
                source_id=request.case_id,
                detail=(
                    f"Objective {request.objective}, budget ${cls._clean_number(request.budget_usd)}, "
                    f"cutoff {request.as_of}, secondary {request.secondary_metric} "
                    f"{request.secondary_operator} {request.secondary_limit_pct}%."
                ),
            )
        ]
        seen_ref_ids: set[str] = {request.case_id}

        for s in evidence.scopes:
            if s.scope_id not in seen_ref_ids and evidence.registry.is_valid_citation(s.scope_id):
                seen_ref_ids.add(s.scope_id)
                cap_desc = f"cap ${cls._clean_number(s.max_spend_usd)}" if s.max_spend_usd is not None else "no scope cap"
                ev_refs.append(
                    EvidenceRefItem(
                        source_id=s.scope_id,
                        detail=f"{'Eligible' if s.eligible == 1 else 'Ineligible'} scope in {s.region or s.country} ({cap_desc}).",
                    )
                )

        for c in metric_candidates:
            for sid, desc in (
                (c.selected_outcome_report_id, f"Qualifying outcome count {c.qualifying_outcomes} for {c.ad_variant_id}."),
                (c.selected_secondary_report_id, f"Secondary {c.secondary.name} status={c.secondary.status}, value={c.secondary.value}."),
                (c.active_limit_id, f"Active ad limit cap={c.ad_limit_max_spend_usd} for {c.ad_variant_id}."),
                (c.delivery_id, f"{c.ad_variant_id} ran with spend ${c.spend_usd}."),
            ):
                if sid and sid not in seen_ref_ids and evidence.registry.is_valid_citation(sid):
                    seen_ref_ids.add(sid)
                    ev_refs.append(EvidenceRefItem(source_id=sid, detail=desc))

        # Deterministic analyzed comparisons when pre-cutoff ab_tests exist.
        comp_items: list[ComparisonItem] = []
        for ab in report.ab_comparisons:
            if not evidence.registry.is_valid_citation(ab.comparison_id):
                continue
            seen_ref_ids.add(ab.comparison_id)
            ev_refs.append(
                EvidenceRefItem(
                    source_id=ab.comparison_id,
                    detail=f"Pre-cutoff A/B comparison across {len(ab.arms)} arms.",
                )
            )
            arm_summaries = [
                f"{arm.arm_id} ({','.join(arm.ad_ids)}): spend ${arm.spend_usd}, "
                f"{arm.primary.name}={arm.primary.value}, "
                f"{arm.secondary.name}={arm.secondary.value}% (meets_limit={arm.secondary.meets_limit})"
                for arm in ab.arms
            ]
            comp_items.append(
                ComparisonItem(
                    status="analyzed",
                    comparison_id=ab.comparison_id,
                    arms=[arm.arm_id for arm in ab.arms],
                    varied=ab.changed_elements[:2] or ["variant difference"],
                    held_fixed=ab.held_fixed_notes[:2] or ["campaign placement parameters"],
                    finding="; ".join(arm_summaries),
                )
            )

        if alloc_items:
            alloc_desc = ", ".join(
                f"{a.ad_variant_id} in {a.scope.scope_id} (${a.allocation_usd})" for a in alloc_items
            )
            rationale = (
                f"Allocated ${cls._clean_number(request.budget_usd - float(optimization.unallocated_budget_usd))} "
                f"across {alloc_desc}, leaving ${optimization.unallocated_budget_usd} unallocated "
                f"under {request.objective} and {request.secondary_metric} "
                f"{request.secondary_operator} {request.secondary_limit_pct}%."
            )
        else:
            rationale = (
                f"Left full ${cls._clean_number(request.budget_usd)} budget unallocated because "
                f"no candidate satisfied eligibility, secondary limit, and cutoff requirements as of {request.as_of}."
            )

        fallback_plan = CaseOutputPlan(
            case_id=request.case_id,
            allocations_json=alloc_items,
            unallocated_budget_usd=optimization.unallocated_budget_usd,
            decision_metrics_json=metric_items,
            creative_recommendations_json=[],
            comparisons_json=comp_items,
            evidence_refs_json=ev_refs,
            rationale=rationale,
        )

        recheck = cls.validate_plan(
            raw_plan=fallback_plan,
            request=request,
            evidence=evidence,
            report=report,
        )
        warnings = list(recheck.warnings)
        if errors_triggered:
            warnings.extend(
                ValidationIssue(
                    code=f"REPAIRED_FROM_{err.code}",
                    severity="warning",
                    message=err.message,
                    ad_variant_id=err.ad_variant_id,
                    scope_id=err.scope_id,
                    source_id=err.source_id,
                )
                for err in errors_triggered
            )
        return ValidationResult(
            case_id=request.case_id,
            passed=recheck.passed,
            errors=recheck.errors,
            warnings=warnings,
            used_fallback=True,
            validated_plan=recheck.validated_plan,
        )

    @classmethod
    def validate_or_fallback(
        cls,
        *,
        raw_plan: dict[str, Any] | CaseOutputPlan,
        request: MarketingRequestRecord,
        evidence: RetrievedCaseEvidence,
        report: ConfidenceAssessmentReport,
        optimization: OptimizationResult,
    ) -> ValidationResult:
        """Validate a proposed plan; deterministically fall back if any constraint fails."""
        result = cls.validate_plan(
            raw_plan=raw_plan,
            request=request,
            evidence=evidence,
            report=report,
        )
        if result.passed:
            return result
        return cls.build_fallback_plan(
            request=request,
            evidence=evidence,
            report=report,
            optimization=optimization,
            errors_triggered=result.errors,
        )
