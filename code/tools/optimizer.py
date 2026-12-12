"""Deterministic Budget Optimization Engine and What-If Simulator (Stage 3B)."""

from __future__ import annotations

import math
import re
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import Bounds, LinearConstraint, milp

from tools.confidence_engine import CandidateConfidenceRecord, ConfidenceAssessmentReport
from tools.request_parser import MarketingRequestRecord


class AllocationDecision(BaseModel):
    """Single recommended placement spend allocation."""

    ad_variant_id: str
    scope_id: str
    delivery_id: str
    delivery_ids: list[str] = Field(default_factory=list)
    allocation_usd: float | int
    expected_outcomes: float | None = None
    expected_net_value_usd: float | None = None
    primary_metric_value: float | int | None = None
    secondary_metric_value: float | None = None


class RejectedCandidate(BaseModel):
    """Candidate excluded from allocation with explicit deterministic reasons."""

    ad_variant_id: str
    scope_id: str
    delivery_id: str
    reasons: list[str]


class WhatIfFinding(BaseModel):
    """Deterministic counterfactual result for an explicitly requested scenario."""

    scenario_type: Literal[
        "additional_failure_rate",
        "max_tolerated_failures",
        "credited_outcome_reversal",
        "pending_variant_breakeven",
    ]
    ad_variant_id: str
    scope_id: str
    delivery_id: str | None = None
    summary: str
    baseline_value: float | int | None = None
    simulated_value: float | int | None = None
    passes_limit_after_change: bool | None = None
    would_beat_winner: bool | None = None
    unit: str


class OptimizationResult(BaseModel):
    """Complete deterministic output from BudgetOptimizationEngine."""

    case_id: str
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    budget_usd: float
    allocations: list[AllocationDecision] = Field(default_factory=list)
    unallocated_budget_usd: float | int
    objective_value: float | None = None
    constraints_applied: list[str] = Field(default_factory=list)
    rejected_candidates: list[RejectedCandidate] = Field(default_factory=list)
    what_if_findings: list[WhatIfFinding] = Field(default_factory=list)
    solver_notes: list[str] = Field(default_factory=list)


class WhatIfSimulator:
    """Computes deterministic counterfactuals ONLY for scenarios explicitly asked in question."""

    _ADDITIONAL_FAILURE_RE = re.compile(
        r"one\s+additional\s+(?:return|failure|rejection|uninstall|cancellation)"
        r"|additional\s+(?:return|failure)\s+in\s+the\s+same\s+cohort"
        r"|one\s+(?:of\s+the\s+currently\s+\w+\s+\w+\s+failed|fewer\s+\w+).*cohort\s+size\s+held\s+fixed",
        re.IGNORECASE,
    )
    _MAX_TOLERATED_RE = re.compile(
        r"(?:largest|maximum|max)\s+number\s+of\s+.+?(?:could\s+)?tolerate\s+under\s+the\s+limit",
        re.IGNORECASE,
    )
    _REVERSAL_IMPACT_RE = re.compile(
        r"dollar\s+impact\s+if\s+one\s+credited\s+order\s+were\s+reversed"
        r"|if\s+one\s+credited\s+(?:order|unit)\s+were\s+reversed",
        re.IGNORECASE,
    )
    _PENDING_BREAKEVEN_RE = re.compile(
        r"whether\s+.+?pending\s+variant\s+would\s+beat\s+it"
        r"|if\s+that\s+variant\s+cleared\s+the\s+"
        r"|if\s+.+?pending\s+review\s+clears",
        re.IGNORECASE,
    )

    @classmethod
    def simulate(
        cls,
        *,
        request: MarketingRequestRecord,
        report: ConfidenceAssessmentReport,
        allocations: list[AllocationDecision],
    ) -> list[WhatIfFinding]:
        """Run only the What-If scenarios explicitly requested by question text."""
        q = request.question
        findings: list[WhatIfFinding] = []
        funded_delivery_ids = sorted(
            {did for a in allocations for did in (a.delivery_ids or [a.delivery_id])}
        )
        cand_by_delivery = {c.delivery_id: c for c in report.candidates}

        # 1. Additional failure / return stress test on funded deliveries.
        if cls._ADDITIONAL_FAILURE_RE.search(q):
            targets = [cand_by_delivery[did] for did in funded_delivery_ids if did in cand_by_delivery]
            for c in targets:
                sec = c.secondary
                if sec.status != "confirmed" or sec.numerator is None or not sec.denominator:
                    continue
                if sec.operator == "<=":
                    new_num = sec.numerator + 1
                    new_rate = round(100.0 * new_num / sec.denominator, 2)
                    passes = new_rate <= sec.limit
                    summary = (
                        f"Adding 1 failure/return in {c.ad_variant_id} ({c.scope_id}, {c.delivery_id}) moves "
                        f"{sec.name} from {sec.numerator}/{sec.denominator} ({sec.value}%) to "
                        f"{new_num}/{sec.denominator} ({new_rate}%), "
                        f"{'within' if passes else 'above'} the {sec.limit}% limit."
                    )
                else:
                    new_num = max(0, sec.numerator - 1)
                    new_rate = round(100.0 * new_num / sec.denominator, 2)
                    passes = new_rate >= sec.limit
                    summary = (
                        f"One fewer passing item in {c.ad_variant_id} ({c.scope_id}, {c.delivery_id}) moves "
                        f"{sec.name} from {sec.numerator}/{sec.denominator} ({sec.value}%) to "
                        f"{new_num}/{sec.denominator} ({new_rate}%), "
                        f"{'meeting' if passes else 'below'} the {sec.limit}% floor."
                    )
                findings.append(
                    WhatIfFinding(
                        scenario_type="additional_failure_rate",
                        ad_variant_id=c.ad_variant_id,
                        scope_id=c.scope_id,
                        delivery_id=c.delivery_id,
                        summary=summary,
                        baseline_value=sec.value,
                        simulated_value=new_rate,
                        passes_limit_after_change=passes,
                        unit="percent",
                    )
                )

        # 2. Maximum tolerated failures under secondary limit.
        if cls._MAX_TOLERATED_RE.search(q):
            elig_settled = [
                c
                for c in report.candidates
                if c.scope_eligible
                and c.secondary.status == "confirmed"
                and c.secondary.denominator
            ]
            # Target highest-outcome eligible delivery candidate(s) (e.g. case_03 Chicago leader).
            if elig_settled:
                top_outcomes = max((c.qualifying_outcomes or 0) for c in elig_settled)
                leaders = sorted(
                    [c for c in elig_settled if (c.qualifying_outcomes or 0) == top_outcomes],
                    key=lambda c: c.delivery_id,
                )
                for c in leaders:
                    denom = c.secondary.denominator or 0
                    limit_pct = c.secondary.limit
                    if c.secondary.operator == "<=":
                        max_fail = math.floor((limit_pct / 100.0) * denom)
                    else:
                        min_pass = math.ceil((limit_pct / 100.0) * denom)
                        max_fail = max(0, denom - min_pass)
                    findings.append(
                        WhatIfFinding(
                            scenario_type="max_tolerated_failures",
                            ad_variant_id=c.ad_variant_id,
                            scope_id=c.scope_id,
                            delivery_id=c.delivery_id,
                            summary=(
                                f"{c.ad_variant_id} ({c.scope_id}, {c.delivery_id}) cohort denominator {denom} "
                                f"tolerates at most {max_fail} failures under {c.secondary.operator} {limit_pct}% "
                                f"(observed: {c.secondary.numerator})."
                            ),
                            baseline_value=c.secondary.numerator,
                            simulated_value=max_fail,
                            unit="count",
                        )
                    )

        # 3. Dollar impact of one credited outcome reversal (net_value).
        if cls._REVERSAL_IMPACT_RE.search(q):
            targets = [cand_by_delivery[did] for did in funded_delivery_ids if did in cand_by_delivery]
            for c in targets:
                if c.signed_unit_value_usd is None:
                    continue
                delta = -round(c.signed_unit_value_usd - (request.incentive_cost_usd or 0.0), 2)
                findings.append(
                    WhatIfFinding(
                        scenario_type="credited_outcome_reversal",
                        ad_variant_id=c.ad_variant_id,
                        scope_id=c.scope_id,
                        delivery_id=c.delivery_id,
                        summary=(
                            f"Reversing one credited outcome in {c.ad_variant_id} ({c.scope_id}, {c.delivery_id}) "
                            f"reduces net contribution by ${abs(delta):.2f}."
                        ),
                        baseline_value=c.primary.value,
                        simulated_value=round(float(c.primary.value) + delta, 2)
                        if c.primary.value is not None
                        else None,
                        unit="USD",
                    )
                )

        # 4. Pending-variant break-even comparison against best funded winner in scope.
        if cls._PENDING_BREAKEVEN_RE.search(q):
            allocs_by_scope: dict[str, list[AllocationDecision]] = {}
            for a in allocations:
                allocs_by_scope.setdefault(a.scope_id, []).append(a)
            for c in sorted(report.candidates, key=lambda x: x.delivery_id):
                if not c.scope_eligible or "secondary_pending" not in c.blocking_reasons:
                    continue
                scope_allocs = [
                    a for a in allocs_by_scope.get(c.scope_id, []) if a.primary_metric_value is not None
                ]
                if not scope_allocs or c.primary.value is None:
                    continue
                if request.objective == "cost_per_outcome":
                    winner = min(
                        scope_allocs,
                        key=lambda a: (float(a.primary_metric_value), a.ad_variant_id, a.delivery_id),
                    )
                    beats = float(c.primary.value) < float(winner.primary_metric_value)
                else:
                    winner = max(
                        scope_allocs,
                        key=lambda a: (float(a.primary_metric_value), a.ad_variant_id, a.delivery_id),
                    )
                    beats = float(c.primary.value) > float(winner.primary_metric_value)
                findings.append(
                    WhatIfFinding(
                        scenario_type="pending_variant_breakeven",
                        ad_variant_id=c.ad_variant_id,
                        scope_id=c.scope_id,
                        delivery_id=c.delivery_id,
                        summary=(
                            f"Pending {c.ad_variant_id} ({c.scope_id}, {c.delivery_id}) has "
                            f"{c.primary.name}={c.primary.value} vs funded {winner.ad_variant_id} "
                            f"({winner.primary_metric_value}); if its pending check cleared, it would "
                            f"{'beat' if beats else 'not beat'} the funded winner."
                        ),
                        baseline_value=winner.primary_metric_value,
                        simulated_value=c.primary.value,
                        would_beat_winner=beats,
                        unit=c.primary.unit,
                    )
                )

        return findings


class BudgetOptimizationEngine:
    """Constraint-aware deterministic budget optimizer using SciPy MILP."""

    @staticmethod
    def _clean_number(value: float) -> float | int:
        rounded = round(value, 2)
        if abs(rounded - round(rounded)) < 1e-6:
            return int(round(rounded))
        return rounded

    @staticmethod
    def _secondary_margin(c: CandidateConfidenceRecord) -> float:
        if c.secondary.value is None:
            return 0.0
        if c.secondary.operator == "<=":
            return max(0.0, c.secondary.limit - c.secondary.value)
        return max(0.0, c.secondary.value - c.secondary.limit)

    @classmethod
    def _candidate_efficiency(
        cls,
        *,
        objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"],
        c: CandidateConfidenceRecord,
    ) -> float:
        """
        Compute objective-specific marginal value per USD of spend:
        - cost_per_outcome: 1 / CPO = O_i / S_i (confirmed outcomes per dollar; maximizes outcomes, prioritizing lowest CPO)
        - max_confirmed_outcomes: O_i / S_i (maximizes expected confirmed outcomes within budget)
        - net_value (Modes 1 & 2): (O_i * v_i - S_i) / S_i (confirmed net value per dollar)
        """
        if c.spend_usd <= 0 or c.qualifying_outcomes is None or c.qualifying_outcomes <= 0:
            return -1e9
        if objective == "net_value":
            if c.primary.value is None:
                return -1e9
            return float(c.primary.value) / c.spend_usd
        # cost_per_outcome & max_confirmed_outcomes: maximize outcomes per dollar.
        return c.qualifying_outcomes / c.spend_usd

    @classmethod
    def optimize(
        cls,
        *,
        request: MarketingRequestRecord,
        report: ConfidenceAssessmentReport,
    ) -> OptimizationResult:
        """Solve constrained budget allocation deterministically."""
        constraints_applied: list[str] = [
            f"total_budget <= {request.budget_usd}",
            "eligible_scopes_only",
            "confirmed_secondary_guardrails_only",
        ]
        if report.min_confirmed_outcomes is not None:
            constraints_applied.append(f"min_confirmed_outcomes >= {report.min_confirmed_outcomes}")
        if report.shared_cap is not None:
            sc = report.shared_cap
            constraints_applied.append(f"shared_cap({'+'.join(sc.ad_ids)}) <= {sc.max_spend_usd}")

        rejected = [
            RejectedCandidate(
                ad_variant_id=c.ad_variant_id,
                scope_id=c.scope_id,
                delivery_id=c.delivery_id,
                reasons=list(c.blocking_reasons),
            )
            for c in report.blocked_candidates
        ]

        budget = float(request.budget_usd)
        if budget <= 0 or not report.fundable_candidates:
            what_ifs = WhatIfSimulator.simulate(request=request, report=report, allocations=[])
            return OptimizationResult(
                case_id=request.case_id,
                objective=request.objective,
                budget_usd=budget,
                allocations=[],
                unallocated_budget_usd=cls._clean_number(budget),
                objective_value=0.0 if budget >= 0 else None,
                constraints_applied=constraints_applied,
                rejected_candidates=rejected,
                what_if_findings=what_ifs,
                solver_notes=["Zero budget or no fundable candidates; full budget left unallocated."],
            )

        # Mode B: Mutually exclusive full-budget reservation alternatives (net_value Mode 3).
        if report.full_budget_reservations_only or any(
            c.is_projected_reservation for c in report.fundable_candidates
        ):
            constraints_applied.append("mutually_exclusive_full_budget_reservation")
            viable: list[CandidateConfidenceRecord] = []
            for c in report.fundable_candidates:
                cap_ok = c.effective_cap_usd is None or c.effective_cap_usd >= budget - 1e-9
                if (
                    c.is_projected_reservation
                    and c.primary.value is not None
                    and float(c.primary.value) > 0.0
                    and cap_ok
                ):
                    viable.append(c)
                else:
                    rejected.append(
                        RejectedCandidate(
                            ad_variant_id=c.ad_variant_id,
                            scope_id=c.scope_id,
                            delivery_id=c.delivery_id,
                            reasons=["reservation_cap_below_full_budget_or_non_positive"],
                        )
                    )

            if not viable:
                what_ifs = WhatIfSimulator.simulate(request=request, report=report, allocations=[])
                return OptimizationResult(
                    case_id=request.case_id,
                    objective=request.objective,
                    budget_usd=budget,
                    allocations=[],
                    unallocated_budget_usd=cls._clean_number(budget),
                    objective_value=0.0,
                    constraints_applied=constraints_applied,
                    rejected_candidates=rejected,
                    what_if_findings=what_ifs,
                    solver_notes=["No reservation alternative offers positive projected net value within caps."],
                )

            # Stable explicit tie-breaking: highest projected net value, widest secondary margin,
            # highest outcomes, then earliest (scope_id, ad_variant_id, delivery_id).
            viable.sort(key=lambda c: (c.scope_id, c.ad_variant_id, c.delivery_id))
            viable.sort(
                key=lambda c: (
                    float(c.primary.value or 0.0),
                    cls._secondary_margin(c),
                    int(c.qualifying_outcomes or 0),
                ),
                reverse=True,
            )
            winner = viable[0]
            for loser in viable[1:]:
                rejected.append(
                    RejectedCandidate(
                        ad_variant_id=loser.ad_variant_id,
                        scope_id=loser.scope_id,
                        delivery_id=loser.delivery_id,
                        reasons=["mutually_exclusive_reservation_outranked"],
                    )
                )
            allocs = [
                AllocationDecision(
                    ad_variant_id=winner.ad_variant_id,
                    scope_id=winner.scope_id,
                    delivery_id=winner.delivery_id,
                    delivery_ids=[winner.delivery_id],
                    allocation_usd=cls._clean_number(budget),
                    expected_outcomes=float(winner.projected_outcomes)
                    if winner.projected_outcomes is not None
                    else None,
                    expected_net_value_usd=float(winner.primary.value)
                    if winner.primary.value is not None
                    else None,
                    primary_metric_value=winner.primary.value,
                    secondary_metric_value=winner.secondary.value,
                )
            ]
            what_ifs = WhatIfSimulator.simulate(request=request, report=report, allocations=allocs)
            return OptimizationResult(
                case_id=request.case_id,
                objective=request.objective,
                budget_usd=budget,
                allocations=allocs,
                unallocated_budget_usd=0,
                objective_value=float(winner.primary.value or 0.0),
                constraints_applied=constraints_applied,
                rejected_candidates=rejected,
                what_if_findings=what_ifs,
                solver_notes=["Selected highest positive-net-value full-budget reservation."],
            )

        # Mode A: Standard multi-constraint LP/MILP across fundable candidates.
        eligible_pool: list[CandidateConfidenceRecord] = []
        for c in report.fundable_candidates:
            eff = cls._candidate_efficiency(objective=request.objective, c=c)
            if request.objective == "net_value" and eff <= 0:
                rejected.append(
                    RejectedCandidate(
                        ad_variant_id=c.ad_variant_id,
                        scope_id=c.scope_id,
                        delivery_id=c.delivery_id,
                        reasons=["non_positive_net_value_per_dollar"],
                    )
                )
                continue
            eligible_pool.append(c)

        if not eligible_pool:
            what_ifs = WhatIfSimulator.simulate(request=request, report=report, allocations=[])
            return OptimizationResult(
                case_id=request.case_id,
                objective=request.objective,
                budget_usd=budget,
                allocations=[],
                unallocated_budget_usd=cls._clean_number(budget),
                objective_value=0.0,
                constraints_applied=constraints_applied,
                rejected_candidates=rejected,
                what_if_findings=what_ifs,
                solver_notes=["All fundable candidates had non-positive economic return."],
            )

        # Deterministic sort order for tie-breaking stability.
        eligible_pool.sort(key=lambda c: (c.scope_id, c.ad_variant_id, c.delivery_id))
        n = len(eligible_pool)

        # Resolve minimum applicable scope cap per scope_id and per (ad_variant_id, scope_id)
        # before building variable bounds and checking integrality.
        scope_caps: dict[str, float] = {}
        for c in eligible_pool:
            if c.scope_max_spend_usd is not None:
                sid = c.scope_id
                if sid not in scope_caps:
                    scope_caps[sid] = c.scope_max_spend_usd
                else:
                    scope_caps[sid] = min(scope_caps[sid], c.scope_max_spend_usd)

        ad_scope_caps: dict[tuple[str, str], float] = {}
        for c in eligible_pool:
            if c.ad_limit_max_spend_usd is not None:
                key = (c.ad_variant_id, c.scope_id)
                if key not in ad_scope_caps:
                    ad_scope_caps[key] = c.ad_limit_max_spend_usd
                else:
                    ad_scope_caps[key] = min(ad_scope_caps[key], c.ad_limit_max_spend_usd)

        # Primary objective vector (exact efficiency per USD, zero epsilon distortion)
        # and explicit tie-breaking vector for lexicographic Pass 2.
        primary_rewards = np.zeros(n, dtype=float)
        tie_rewards = np.zeros(n, dtype=float)
        ub = np.zeros(n, dtype=float)
        for idx, c in enumerate(eligible_pool):
            primary_rewards[idx] = cls._candidate_efficiency(objective=request.objective, c=c)
            tie_rewards[idx] = (
                cls._secondary_margin(c)
                + 1e-4 * float(c.qualifying_outcomes or 0)
                + 1e-7 * float(n - idx)
            )

            # Individual variable upper bound bounded by grouped ad_limit, resolved scope_cap, and budget.
            pair_cap = ad_scope_caps.get((c.ad_variant_id, c.scope_id), budget)
            resolved_scope_cap = scope_caps.get(c.scope_id, budget)
            ub[idx] = max(0.0, min(budget, pair_cap, resolved_scope_cap))

        A_rows: list[np.ndarray] = []
        ub_rows: list[float] = []

        # Constraint 1: Global budget sum(x) <= budget.
        A_rows.append(np.ones(n, dtype=float))
        ub_rows.append(budget)

        # Constraint 2: Scope-level caps sum_{i in scope s} x_i <= scope_cap_s (allows multi-ad spillover).
        for sid, scap in sorted(scope_caps.items()):
            row = np.array([1.0 if c.scope_id == sid else 0.0 for c in eligible_pool], dtype=float)
            A_rows.append(row)
            ub_rows.append(scap)
            constraints_applied.append(f"scope_cap({sid}) <= {scap}")

        # Constraint 3: Aggregate ad-level caps grouped by (ad_variant_id, scope_id)
        # so multiple deliveries sharing an (ad, scope) cannot exceed the pair's ad_limit.
        for (aid, sid), acap in sorted(ad_scope_caps.items()):
            row = np.array(
                [1.0 if (c.ad_variant_id == aid and c.scope_id == sid) else 0.0 for c in eligible_pool],
                dtype=float,
            )
            A_rows.append(row)
            ub_rows.append(acap)
            constraints_applied.append(f"ad_limit({aid}@{sid}) <= {acap}")

        # Constraint 4: Shared cap across specified ad_ids.
        if report.shared_cap is not None:
            sc_ads = set(report.shared_cap.ad_ids)
            row = np.array(
                [1.0 if c.ad_variant_id in sc_ads else 0.0 for c in eligible_pool],
                dtype=float,
            )
            if np.any(row > 0):
                A_rows.append(row)
                ub_rows.append(report.shared_cap.max_spend_usd)

        # Enable integer-dollar integrality ONLY if ALL active constraint limits
        # (global budget, scope caps, ad caps, shared cap) and variable bounds are integers.
        all_int_caps = all(abs(v - round(v)) < 1e-9 for v in ub_rows) and all(
            abs(u - round(u)) < 1e-9 for u in ub
        )

        A_mat = np.vstack(A_rows)
        lb_vec = np.full(len(ub_rows), -np.inf, dtype=float)
        ub_vec = np.array(ub_rows, dtype=float)
        integrality = np.ones(n, dtype=int) if all_int_caps else np.zeros(n, dtype=int)
        bounds = Bounds(lb=np.zeros(n, dtype=float), ub=ub)

        # Lexicographic Pass 1: Optimize pure primary objective without tie-breaker contamination.
        res1 = milp(
            c=-primary_rewards,
            integrality=integrality,
            bounds=bounds,
            constraints=LinearConstraint(A_mat, lb_vec, ub_vec),
        )
        if not res1.success or res1.x is None:
            raise RuntimeError(f"Optimization failed for {request.case_id}: {res1.message}")

        opt_primary = float(np.dot(primary_rewards, res1.x))

        # Lexicographic Pass 2: Break exact primary ties by secondary margin, outcomes, and explicit order.
        A_tie = np.vstack([A_mat, primary_rewards])
        lb_tie = np.append(lb_vec, opt_primary - 1e-9)
        ub_tie = np.append(ub_vec, np.inf)
        res2 = milp(
            c=-tie_rewards,
            integrality=integrality,
            bounds=bounds,
            constraints=LinearConstraint(A_tie, lb_tie, ub_tie),
        )
        chosen_x = res2.x if (res2.success and res2.x is not None) else res1.x

        # Aggregate funded deliveries by (ad_variant_id, scope_id) so output allocations
        # never contain duplicate (ad_variant_id, scope_id) entries.
        grouped_allocs: dict[tuple[str, str], list[tuple[CandidateConfidenceRecord, float]]] = {}
        total_alloc = 0.0
        total_obj = 0.0
        for idx, val in enumerate(chosen_x):
            amt = float(round(val, 2))
            if amt <= 1e-6:
                continue
            c = eligible_pool[idx]
            grouped_allocs.setdefault((c.ad_variant_id, c.scope_id), []).append((c, amt))

        allocations: list[AllocationDecision] = []
        alloc_eff_by_pair: dict[tuple[str, str], float] = {}
        for (aid, sid), items in grouped_allocs.items():
            # Order contributing deliveries by allocation amount desc, then delivery_id asc.
            items.sort(key=lambda item: (-item[1], item[0].delivery_id))
            pair_amt = sum(amt for _, amt in items)
            clean_amt = cls._clean_number(pair_amt)
            total_alloc += float(clean_amt)

            exp_outcomes_list = [
                amt * (c.qualifying_outcomes / c.spend_usd)
                for c, amt in items
                if c.qualifying_outcomes is not None and c.spend_usd > 0
            ]
            exp_outcomes = round(sum(exp_outcomes_list), 4) if exp_outcomes_list else None

            exp_nv_list = [
                amt * (float(c.primary.value) / c.spend_usd)
                for c, amt in items
                if request.objective == "net_value" and c.primary.value is not None and c.spend_usd > 0
            ]
            exp_nv = round(sum(exp_nv_list), 2) if exp_nv_list else None

            pair_obj = sum(
                amt * cls._candidate_efficiency(objective=request.objective, c=c)
                for c, amt in items
            )
            total_obj += pair_obj
            alloc_eff_by_pair[(aid, sid)] = pair_obj / float(clean_amt) if float(clean_amt) > 0 else 0.0

            lead_c = items[0][0]
            allocations.append(
                AllocationDecision(
                    ad_variant_id=aid,
                    scope_id=sid,
                    delivery_id=lead_c.delivery_id,
                    delivery_ids=[c.delivery_id for c, _ in items],
                    allocation_usd=clean_amt,
                    expected_outcomes=exp_outcomes,
                    expected_net_value_usd=exp_nv,
                    primary_metric_value=lead_c.primary.value,
                    secondary_metric_value=lead_c.secondary.value,
                )
            )

        # Sort allocations deterministically: ascending by (scope_id, ad_variant_id), then descending by efficiency & USD.
        allocations.sort(key=lambda a: (a.scope_id, a.ad_variant_id))
        allocations.sort(
            key=lambda a: (alloc_eff_by_pair[(a.ad_variant_id, a.scope_id)], a.allocation_usd),
            reverse=True,
        )

        unalloc = cls._clean_number(max(0.0, budget - total_alloc))
        what_ifs = WhatIfSimulator.simulate(request=request, report=report, allocations=allocations)

        return OptimizationResult(
            case_id=request.case_id,
            objective=request.objective,
            budget_usd=budget,
            allocations=allocations,
            unallocated_budget_usd=unalloc,
            objective_value=round(total_obj, 4),
            constraints_applied=constraints_applied,
            rejected_candidates=rejected,
            what_if_findings=what_ifs,
            solver_notes=[
                f"Solved via 2-pass lexicographic SciPy HiGHS MILP ({'integer USD' if all_int_caps else 'continuous USD'})."
            ],
        )
