"""Tests for Stage 3B deterministic BudgetOptimizationEngine and WhatIfSimulator."""

from __future__ import annotations

import csv
import json

import pytest

from tools.brief_retriever import BriefRetriever
from tools.confidence_engine import (
    CandidateConfidenceRecord,
    ConfidenceAssessmentReport,
    EvidenceConfidenceEngine,
)
from tools.database_manager import DatabaseManager
from tools.evidence_registry import EvidenceRegistry
from tools.evidence_retriever import EvidenceRetriever
from tools.metric_calculator import PrimaryMetricResult, SecondaryMetricResult
from tools.optimizer import BudgetOptimizationEngine
from tools.request_parser import MarketingRequestRecord, ParsedDirectives, RequestParser, SharedCapDirective


def _optimize_case(case_id: str, sample: bool = False):
    csv_path = (
        "dataset/sample_marketing_requests.csv" if sample else "dataset/marketing_requests.csv"
    )
    req = RequestParser.load_request_map(csv_path)[case_id]
    brief = BriefRetriever("dataset/campaign_briefs").get_brief(req.campaign_id)
    ev = EvidenceRetriever(DatabaseManager("dataset"), "dataset").retrieve_case_evidence(
        case_id=req.case_id,
        campaign_id=req.campaign_id,
        as_of=req.as_of,
        success_event=req.success_event,
        secondary_metric=req.secondary_metric,
        reference_delivery_ids=req.directives.reference_delivery_ids,
    )
    rep = EvidenceConfidenceEngine.assess(request=req, evidence=ev, brief=brief)
    opt = BudgetOptimizationEngine.optimize(request=req, report=rep)
    return req, rep, opt


def test_optimizer_matches_all_37_sample_allocations_and_budgets() -> None:
    """Verify general optimizer reproduces all 37 sample_output.csv allocations with zero hardcoding."""
    sample_reqs = RequestParser.load_request_map("dataset/sample_marketing_requests.csv")
    ret = EvidenceRetriever(DatabaseManager("dataset"), "dataset")
    with open("dataset/sample_output.csv", newline="", encoding="utf-8") as f:
        sample_outs = {r["case_id"]: r for r in csv.DictReader(f)}

    for cid, req in sample_reqs.items():
        ev = ret.retrieve_case_evidence(
            case_id=req.case_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of,
            success_event=req.success_event,
            secondary_metric=req.secondary_metric,
        )
        rep = EvidenceConfidenceEngine.assess(request=req, evidence=ev)
        opt = BudgetOptimizationEngine.optimize(request=req, report=rep)

        exp_allocs = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
            for a in json.loads(sample_outs[cid]["allocations_json"])
        }
        got_allocs = {
            (a.ad_variant_id, a.scope_id): float(a.allocation_usd) for a in opt.allocations
        }
        assert got_allocs == exp_allocs, f"{cid} allocation mismatch: {got_allocs} != {exp_allocs}"
        assert float(opt.unallocated_budget_usd) == pytest.approx(
            float(sample_outs[cid]["unallocated_budget_usd"]), abs=1e-6
        )
        assert sum(got_allocs.values()) + float(opt.unallocated_budget_usd) == pytest.approx(
            req.budget_usd, abs=1e-6
        )


def test_multi_ad_per_scope_spillover_and_remaining_capacity_not_usd() -> None:
    # case_01: ad-limit_01 has max_spend_usd=55 and remaining_capacity=12 -> must allocate $55, not $12
    _, _, opt01 = _optimize_case("case_01", sample=True)
    by_pair_01 = {(a.ad_variant_id, a.scope_id): a.allocation_usd for a in opt01.allocations}
    assert by_pair_01[("ad_12", "scope_110")] == 55
    assert by_pair_01[("ad_13", "scope_29")] == 110

    # case_16 & case_26: multi-ad spillover within same scope cap
    _, _, opt16 = _optimize_case("case_16", sample=True)
    by_pair_16 = {(a.ad_variant_id, a.scope_id): a.allocation_usd for a in opt16.allocations}
    assert by_pair_16[("ad_69", "scope_93")] == 30
    assert by_pair_16[("ad_70", "scope_93")] == 45
    assert by_pair_16[("ad_70", "scope_121")] == 89

    _, _, opt26 = _optimize_case("case_26", sample=True)
    by_pair_26 = {(a.ad_variant_id, a.scope_id): a.allocation_usd for a in opt26.allocations}
    assert by_pair_26[("ad_120", "scope_70")] == 25
    assert by_pair_26[("ad_117", "scope_70")] == 50
    assert by_pair_26[("ad_120", "scope_113")] == 87


def test_shared_cap_enforced_case_82() -> None:
    req, _, opt82 = _optimize_case("case_82", sample=False)
    total_shared = sum(
        a.allocation_usd for a in opt82.allocations if a.ad_variant_id in {"ad_135", "ad_136"}
    )
    assert total_shared <= 110.0
    assert total_shared + float(opt82.unallocated_budget_usd) == pytest.approx(req.budget_usd)
    assert any("shared_cap(ad_135+ad_136) <= 110.0" in c for c in opt82.constraints_applied)


def test_zero_budget_and_no_fundable_candidates() -> None:
    _, _, opt34 = _optimize_case("case_34", sample=True)
    assert opt34.allocations == []
    assert opt34.unallocated_budget_usd == 0

    req429, _, opt429 = _optimize_case("case_429", sample=False)
    assert opt429.allocations == []
    assert opt429.unallocated_budget_usd == req429.budget_usd
    assert len(opt429.rejected_candidates) > 0


def test_all_three_objectives_and_mutually_exclusive_reservation() -> None:
    # cost_per_outcome (case_01)
    _, _, opt01 = _optimize_case("case_01", sample=True)
    assert opt01.objective == "cost_per_outcome"
    assert len(opt01.allocations) == 2

    # max_confirmed_outcomes (case_03)
    _, _, opt03 = _optimize_case("case_03", sample=True)
    assert opt03.objective == "max_confirmed_outcomes"
    assert opt03.allocations[0].ad_variant_id == "ad_06"
    assert opt03.allocations[0].allocation_usd == 73

    # net_value Mode 1 (case_12)
    _, _, opt12 = _optimize_case("case_12", sample=True)
    assert opt12.objective == "net_value"
    assert opt12.unallocated_budget_usd == 0

    # net_value Mode 3 mutually exclusive reservation (case_59 -> funds only 1 ad at $135)
    req59, rep59, opt59 = _optimize_case("case_59", sample=False)
    assert len(opt59.allocations) == 1
    assert opt59.allocations[0].ad_variant_id == "ad_101"
    assert opt59.allocations[0].allocation_usd == req59.budget_usd
    assert opt59.unallocated_budget_usd == 0

    # Synthetic negative reservation net value leaves full budget unallocated
    rep59_neg = rep59.model_copy(deep=True)
    for c in rep59_neg.fundable_candidates:
        c.primary.value = -12.0
    opt59_neg = BudgetOptimizationEngine.optimize(request=req59, report=rep59_neg)
    assert opt59_neg.allocations == []
    assert opt59_neg.unallocated_budget_usd == req59.budget_usd


def test_deterministic_tie_breaking_case_132_and_case_516() -> None:
    for cid in ("case_132", "case_516"):
        _, _, opt1 = _optimize_case(cid, sample=False)
        _, _, opt2 = _optimize_case(cid, sample=False)
        assert opt1.allocations == opt2.allocations
        assert len(opt1.allocations) == 1
        # ad_11 and ad_09 tie on primary=170, but ad_11 has safer secondary rate (2.94% vs 4.17%)
        assert opt1.allocations[0].ad_variant_id == "ad_11"


def test_what_if_simulator_only_runs_when_requested() -> None:
    # case_02 has no what-if question -> empty what_if_findings
    _, _, opt02 = _optimize_case("case_02", sample=True)
    assert opt02.what_if_findings == []

    # case_03: max tolerated late orders for Chicago leader ad_08 (floor(0.06 * 23) = 1)
    _, _, opt03 = _optimize_case("case_03", sample=True)
    assert len(opt03.what_if_findings) == 1
    assert opt03.what_if_findings[0].scenario_type == "max_tolerated_failures"
    assert opt03.what_if_findings[0].simulated_value == 1

    # case_04: pending ad_15 ($5.85) would NOT beat funded ad_16 ($3.94)
    _, _, opt04 = _optimize_case("case_04", sample=True)
    assert len(opt04.what_if_findings) == 1
    assert opt04.what_if_findings[0].scenario_type == "pending_variant_breakeven"
    assert opt04.what_if_findings[0].would_beat_winner is False

    # case_08: +1 return in ad_36 cohort (1/16 -> 2/16 = 12.5%, fails 9% limit)
    _, _, opt08 = _optimize_case("case_08", sample=True)
    assert len(opt08.what_if_findings) == 1
    assert opt08.what_if_findings[0].scenario_type == "additional_failure_rate"
    assert opt08.what_if_findings[0].simulated_value == 12.5
    assert opt08.what_if_findings[0].passes_limit_after_change is False

    # case_25: 1 fewer verified project in ad_113 cohort (47/50 -> 46/50 = 92.0%, fails 94% floor)
    _, _, opt25 = _optimize_case("case_25", sample=True)
    assert len(opt25.what_if_findings) == 1
    assert opt25.what_if_findings[0].scenario_type == "additional_failure_rate"
    assert opt25.what_if_findings[0].simulated_value == 92.0
    assert opt25.what_if_findings[0].passes_limit_after_change is False

    # case_27: reversing 1 credited order reduces net value by $42
    _, _, opt27 = _optimize_case("case_27", sample=True)
    assert len(opt27.what_if_findings) == 2
    assert all(f.scenario_type == "credited_outcome_reversal" for f in opt27.what_if_findings)


def test_all_500_scored_cases_optimize_with_budget_and_cap_invariants() -> None:
    db = DatabaseManager("dataset")
    ret = EvidenceRetriever(db, "dataset")
    scored = RequestParser.load_requests("dataset/marketing_requests.csv")

    for req in scored:
        ev = ret.retrieve_case_evidence(
            case_id=req.case_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of,
            success_event=req.success_event,
            secondary_metric=req.secondary_metric,
            reference_delivery_ids=req.directives.reference_delivery_ids,
        )
        rep = EvidenceConfidenceEngine.assess(request=req, evidence=ev)
        opt = BudgetOptimizationEngine.optimize(request=req, report=rep)

        total_alloc = sum(float(a.allocation_usd) for a in opt.allocations)
        assert total_alloc + float(opt.unallocated_budget_usd) == pytest.approx(req.budget_usd, abs=1e-6)
        assert total_alloc <= req.budget_usd + 1e-6

        fundable_by_pair = {(c.ad_variant_id, c.scope_id): c for c in rep.fundable_candidates}
        scope_totals: dict[str, float] = {}
        for a in opt.allocations:
            c = fundable_by_pair[(a.ad_variant_id, a.scope_id)]
            assert c.is_fundable is True
            if c.ad_limit_max_spend_usd is not None:
                assert float(a.allocation_usd) <= c.ad_limit_max_spend_usd + 1e-6
            scope_totals[a.scope_id] = scope_totals.get(a.scope_id, 0.0) + float(a.allocation_usd)
            if c.scope_max_spend_usd is not None:
                assert scope_totals[a.scope_id] <= c.scope_max_spend_usd + 1e-6

        if rep.shared_cap is not None:
            shared_sum = sum(
                float(a.allocation_usd)
                for a in opt.allocations
                if a.ad_variant_id in set(rep.shared_cap.ad_ids)
            )
            assert shared_sum <= rep.shared_cap.max_spend_usd + 1e-6


def _make_synthetic_candidate(
    *,
    delivery_id: str,
    ad_id: str,
    scope_id: str,
    spend_usd: float,
    outcomes: int,
    sec_num: int,
    sec_denom: int,
    scope_cap: float | None = None,
    ad_cap: float | None = None,
    sec_status: str = "confirmed",
    meets_limit: bool | None = True,
    is_fundable: bool = True,
    blocking_reasons: list[str] | None = None,
    is_projected_reservation: bool = False,
    net_val_override: float | None = None,
) -> CandidateConfidenceRecord:
    cpo = round(spend_usd / outcomes, 4) if outcomes > 0 else None
    sec_val = round(100.0 * sec_num / sec_denom, 2) if sec_status == "confirmed" else None
    return CandidateConfidenceRecord(
        delivery_id=delivery_id,
        ad_variant_id=ad_id,
        scope_id=scope_id,
        scope_eligible=True,
        spend_usd=spend_usd,
        qualifying_outcomes=outcomes,
        primary=PrimaryMetricResult(
            name="net_value" if is_projected_reservation else "cost_per_outcome",
            value=net_val_override if net_val_override is not None else cpo,
            unit="USD",
            status="projected" if is_projected_reservation else "confirmed",
        ),
        secondary=SecondaryMetricResult(
            name="return_rate",
            value=sec_val,
            unit="percent",
            status=sec_status,  # type: ignore[arg-type]
            operator="<=",
            limit=10.0,
            meets_limit=meets_limit,
            numerator=sec_num if sec_status == "confirmed" else None,
            denominator=sec_denom,
        ),
        scope_max_spend_usd=scope_cap,
        ad_limit_max_spend_usd=ad_cap,
        effective_cap_usd=min(c for c in (scope_cap, ad_cap) if c is not None)
        if (scope_cap is not None or ad_cap is not None)
        else None,
        is_projected_reservation=is_projected_reservation,
        is_fundable=is_fundable,
        evidence_status="projected" if is_projected_reservation else ("confirmed" if is_fundable else "pending"),
        blocking_reasons=blocking_reasons or [],
        provenance_source_ids=[delivery_id, ad_id, scope_id],
    )


def test_synthetic_grouped_ad_cap_and_no_duplicate_allocations() -> None:
    """Issues 1 & 4: Two deliveries for the same (ad, scope) must share one ad_limit cap."""
    req = MarketingRequestRecord(
        case_id="syn_1",
        campaign_id="campaign_01",
        question="Allocate budget across eligible deliveries.",
        as_of="2026-06-01",
        decision_deadline="2026-06-03",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="order",
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    c1 = _make_synthetic_candidate(
        delivery_id="d1", ad_id="ad_1", scope_id="s1", spend_usd=50.0, outcomes=10, sec_num=1, sec_denom=50, scope_cap=90.0, ad_cap=40.0
    )
    c2 = _make_synthetic_candidate(
        delivery_id="d2", ad_id="ad_1", scope_id="s1", spend_usd=50.0, outcomes=8, sec_num=1, sec_denom=50, scope_cap=90.0, ad_cap=40.0
    )
    c3 = _make_synthetic_candidate(
        delivery_id="d3", ad_id="ad_2", scope_id="s1", spend_usd=50.0, outcomes=5, sec_num=1, sec_denom=50, scope_cap=90.0, ad_cap=None
    )
    rep = ConfidenceAssessmentReport(
        case_id="syn_1",
        campaign_id="campaign_01",
        as_of="2026-06-01",
        objective="cost_per_outcome",
        budget_usd=100.0,
        candidates=[c1, c2, c3],
        fundable_candidates=[c1, c2, c3],
        registry=EvidenceRegistry(cutoff_date="2026-06-01"),
    )
    opt = BudgetOptimizationEngine.optimize(request=req, report=rep)
    pairs = [(a.ad_variant_id, a.scope_id) for a in opt.allocations]
    # No duplicate (ad_variant_id, scope_id) pairs
    assert len(pairs) == len(set(pairs))
    by_pair = {(a.ad_variant_id, a.scope_id): a.allocation_usd for a in opt.allocations}
    # Combined allocation across d1 and d2 for ad_1@s1 must not exceed ad_cap=40
    assert by_pair[("ad_1", "s1")] == 40
    # Remaining scope_cap (90 - 40 = 50) goes to ad_2@s1; global budget 100 - 90 = 10 unallocated
    assert by_pair[("ad_2", "s1")] == 50
    assert opt.unallocated_budget_usd == 10


def test_synthetic_lexicographic_tie_breaking_never_distorts_primary() -> None:
    """Issue 3: Tiny primary difference (1e-5) must beat huge secondary margin difference."""
    req = MarketingRequestRecord(
        case_id="syn_2",
        campaign_id="campaign_01",
        question="Pick best efficiency.",
        as_of="2026-06-01",
        decision_deadline="2026-06-03",
        budget_usd=50.0,
        objective="cost_per_outcome",
        success_event="order",
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    # c_better has slightly higher outcomes/dollar (0.20001 vs 0.20000) but smaller secondary margin (9% vs 1%)
    c_better = _make_synthetic_candidate(
        delivery_id="d1", ad_id="ad_1", scope_id="s1", spend_usd=100000.0, outcomes=20001, sec_num=9, sec_denom=100, scope_cap=50.0
    )
    c_safer = _make_synthetic_candidate(
        delivery_id="d2", ad_id="ad_2", scope_id="s1", spend_usd=100000.0, outcomes=20000, sec_num=1, sec_denom=100, scope_cap=50.0
    )
    rep = ConfidenceAssessmentReport(
        case_id="syn_2",
        campaign_id="campaign_01",
        as_of="2026-06-01",
        objective="cost_per_outcome",
        budget_usd=50.0,
        candidates=[c_better, c_safer],
        fundable_candidates=[c_better, c_safer],
        registry=EvidenceRegistry(cutoff_date="2026-06-01"),
    )
    opt = BudgetOptimizationEngine.optimize(request=req, report=rep)
    assert len(opt.allocations) == 1
    assert opt.allocations[0].ad_variant_id == "ad_1"

    # Mode B tie-breaking with multi-digit ad IDs (ad_10 vs ad_2, same last chars vs numeric)
    res_req = req.model_copy(update={"objective": "net_value", "question": "The reservations are full-budget alternatives."})
    r_a = _make_synthetic_candidate(
        delivery_id="d10", ad_id="ad_10", scope_id="s1", spend_usd=50.0, outcomes=10, sec_num=1, sec_denom=50,
        is_projected_reservation=True, net_val_override=100.0,
    )
    r_b = _make_synthetic_candidate(
        delivery_id="d20", ad_id="ad_20", scope_id="s1", spend_usd=50.0, outcomes=10, sec_num=1, sec_denom=50,
        is_projected_reservation=True, net_val_override=100.0,
    )
    rep_b1 = ConfidenceAssessmentReport(
        case_id="syn_2", campaign_id="campaign_01", as_of="2026-06-01", objective="net_value", budget_usd=50.0,
        candidates=[r_b, r_a], fundable_candidates=[r_b, r_a], full_budget_reservations_only=True,
        registry=EvidenceRegistry(cutoff_date="2026-06-01"),
    )
    rep_b2 = ConfidenceAssessmentReport(
        case_id="syn_2", campaign_id="campaign_01", as_of="2026-06-01", objective="net_value", budget_usd=50.0,
        candidates=[r_a, r_b], fundable_candidates=[r_a, r_b], full_budget_reservations_only=True,
        registry=EvidenceRegistry(cutoff_date="2026-06-01"),
    )
    opt_b1 = BudgetOptimizationEngine.optimize(request=res_req, report=rep_b1)
    opt_b2 = BudgetOptimizationEngine.optimize(request=res_req, report=rep_b2)
    assert opt_b1.allocations == opt_b2.allocations
    assert opt_b1.allocations[0].ad_variant_id == "ad_10"


def test_synthetic_what_if_multiple_deliveries_and_constraints() -> None:
    """Issues 2 & 4: What-If preserves delivery_id identity & compares pending vs best scope winner."""
    req = MarketingRequestRecord(
        case_id="syn_3",
        campaign_id="campaign_01",
        question=(
            "Stress-test its reviewed return rate by counting one additional return in the same cohort, "
            "and check whether tomorrow's pending variant would beat it on cost per fulfilled order if that variant cleared the limit."
        ),
        as_of="2026-06-01",
        decision_deadline="2026-06-03",
        budget_usd=120.0,
        objective="cost_per_outcome",
        success_event="order",
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
        directives=ParsedDirectives(
            shared_cap=SharedCapDirective(ad_ids=["ad_1", "ad_2"], max_spend_usd=80.0, effective_on="2026-05-30")
        ),
    )
    # Two deliveries for ad_1 in s1 with DIFFERENT performance (d1 better than d2), plus ad_2 in s1, plus pending ad_3 in s1
    d1 = _make_synthetic_candidate(
        delivery_id="d1", ad_id="ad_1", scope_id="s1", spend_usd=40.0, outcomes=10, sec_num=1, sec_denom=20, scope_cap=90.0, ad_cap=30.0
    )  # CPO=4.0, sec=5.0%
    d2 = _make_synthetic_candidate(
        delivery_id="d2", ad_id="ad_1", scope_id="s1", spend_usd=40.0, outcomes=5, sec_num=2, sec_denom=25, scope_cap=90.0, ad_cap=30.0
    )  # CPO=8.0, sec=8.0%
    d3 = _make_synthetic_candidate(
        delivery_id="d3", ad_id="ad_2", scope_id="s1", spend_usd=50.0, outcomes=10, sec_num=1, sec_denom=25, scope_cap=90.0, ad_cap=60.0
    )  # CPO=5.0, sec=4.0%
    d4_pending = _make_synthetic_candidate(
        delivery_id="d4", ad_id="ad_3", scope_id="s1", spend_usd=45.0, outcomes=10, sec_num=0, sec_denom=20,
        scope_cap=90.0, sec_status="pending", meets_limit=None, is_fundable=False, blocking_reasons=["secondary_pending"],
    )  # CPO=4.5 (beats d3=5.0, does NOT beat best winner d1=4.0!)
    rep = ConfidenceAssessmentReport(
        case_id="syn_3",
        campaign_id="campaign_01",
        as_of="2026-06-01",
        objective="cost_per_outcome",
        budget_usd=120.0,
        candidates=[d1, d2, d3, d4_pending],
        fundable_candidates=[d1, d2, d3],
        blocked_candidates=[d4_pending],
        shared_cap=req.directives.shared_cap,
        registry=EvidenceRegistry(cutoff_date="2026-06-01"),
    )
    opt1 = BudgetOptimizationEngine.optimize(request=req, report=rep)
    opt2 = BudgetOptimizationEngine.optimize(request=req, report=rep)
    assert opt1 == opt2  # Repeated optimization identical

    by_pair = {(a.ad_variant_id, a.scope_id): a for a in opt1.allocations}
    # d1 gets ad_cap=30, d3 gets shared_cap_rem=50 (total shared=80 <= 80, total s1=80 <= 90, unalloc=40)
    assert by_pair[("ad_1", "s1")].allocation_usd == 30
    assert by_pair[("ad_1", "s1")].delivery_ids == ["d1"]
    assert by_pair[("ad_2", "s1")].allocation_usd == 50
    assert opt1.unallocated_budget_usd == 40

    # What-if findings must identify exact delivery_id and compare pending ad_3 (4.5) against best scope winner ad_1 (4.0) -> would_beat_winner=False!
    stress_findings = [f for f in opt1.what_if_findings if f.scenario_type == "additional_failure_rate"]
    assert {f.delivery_id for f in stress_findings} == {"d1", "d3"}
    breakeven = [f for f in opt1.what_if_findings if f.scenario_type == "pending_variant_breakeven"]
    assert len(breakeven) == 1
    assert breakeven[0].delivery_id == "d4"
    assert breakeven[0].baseline_value == 4.0
    assert breakeven[0].would_beat_winner is False


def test_synthetic_conflicting_scope_caps_and_fractional_caps() -> None:
    """Final correction: min scope cap wins, fractional scope/shared caps enable continuous LP."""
    # 1. Same scope_id with conflicting scope_max_spend_usd (80.0 vs 55.5) + integer ad_cap (40.0)
    req_scope = MarketingRequestRecord(
        case_id="syn_frac_scope",
        campaign_id="campaign_01",
        question="Allocate within scope and ad caps.",
        as_of="2026-06-01",
        decision_deadline="2026-06-03",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="order",
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    c_a = _make_synthetic_candidate(
        delivery_id="d1", ad_id="ad_1", scope_id="s1", spend_usd=40.0, outcomes=10, sec_num=1, sec_denom=50,
        scope_cap=80.0, ad_cap=40.0,
    )
    c_b = _make_synthetic_candidate(
        delivery_id="d2", ad_id="ad_2", scope_id="s1", spend_usd=40.0, outcomes=5, sec_num=1, sec_denom=50,
        scope_cap=55.5, ad_cap=40.0,
    )
    rep_1 = ConfidenceAssessmentReport(
        case_id="syn_frac_scope", campaign_id="campaign_01", as_of="2026-06-01",
        objective="cost_per_outcome", budget_usd=100.0,
        candidates=[c_a, c_b], fundable_candidates=[c_a, c_b],
        registry=EvidenceRegistry(cutoff_date="2026-06-01"),
    )
    # Reverse input order to verify min-cap selection is order-independent
    rep_2 = ConfidenceAssessmentReport(
        case_id="syn_frac_scope", campaign_id="campaign_01", as_of="2026-06-01",
        objective="cost_per_outcome", budget_usd=100.0,
        candidates=[c_b, c_a], fundable_candidates=[c_b, c_a],
        registry=EvidenceRegistry(cutoff_date="2026-06-01"),
    )
    opt_1 = BudgetOptimizationEngine.optimize(request=req_scope, report=rep_1)
    opt_2 = BudgetOptimizationEngine.optimize(request=req_scope, report=rep_2)
    assert opt_1 == opt_2
    by_ad = {a.ad_variant_id: a.allocation_usd for a in opt_1.allocations}
    assert by_ad["ad_1"] == 40
    assert by_ad["ad_2"] == pytest.approx(15.5)
    assert sum(float(a.allocation_usd) for a in opt_1.allocations) == pytest.approx(55.5)
    assert float(opt_1.unallocated_budget_usd) == pytest.approx(44.5)
    assert "continuous USD" in opt_1.solver_notes[0]

    # 2. Fractional shared cap across two scopes with integer scope/ad caps
    req_shared = MarketingRequestRecord(
        case_id="syn_frac_shared",
        campaign_id="campaign_01",
        question="Allocate across shared cap.",
        as_of="2026-06-01",
        decision_deadline="2026-06-03",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="order",
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
        directives=ParsedDirectives(
            shared_cap=SharedCapDirective(ad_ids=["ad_1", "ad_2"], max_spend_usd=72.75, effective_on="2026-05-30")
        ),
    )
    s_a = _make_synthetic_candidate(
        delivery_id="da", ad_id="ad_1", scope_id="s1", spend_usd=40.0, outcomes=10, sec_num=1, sec_denom=50, scope_cap=50.0
    )
    s_b = _make_synthetic_candidate(
        delivery_id="db", ad_id="ad_2", scope_id="s2", spend_usd=40.0, outcomes=8, sec_num=1, sec_denom=50, scope_cap=50.0
    )
    rep_s = ConfidenceAssessmentReport(
        case_id="syn_frac_shared", campaign_id="campaign_01", as_of="2026-06-01",
        objective="cost_per_outcome", budget_usd=100.0,
        candidates=[s_a, s_b], fundable_candidates=[s_a, s_b],
        shared_cap=req_shared.directives.shared_cap,
        registry=EvidenceRegistry(cutoff_date="2026-06-01"),
    )
    opt_s1 = BudgetOptimizationEngine.optimize(request=req_shared, report=rep_s)
    opt_s2 = BudgetOptimizationEngine.optimize(request=req_shared, report=rep_s)
    assert opt_s1 == opt_s2
    by_s = {a.ad_variant_id: a.allocation_usd for a in opt_s1.allocations}
    assert by_s["ad_1"] == 50
    assert by_s["ad_2"] == pytest.approx(22.75)
    assert sum(float(a.allocation_usd) for a in opt_s1.allocations) + float(opt_s1.unallocated_budget_usd) == pytest.approx(100.0)
    assert "continuous USD" in opt_s1.solver_notes[0]

