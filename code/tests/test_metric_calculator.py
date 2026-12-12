"""Tests for deterministic metric calculations, sample regression, and A/B pooling."""

from __future__ import annotations

import csv
import json

import pytest

from tools.database_manager import DatabaseManager
from tools.evidence_retriever import (
    EvidenceRetriever,
    OutcomeSnapshotRecord,
    SecondarySnapshotRecord,
)
from tools.metric_calculator import MetricCalculator
from tools.request_parser import RequestParser


def test_metric_calculator_matches_all_37_sample_outputs() -> None:
    """Every primary & secondary value/status in sample_output.csv must match MetricCalculator."""
    sample_reqs = RequestParser.load_request_map("dataset/sample_marketing_requests.csv")
    retriever = EvidenceRetriever(DatabaseManager("dataset"), dataset_dir="dataset")

    with open("dataset/sample_output.csv", newline="", encoding="utf-8") as f:
        sample_outs = list(csv.DictReader(f))

    assert len(sample_outs) == 37
    checked_metrics = 0

    for row in sample_outs:
        req = sample_reqs[row["case_id"]]
        ev = retriever.retrieve_case_evidence(
            case_id=req.case_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of,
            success_event=req.success_event,
            secondary_metric=req.secondary_metric,
        )
        evals = MetricCalculator.evaluate_case_deliveries(req, ev)
        by_pair = {(e.ad_variant_id, e.scope_id): e for e in evals}

        expected_metrics = json.loads(row["decision_metrics_json"])
        for exp in expected_metrics:
            key = (exp["ad_variant_id"], exp["scope"]["scope_id"])
            assert key in by_pair, f"{req.case_id} missing {key}"
            calc = by_pair[key]

            assert calc.primary.name == exp["primary"]["name"]
            assert calc.primary.status == exp["primary"]["status"]
            if exp["primary"]["value"] is None:
                assert calc.primary.value is None
            else:
                assert calc.primary.value == pytest.approx(exp["primary"]["value"], abs=0.01)

            assert calc.secondary.name == exp["secondary"]["name"]
            assert calc.secondary.status == exp["secondary"]["status"]
            assert calc.secondary.meets_limit == exp["secondary"]["meets_limit"]
            if exp["secondary"]["value"] is None:
                assert calc.secondary.value is None
            else:
                assert calc.secondary.value == pytest.approx(exp["secondary"]["value"], abs=0.01)

            checked_metrics += 1

    assert checked_metrics == 270


def test_zero_outcome_returns_unavailable_and_pending_blocks_funding() -> None:
    sample_reqs = RequestParser.load_request_map("dataset/sample_marketing_requests.csv")
    req = sample_reqs["case_01"]

    zero_snap = OutcomeSnapshotRecord(
        report_id="r0",
        delivery_id="d0",
        event=req.success_event,
        stage="outcome",
        count=0,
        reported_on=req.as_of,
        settles_on=None,
    )
    primary, _, _, _ = MetricCalculator.compute_primary(
        request=req, ad_id="ad_12", spend_usd=50.0, outcome_snapshot=zero_snap
    )
    assert primary.value is None
    assert primary.status == "unavailable"

    pending_sec = SecondarySnapshotRecord(
        report_id="sr0",
        delivery_id="d0",
        metric=req.secondary_metric,
        numerator=None,
        denominator=25,
        window_days=7,
        reported_on=req.as_of,
        settles_on="2026-06-08",
    )
    sec = MetricCalculator.compute_secondary(
        metric_name=req.secondary_metric,
        operator="<=",
        limit_pct=10.0,
        snapshot=pending_sec,
    )
    assert sec.status == "pending"
    assert sec.value is None
    assert sec.meets_limit is None


def test_secondary_operators_and_boundary_equality() -> None:
    snap = SecondarySnapshotRecord(
        report_id="sr1",
        delivery_id="d1",
        metric="verification_rate",
        numerator=47,
        denominator=50,
        window_days=7,
        reported_on="2026-01-01",
        settles_on=None,
    )
    ge_pass = MetricCalculator.compute_secondary(
        metric_name="verification_rate", operator=">=", limit_pct=94.0, snapshot=snap
    )
    assert ge_pass.value == 94.0
    assert ge_pass.meets_limit is True

    le_fail = MetricCalculator.compute_secondary(
        metric_name="verification_rate", operator="<=", limit_pct=10.0, snapshot=snap
    )
    assert le_fail.meets_limit is False


def test_all_three_net_value_modes() -> None:
    scored = RequestParser.load_request_map("dataset/marketing_requests.csv")
    retriever = EvidenceRetriever(DatabaseManager("dataset"), dataset_dir="dataset")

    # Mode 2: per-ad contribution in question (case_36)
    r36 = scored["case_36"]
    ev36 = retriever.retrieve_case_evidence(
        case_id=r36.case_id,
        campaign_id=r36.campaign_id,
        as_of=r36.as_of,
        success_event=r36.success_event,
        secondary_metric=r36.secondary_metric,
    )
    evals36 = MetricCalculator.evaluate_case_deliveries(r36, ev36)
    assert any(e.net_value_mode == "question_per_ad_contribution" for e in evals36)

    # Mode 3: full-budget reservation projection with incentive_cost_usd + ad_limits.reason (case_59)
    r59 = scored["case_59"]
    ev59 = retriever.retrieve_case_evidence(
        case_id=r59.case_id,
        campaign_id=r59.campaign_id,
        as_of=r59.as_of,
        success_event=r59.success_event,
        secondary_metric=r59.secondary_metric,
    )
    evals59 = {e.ad_variant_id: e for e in MetricCalculator.evaluate_case_deliveries(r59, ev59) if e.scope_eligible}
    # For ad_101: spend=1024.2, outcomes=160, budget=135, contrib=9.20, incentive=0.55
    # proj_outcomes = floor(135 * 160 / 1024.2) = 21; proj_net = 21 * (9.20 - 0.55) - 135 = 46.65
    e101 = evals59["ad_101"]
    assert e101.net_value_mode == "reservation_projection"
    assert e101.primary.status == "projected"
    assert e101.projected_outcomes == 21
    assert e101.primary.value == pytest.approx(46.65, abs=0.01)
    assert e101.is_fundable is True


def test_ab_comparison_pooling_on_multi_delivery_cases() -> None:
    scored = RequestParser.load_request_map("dataset/marketing_requests.csv")
    db = DatabaseManager("dataset")
    retriever = EvidenceRetriever(db, dataset_dir="dataset")

    # Find scored cases that have 3-row multi-delivery comparisons
    rows = db.fetch_all_attached(
        """
        SELECT DISTINCT s.case_id
        FROM ab_tests.ab_tests t
        JOIN delivery_report.delivery_report d ON t.delivery_id = d.delivery_id
        JOIN case_scopes.case_scopes s ON d.scope_id = s.scope_id
        WHERE t.comparison_id IN (
            SELECT comparison_id FROM ab_tests.ab_tests GROUP BY comparison_id HAVING COUNT(*) = 3
        ) AND s.case_id IS NOT NULL
        """,
        db_names=["ab_tests", "delivery_report", "case_scopes"],
    )
    assert len(rows) > 0
    for r in rows:
        cid = r["case_id"]
        if cid not in scored:
            continue
        req = scored[cid]
        ev = retriever.retrieve_case_evidence(
            case_id=req.case_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of,
            success_event=req.success_event,
            secondary_metric=req.secondary_metric,
        )
        comps = MetricCalculator.compute_ab_comparisons(req, ev)
        assert len(comps) >= 1
        assert any(len(arm.delivery_ids) == 2 for comp in comps for arm in comp.arms)


def test_full_500_scored_requests_smoke_and_temporal_invariants() -> None:
    """Verify all 500 scored requests retrieve evidence and compute metrics with zero leakage."""
    from tools.brief_retriever import BriefRetriever

    scored = RequestParser.load_requests("dataset/marketing_requests.csv")
    briefs = BriefRetriever("dataset/campaign_briefs")
    briefs.load_all()
    retriever = EvidenceRetriever(DatabaseManager("dataset"), dataset_dir="dataset")

    assert len(scored) == 500
    for req in scored:
        brief = briefs.get_brief(req.campaign_id)
        assert brief.campaign_id == req.campaign_id

        ev = retriever.retrieve_case_evidence(
            case_id=req.case_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of,
            success_event=req.success_event,
            secondary_metric=req.secondary_metric,
            reference_delivery_ids=req.directives.reference_delivery_ids,
        )
        # Strict as_of assertions on every retained snapshot/limit/AB/VSM record
        assert all(d.delivery_date <= req.as_of for d in ev.deliveries)
        assert all(o.reported_on <= req.as_of for o in ev.outcome_by_delivery.values())
        assert all(s.reported_on <= req.as_of for s in ev.secondary_by_delivery.values())
        assert all(
            lim.reported_on <= req.as_of and lim.effective_on <= req.as_of
            for lim in ev.active_limits.values()
        )
        assert all(ab.reported_on <= req.as_of for ab in ev.ab_test_rows)
        assert all(
            seg.reported_on <= req.as_of
            for segs in ev.video_segments_by_delivery.values()
            for seg in segs
        )

        evals = MetricCalculator.evaluate_case_deliveries(req, ev)
        assert len(evals) == len(ev.deliveries)
        # Ensure every net_value request resolved its unit economics (Mode 1, 2, or 3)
        if req.objective == "net_value":
            assert any(e.net_value_mode is not None for e in evals), f"{req.case_id} missing net_value mode"

