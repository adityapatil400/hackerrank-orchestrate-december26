"""Tests for Stage 3A deterministic EvidenceConfidenceEngine."""

from __future__ import annotations

import pytest

from tools.brief_retriever import BriefRetriever
from tools.confidence_engine import EvidenceConfidenceEngine
from tools.database_manager import DatabaseManager
from tools.evidence_retriever import EvidenceRetriever, SecondarySnapshotRecord
from tools.request_parser import RequestParser


def _assess_case(case_id: str, sample: bool = False):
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
    return req, ev, EvidenceConfidenceEngine.assess(request=req, evidence=ev, brief=brief)


def test_confirmed_pending_and_remaining_capacity_note_case_01() -> None:
    _, _, report = _assess_case("case_01", sample=True)
    by_pair = {(c.ad_variant_id, c.scope_id): c for c in report.candidates}

    # Boston ad_12: confirmed & fundable, remaining_capacity=12 preserved without USD conversion
    c_12_bos = by_pair[("ad_12", "scope_110")]
    assert c_12_bos.is_fundable is True
    assert c_12_bos.evidence_status == "confirmed"
    assert c_12_bos.effective_cap_usd == 55.0
    assert c_12_bos.remaining_capacity == 12
    assert c_12_bos.remaining_capacity_note is not None
    assert "not converted" in c_12_bos.remaining_capacity_note

    # Boston ad_13: fails 10% uninstall limit (12% > 10%)
    c_13_bos = by_pair[("ad_13", "scope_110")]
    assert c_13_bos.is_fundable is False
    assert "secondary_limit_failed" in c_13_bos.blocking_reasons

    # Seattle ad_12: pending uninstall report (2026-06-08 excluded > as_of)
    c_12_sea = by_pair[("ad_12", "scope_29")]
    assert c_12_sea.is_fundable is False
    assert c_12_sea.evidence_status == "pending"
    assert "secondary_pending" in c_12_sea.blocking_reasons

    # Seattle ad_13: confirmed & fundable
    c_13_sea = by_pair[("ad_13", "scope_29")]
    assert c_13_sea.is_fundable is True
    assert c_13_sea.evidence_status == "confirmed"


def test_zero_confirmed_outcomes_and_unavailable_status() -> None:
    _, _, report = _assess_case("case_55", sample=False)
    assert "propose_creative_test_only_if_settled_count_is_zero" in report.request_conditions
    zero_cands = [c for c in report.candidates if c.qualifying_outcomes == 0]
    assert len(zero_cands) > 0
    for c in zero_cands:
        assert c.primary.status == "unavailable"
        assert c.primary.value is None
        assert c.is_fundable is False
        assert c.evidence_status == "unavailable"
        assert "primary_unavailable" in c.blocking_reasons


def test_secondary_operators_le_and_ge_boundary() -> None:
    # case_25 has >= 94.0% and ad_113 in scope_94 has 47/50 = 94.0%
    _, _, r25 = _assess_case("case_25", sample=True)
    by_pair = {(c.ad_variant_id, c.scope_id): c for c in r25.candidates}
    c113 = by_pair[("ad_113", "scope_94")]
    assert c113.secondary.operator == ">="
    assert c113.secondary.value == 94.0
    assert c113.secondary.meets_limit is True
    assert c113.is_fundable is True


def test_multiple_secondary_guardrails_enforced_case_429_and_synthetic_fail() -> None:
    req, ev, report = _assess_case("case_429", sample=False)
    assert "live_mode_misrouting_rate<=0.0" in report.extra_secondary_rules
    elig_cands = [c for c in report.candidates if c.scope_eligible]
    assert len(elig_cands) == 2
    for c in elig_cands:
        assert len(c.all_secondary_checks) == 2
        assert {chk.metric for chk in c.all_secondary_checks} == {
            "first_attempt_assigned_test_link_share",
            "live_mode_misrouting_rate",
        }
        # In case_429, neither ad clears >= 94% (93% and 92%), so both are blocked
        assert c.is_fundable is False
        assert "secondary_limit_failed" in c.blocking_reasons

    # Now verify case_382 where ad_107 clears 95% AND has 0 live-mode misroutes,
    # then synthetically inject 1 live-mode misroute and assert it becomes blocked!
    req382, ev382, r382 = _assess_case("case_382", sample=False)
    by_ad = {c.ad_variant_id: c for c in r382.candidates if c.scope_eligible}
    assert by_ad["ad_107"].is_fundable is True

    deliv_107 = by_ad["ad_107"].delivery_id
    mutated_snaps = []
    for snap in ev382.all_secondary_by_delivery[deliv_107]:
        if snap.metric == "live_mode_misrouting_rate":
            mutated_snaps.append(
                SecondarySnapshotRecord(**{**snap.model_dump(), "numerator": 1})
            )
        else:
            mutated_snaps.append(snap)
    ev382.all_secondary_by_delivery[deliv_107] = mutated_snaps
    r382_mut = EvidenceConfidenceEngine.assess(request=req382, evidence=ev382)
    by_ad_mut = {c.ad_variant_id: c for c in r382_mut.candidates if c.scope_eligible}
    assert by_ad_mut["ad_107"].is_fundable is False
    assert "live_mode_misrouting_rate_limit_failed" in by_ad_mut["ad_107"].blocking_reasons


def test_minimum_confirmed_outcomes_and_shared_cap_preserved() -> None:
    _, _, r43 = _assess_case("case_43", sample=False)
    assert r43.min_confirmed_outcomes == 9
    for c in r43.candidates:
        if c.qualifying_outcomes is not None and c.qualifying_outcomes < 9:
            assert c.is_fundable is False
            assert any("below_min_confirmed_outcomes" in br for br in c.blocking_reasons)

    _, _, r82 = _assess_case("case_82", sample=False)
    assert r82.shared_cap is not None
    assert r82.shared_cap.ad_ids == ["ad_135", "ad_136"]
    assert r82.shared_cap.max_spend_usd == 110.0


def test_ineligible_placements_and_zero_caps_blocked() -> None:
    _, _, r03 = _assess_case("case_03", sample=True)
    # Twin Cities scope_115 has max_spend_usd=0.0
    tc = [c for c in r03.candidates if c.scope_id == "scope_115"]
    assert len(tc) > 0
    assert all(not c.is_fundable and "spend_cap_zero" in c.blocking_reasons for c in tc)

    # case_02 has ineligible scopes
    _, _, r02 = _assess_case("case_02", sample=True)
    inelig = [c for c in r02.candidates if not c.scope_eligible]
    assert len(inelig) > 0
    assert all(not c.is_fundable and "scope_ineligible" in c.blocking_reasons for c in inelig)


def test_net_value_modes_and_projected_separation() -> None:
    # Mode 1: uniform outcome_value_usd (case_12)
    _, _, r12 = _assess_case("case_12", sample=True)
    assert all(c.is_projected_reservation is False for c in r12.fundable_candidates)
    assert all(c.evidence_status == "confirmed" for c in r12.fundable_candidates)

    # Mode 2: per-ad contribution in question (case_36)
    _, _, r36 = _assess_case("case_36", sample=False)
    assert any(c.net_value_mode == "question_per_ad_contribution" and c.evidence_status == "confirmed" for c in r36.fundable_candidates)

    # Mode 3: projected full-budget reservation (case_59)
    _, _, r59 = _assess_case("case_59", sample=False)
    assert r59.full_budget_reservations_only is True
    assert "reservations_are_mutually_exclusive_full_budget_alternatives" in r59.request_conditions
    for c in r59.fundable_candidates:
        assert c.is_projected_reservation is True
        assert c.primary.status == "projected"
        assert c.evidence_status == "projected"
        assert any("kept separate" in cv for cv in c.caveats)


def test_temporal_cutoff_and_measurement_definition_caveats() -> None:
    # case_164: ad_01 has signed 23 (2026-01-26) and operational dashboard export 27 (2026-01-29)
    _, _, r164 = _assess_case("case_164", sample=False)
    by_ad_164 = {c.ad_variant_id: c for c in r164.candidates if c.scope_eligible}
    c01_164 = by_ad_164["ad_01"]
    assert c01_164.qualifying_outcomes == 23
    assert c01_164.selected_outcome_report_id == "outcome-report_1879"
    assert any("operational dashboard export" in cv.lower() for cv in c01_164.caveats)
    assert r164.registry.is_valid_citation("outcome-report_1879") is True
    # 2026-01-30 snapshot must be excluded
    assert "outcome-report_1882" in r164.excluded_post_cutoff_ids

    # case_323: ad_01 has signed review 13 (2026-01-28) and operational dashboard export 27 (2026-01-29)
    _, _, r323 = _assess_case("case_323", sample=False)
    by_ad_323 = {c.ad_variant_id: c for c in r323.candidates if c.scope_eligible}
    c01_323 = by_ad_323["ad_01"]
    assert c01_323.qualifying_outcomes == 13
    assert c01_323.selected_outcome_report_id == "outcome-report_2200"
    assert any("signed reconciliation" in cv.lower() for cv in c01_323.caveats)


def test_all_537_cases_confidence_engine_end_to_end() -> None:
    db = DatabaseManager("dataset")
    retriever = EvidenceRetriever(db, "dataset")
    briefs = BriefRetriever("dataset/campaign_briefs")
    briefs.load_all()

    scored = RequestParser.load_requests("dataset/marketing_requests.csv")
    sample = RequestParser.load_requests("dataset/sample_marketing_requests.csv")

    for req in scored + sample:
        ev = retriever.retrieve_case_evidence(
            case_id=req.case_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of,
            success_event=req.success_event,
            secondary_metric=req.secondary_metric,
            reference_delivery_ids=req.directives.reference_delivery_ids,
        )
        report = EvidenceConfidenceEngine.assess(
            request=req,
            evidence=ev,
            brief=briefs.get_brief(req.campaign_id),
        )
        assert len(report.candidates) == len(ev.deliveries)
        for c in report.fundable_candidates:
            assert c.scope_eligible is True
            assert all(chk.result.status == "confirmed" and chk.result.meets_limit is True for chk in c.all_secondary_checks)
            assert c.primary.status in ("confirmed", "projected")
