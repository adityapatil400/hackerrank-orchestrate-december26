"""Tests for temporal filtering, snapshot deduplication, media resolution, and provenance."""

from __future__ import annotations

from pathlib import Path

from tools.database_manager import DatabaseManager
from tools.evidence_retriever import EvidenceRetriever
from tools.request_parser import RequestParser


def _build_retriever() -> EvidenceRetriever:
    return EvidenceRetriever(DatabaseManager("dataset"), dataset_dir="dataset")


def test_case_01_temporal_cutoff_and_pending_snapshot() -> None:
    sample = RequestParser.load_request_map("dataset/sample_marketing_requests.csv")
    req = sample["case_01"]
    ev = _build_retriever().retrieve_case_evidence(
        case_id=req.case_id,
        campaign_id=req.campaign_id,
        as_of=req.as_of,
        success_event=req.success_event,
        secondary_metric=req.secondary_metric,
    )

    # delivery_04 has a 2026-06-05 pending report and a 2026-06-08 settled report (> as_of=2026-06-05)
    sec_04 = ev.secondary_by_delivery["delivery_04"]
    assert sec_04.report_id == "secondary-report_04"
    assert sec_04.reported_on == "2026-06-05"
    assert sec_04.numerator is None
    assert sec_04.settles_on == "2026-06-08"

    # Provenance must mark the post-cutoff report as ineligible
    assert ev.registry.is_valid_citation("secondary-report_04") is True
    excluded = ev.registry.excluded_ids()
    assert any(eid.startswith("secondary-report_") for eid in excluded)
    for eid in excluded:
        prov = ev.registry.get(eid)
        assert prov is not None and prov.cutoff_eligible is False


def test_outcome_signed_review_cutoff_respects_as_of() -> None:
    scored = RequestParser.load_request_map("dataset/marketing_requests.csv")
    retriever = _build_retriever()

    # case_59: as_of=2026-07-24; delivery_831 has cumulative 220 (2026-07-16) and signed review 120 (2026-07-25 > as_of)
    r59 = scored["case_59"]
    ev59 = retriever.retrieve_case_evidence(
        case_id=r59.case_id,
        campaign_id=r59.campaign_id,
        as_of=r59.as_of,
        success_event=r59.success_event,
        secondary_metric=r59.secondary_metric,
    )
    assert ev59.outcome_by_delivery["delivery_831"].count == 220
    assert ev59.registry.is_valid_citation("outcome-report_1666") is True
    assert ev59.registry.is_valid_citation("outcome-report_1669") is False

    # case_145: as_of=2026-09-25; delivery_906 signed review 221 (2026-05-24 <= as_of) supersedes 391 (2026-05-22)
    r145 = scored["case_145"]
    ev145 = retriever.retrieve_case_evidence(
        case_id=r145.case_id,
        campaign_id=r145.campaign_id,
        as_of=r145.as_of,
        success_event=r145.success_event,
        secondary_metric=r145.secondary_metric,
    )
    assert ev145.outcome_by_delivery["delivery_906"].count == 221
    assert ev145.registry.is_valid_citation("outcome-report_1844") is True
    assert ev145.registry.is_valid_citation("outcome-report_1841") is False


def test_ad_limits_enforce_both_reported_on_and_effective_on() -> None:
    scored = RequestParser.load_request_map("dataset/marketing_requests.csv")
    retriever = _build_retriever()

    # case_62 has ad-limit_139 reported 2026-10-07 (<= as_of) but effective 2026-10-11 (> as_of)
    r62 = scored["case_62"]
    ev62 = retriever.retrieve_case_evidence(
        case_id=r62.case_id,
        campaign_id=r62.campaign_id,
        as_of=r62.as_of,
        success_event=r62.success_event,
        secondary_metric=r62.secondary_metric,
    )
    assert ev62.registry.is_valid_citation("ad-limit_139") is False
    for lim in ev62.active_limits.values():
        assert lim.reported_on <= r62.as_of
        assert lim.effective_on <= r62.as_of

    # case_59: ad-limit_738 (2026-07-25) excluded, ad-limit_737 (2026-07-23) active
    r59 = scored["case_59"]
    ev59 = retriever.retrieve_case_evidence(
        case_id=r59.case_id,
        campaign_id=r59.campaign_id,
        as_of=r59.as_of,
        success_event=r59.success_event,
        secondary_metric=r59.secondary_metric,
    )
    assert ev59.active_limits[("scope_340", "ad_101")].limit_id == "ad-limit_737"
    assert ev59.registry.is_valid_citation("ad-limit_738") is False


def test_carousel_media_paths_and_video_segments_resolve() -> None:
    scored = RequestParser.load_request_map("dataset/marketing_requests.csv")
    sample = RequestParser.load_request_map("dataset/sample_marketing_requests.csv")
    retriever = _build_retriever()

    # Carousel resolution (DailyObjects / CHAGEE)
    r245 = scored["case_245"]
    ev245 = retriever.retrieve_case_evidence(
        case_id=r245.case_id,
        campaign_id=r245.campaign_id,
        as_of=r245.as_of,
        success_event=r245.success_event,
        secondary_metric=r245.secondary_metric,
    )
    assert len(ev245.ads_by_id["ad_33"].media_files) == 8
    for rel in ev245.ads_by_id["ad_33"].media_files:
        assert (Path("dataset") / rel).is_file()

    # Video segment metrics (case_34)
    r34 = sample["case_34"]
    ev34 = retriever.retrieve_case_evidence(
        case_id=r34.case_id,
        campaign_id=r34.campaign_id,
        as_of=r34.as_of,
        success_event=r34.success_event,
        secondary_metric=r34.secondary_metric,
    )
    segs = ev34.video_segments_by_delivery["delivery_520"]
    assert len(segs) == 4
    assert ev34.registry.is_valid_citation("video-segment_473") is True


def test_reference_delivery_retrieval_case_46() -> None:
    scored = RequestParser.load_request_map("dataset/marketing_requests.csv")
    r46 = scored["case_46"]
    ev46 = _build_retriever().retrieve_case_evidence(
        case_id=r46.case_id,
        campaign_id=r46.campaign_id,
        as_of=r46.as_of,
        success_event=r46.success_event,
        secondary_metric=r46.secondary_metric,
        reference_delivery_ids=r46.directives.reference_delivery_ids,
    )
    assert any(d.delivery_id == "delivery_1963" for d in ev46.peer_deliveries)
    assert ev46.registry.is_valid_citation("delivery_1963") is True


def test_multi_secondary_metrics_preserved_case_429() -> None:
    scored = RequestParser.load_request_map("dataset/marketing_requests.csv")
    r429 = scored["case_429"]
    ev429 = _build_retriever().retrieve_case_evidence(
        case_id=r429.case_id,
        campaign_id=r429.campaign_id,
        as_of=r429.as_of,
        success_event=r429.success_event,
        secondary_metric=r429.secondary_metric,
    )
    eligible_ids = {s.scope_id for s in ev429.eligible_scopes}
    elig_deliveries = [d for d in ev429.deliveries if d.scope_id in eligible_ids]
    assert len(elig_deliveries) == 2
    for d in elig_deliveries:
        metrics = {s.metric for s in ev429.all_secondary_by_delivery.get(d.delivery_id, [])}
        assert {"first_attempt_assigned_test_link_share", "live_mode_misrouting_rate"}.issubset(metrics)
