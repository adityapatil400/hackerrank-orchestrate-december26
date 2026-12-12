"""Tests for Stage 3C deterministic RiskAndConstraintValidator."""

from __future__ import annotations

import csv
import json

from tools.confidence_engine import EvidenceConfidenceEngine
from tools.database_manager import DatabaseManager
from tools.evidence_retriever import EvidenceRetriever
from tools.optimizer import BudgetOptimizationEngine
from tools.request_parser import RequestParser
from tools.validator import RiskAndConstraintValidator


def _build_case_bundle(case_id: str, sample: bool = False):
    csv_path = (
        "dataset/sample_marketing_requests.csv" if sample else "dataset/marketing_requests.csv"
    )
    req = RequestParser.load_request_map(csv_path)[case_id]
    ev = EvidenceRetriever(DatabaseManager("dataset"), "dataset").retrieve_case_evidence(
        case_id=req.case_id,
        campaign_id=req.campaign_id,
        as_of=req.as_of,
        success_event=req.success_event,
        secondary_metric=req.secondary_metric,
        reference_delivery_ids=req.directives.reference_delivery_ids,
    )
    rep = EvidenceConfidenceEngine.assess(request=req, evidence=ev)
    opt = BudgetOptimizationEngine.optimize(request=req, report=rep)
    return req, ev, rep, opt


def _valid_base_payload(case_id: str, sample: bool = False):
    req, ev, rep, opt = _build_case_bundle(case_id, sample=sample)
    fb = RiskAndConstraintValidator.build_fallback_plan(
        request=req, evidence=ev, report=rep, optimization=opt
    )
    assert fb.passed is True and fb.validated_plan is not None
    return req, ev, rep, opt, fb.validated_plan.model_dump()


def test_valid_allocation_and_csv_serialization() -> None:
    req, ev, rep, opt, payload = _valid_base_payload("case_01", sample=True)
    res = RiskAndConstraintValidator.validate_plan(
        raw_plan=payload, request=req, evidence=ev, report=rep
    )
    assert res.passed is True
    assert res.errors == []
    assert res.validated_plan is not None
    row = res.validated_plan.to_csv_row()
    assert tuple(row.keys()) == RiskAndConstraintValidator.CSV_HEADER
    assert json.loads(row["allocations_json"])


def test_all_37_sample_outputs_pass_validator() -> None:
    sample_reqs = RequestParser.load_request_map("dataset/sample_marketing_requests.csv")
    ret = EvidenceRetriever(DatabaseManager("dataset"), "dataset")
    with open("dataset/sample_output.csv", newline="", encoding="utf-8") as f:
        sample_outs = list(csv.DictReader(f))

    for row in sample_outs:
        req = sample_reqs[row["case_id"]]
        ev = ret.retrieve_case_evidence(
            case_id=req.case_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of,
            success_event=req.success_event,
            secondary_metric=req.secondary_metric,
        )
        rep = EvidenceConfidenceEngine.assess(request=req, evidence=ev)
        res = RiskAndConstraintValidator.validate_plan(
            raw_plan=row, request=req, evidence=ev, report=rep
        )
        assert res.passed is True, f"{req.case_id} failed validation: {res.errors}"


def test_budget_overflow_and_conservation_rejected_with_fallback() -> None:
    req, ev, rep, opt, payload = _valid_base_payload("case_01", sample=True)
    payload["allocations_json"][0]["allocation_usd"] = 500
    res = RiskAndConstraintValidator.validate_plan(
        raw_plan=payload, request=req, evidence=ev, report=rep
    )
    assert res.passed is False
    codes = {e.code for e in res.errors}
    assert "BUDGET_OVERFLOW" in codes
    assert "BUDGET_CONSERVATION_VIOLATION" in codes

    # Fallback must repair deterministically into a valid plan
    repaired = RiskAndConstraintValidator.validate_or_fallback(
        raw_plan=payload, request=req, evidence=ev, report=rep, optimization=opt
    )
    assert repaired.passed is True
    assert repaired.used_fallback is True
    assert repaired.validated_plan is not None
    assert float(repaired.validated_plan.unallocated_budget_usd) == 15.0


def test_ineligible_placement_rejected() -> None:
    req, ev, rep, _, payload = _valid_base_payload("case_02", sample=True)
    inelig = next(c for c in rep.candidates if not c.scope_eligible)
    payload["allocations_json"] = [
        {"ad_variant_id": inelig.ad_variant_id, "scope": {"scope_id": inelig.scope_id}, "allocation_usd": 10}
    ]
    payload["unallocated_budget_usd"] = req.budget_usd - 10
    res = RiskAndConstraintValidator.validate_plan(
        raw_plan=payload, request=req, evidence=ev, report=rep
    )
    assert res.passed is False
    assert "INELIGIBLE_PLACEMENT" in {e.code for e in res.errors}


def test_pending_secondary_metric_rejected() -> None:
    req, ev, rep, _, payload = _valid_base_payload("case_01", sample=True)
    # ad_12 in scope_29 has pending 7-day uninstall rate at cutoff 2026-06-05
    payload["allocations_json"] = [
        {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_29"}, "allocation_usd": 50}
    ]
    payload["unallocated_budget_usd"] = req.budget_usd - 50
    res = RiskAndConstraintValidator.validate_plan(
        raw_plan=payload, request=req, evidence=ev, report=rep
    )
    assert res.passed is False
    assert "PENDING_EVIDENCE_BLOCKED" in {e.code for e in res.errors}


def test_failed_secondary_guardrail_rejected() -> None:
    req, ev, rep, _, payload = _valid_base_payload("case_01", sample=True)
    # ad_13 in scope_110 failed 10% uninstall limit (12%)
    payload["allocations_json"] = [
        {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 50}
    ]
    payload["unallocated_budget_usd"] = req.budget_usd - 50
    res = RiskAndConstraintValidator.validate_plan(
        raw_plan=payload, request=req, evidence=ev, report=rep
    )
    assert res.passed is False
    assert "SECONDARY_GUARDRAIL_FAILED" in {e.code for e in res.errors}


def test_exceeded_ad_cap_and_exceeded_scope_cap_rejected() -> None:
    # Exceeded ad cap: case_01 ad_12@scope_110 has ad_limit=55, scope_cap=70
    req, ev, rep, _, payload = _valid_base_payload("case_01", sample=True)
    payload["allocations_json"] = [
        {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 65}
    ]
    payload["unallocated_budget_usd"] = req.budget_usd - 65
    res_ad = RiskAndConstraintValidator.validate_plan(
        raw_plan=payload, request=req, evidence=ev, report=rep
    )
    assert res_ad.passed is False
    assert "AD_CAP_EXCEEDED" in {e.code for e in res_ad.errors}

    # Exceeded scope cap: case_16 scope_93 has scope_cap=75 (ad_69 cap=30 + ad_70=60 = 90 > 75)
    req16, ev16, rep16, _, payload16 = _valid_base_payload("case_16", sample=True)
    payload16["allocations_json"] = [
        {"ad_variant_id": "ad_69", "scope": {"scope_id": "scope_93"}, "allocation_usd": 30},
        {"ad_variant_id": "ad_70", "scope": {"scope_id": "scope_93"}, "allocation_usd": 60},
    ]
    payload16["unallocated_budget_usd"] = req16.budget_usd - 90
    res_scope = RiskAndConstraintValidator.validate_plan(
        raw_plan=payload16, request=req16, evidence=ev16, report=rep16
    )
    assert res_scope.passed is False
    assert "SCOPE_CAP_EXCEEDED" in {e.code for e in res_scope.errors}


def test_exceeded_shared_cap_rejected() -> None:
    req82, ev82, rep82, _, payload82 = _valid_base_payload("case_82", sample=False)
    # case_82 shared_cap across ad_135 + ad_136 is 110; ad_135 cap=72, ad_136 cap=53 (sum=125 > 110)
    payload82["allocations_json"] = [
        {"ad_variant_id": "ad_135", "scope": {"scope_id": "scope_1381"}, "allocation_usd": 72},
        {"ad_variant_id": "ad_136", "scope": {"scope_id": "scope_1382"}, "allocation_usd": 53},
    ]
    payload82["unallocated_budget_usd"] = req82.budget_usd - 125
    res = RiskAndConstraintValidator.validate_plan(
        raw_plan=payload82, request=req82, evidence=ev82, report=rep82
    )
    assert res.passed is False
    assert "SHARED_CAP_EXCEEDED" in {e.code for e in res.errors}


def test_invalid_evidence_source_and_post_as_of_rejected() -> None:
    req59, ev59, rep59, _, payload59 = _valid_base_payload("case_59", sample=False)

    # Fabricated source_id
    p_fake = dict(payload59)
    p_fake["evidence_refs_json"] = payload59["evidence_refs_json"] + [
        {"source_id": "fabricated-report_999", "detail": "Non-existent report."}
    ]
    res_fake = RiskAndConstraintValidator.validate_plan(
        raw_plan=p_fake, request=req59, evidence=ev59, report=rep59
    )
    assert res_fake.passed is False
    assert "INVALID_EVIDENCE_SOURCE" in {e.code for e in res_fake.errors}

    # Post-as_of evidence (outcome-report_1669 reported 2026-07-25 > as_of 2026-07-24)
    p_post = dict(payload59)
    p_post["evidence_refs_json"] = payload59["evidence_refs_json"] + [
        {"source_id": "outcome-report_1669", "detail": "Post-cutoff signed review."}
    ]
    res_post = RiskAndConstraintValidator.validate_plan(
        raw_plan=p_post, request=req59, evidence=ev59, report=rep59
    )
    assert res_post.passed is False
    assert "POST_CUTOFF_EVIDENCE_CITED" in {e.code for e in res_post.errors}


def test_invalid_json_structure_and_fabricated_metric_rejected() -> None:
    req, ev, rep, opt, payload = _valid_base_payload("case_01", sample=True)
    bad_json = dict(payload)
    bad_json["allocations_json"] = "{not valid json"
    res_json = RiskAndConstraintValidator.validate_plan(
        raw_plan=bad_json, request=req, evidence=ev, report=rep
    )
    assert res_json.passed is False
    assert "INVALID_OUTPUT_SCHEMA" in {e.code for e in res_json.errors}

    # Fabricated primary metric value
    bad_metric = dict(payload)
    bad_metric["decision_metrics_json"] = [dict(m) for m in payload["decision_metrics_json"]]
    bad_metric["decision_metrics_json"][0] = {
        **bad_metric["decision_metrics_json"][0],
        "primary": {"name": "cost_per_outcome", "value": 0.01, "unit": "USD", "status": "confirmed"},
    }
    res_fab = RiskAndConstraintValidator.validate_plan(
        raw_plan=bad_metric, request=req, evidence=ev, report=rep
    )
    assert res_fab.passed is False
    assert "FABRICATED_OR_MISMATCHED_METRIC" in {e.code for e in res_fab.errors}

    # Fallback repairs even broken JSON payload
    repaired = RiskAndConstraintValidator.validate_or_fallback(
        raw_plan=bad_json, request=req, evidence=ev, report=rep, optimization=opt
    )
    assert repaired.passed is True and repaired.used_fallback is True


def test_reservation_alternatives_validation() -> None:
    req59, ev59, rep59, _, payload59 = _valid_base_payload("case_59", sample=False)
    # Partial allocation violates full-budget reservation rule
    p_partial = dict(payload59)
    p_partial["allocations_json"] = [
        {**payload59["allocations_json"][0], "allocation_usd": 50}
    ]
    p_partial["unallocated_budget_usd"] = req59.budget_usd - 50
    res_partial = RiskAndConstraintValidator.validate_plan(
        raw_plan=p_partial, request=req59, evidence=ev59, report=rep59
    )
    assert res_partial.passed is False
    assert "RESERVATION_NOT_FULL_BUDGET" in {e.code for e in res_partial.errors}


def test_all_500_scored_cases_fallback_produces_valid_csv_rows() -> None:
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
        fb = RiskAndConstraintValidator.build_fallback_plan(
            request=req, evidence=ev, report=rep, optimization=opt
        )
        assert fb.passed is True, f"{req.case_id} fallback invalid: {fb.errors}"
        assert fb.validated_plan is not None
        row = fb.validated_plan.to_csv_row()
        assert tuple(row.keys()) == RiskAndConstraintValidator.CSV_HEADER
