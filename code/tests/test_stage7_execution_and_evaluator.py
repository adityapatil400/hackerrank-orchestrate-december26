"""Tests for Stage 7 batch execution, checkpoint resume, atomic output, and FinalEvaluator."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from cache import GrowthOrbitCacheService, RedisConfig, RedisManager
from evaluation.final_evaluator import FinalEvaluator
from graph.workflow import GrowthOrbitOrchestrator
from llm import GeminiClient
from main import GrowthOrbitBatchRunner
from tools import (
    AllocationDecision,
    OptimizationResult,
    RequestParser,
    RiskAndConstraintValidator,
)


class _OfflineGeminiClient(GeminiClient):
    """Test double that never resolves a real or leaked Gemini API key."""

    @property
    def is_configured(self) -> bool:
        return False


@pytest.fixture(autouse=True)
def _isolate_stage7_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def _offline_orchestrator(**overrides) -> GrowthOrbitOrchestrator:
    disabled_cache = GrowthOrbitCacheService(redis_manager=RedisManager(config=RedisConfig(enabled=False)))
    return GrowthOrbitOrchestrator(
        dataset_dir="dataset",
        auto_init_rag=False,
        cache_service=disabled_cache,
        gemini_client=_OfflineGeminiClient(env_file=Path("/nonexistent/.env")),
        **overrides,
    )


def _write_subset_requests_csv(src: Path, dst: Path, n: int) -> list[str]:
    df = pd.read_csv(src, dtype=str, keep_default_na=False).head(n)
    df.to_csv(dst, index=False)
    return df["case_id"].tolist()


def test_500_unique_scored_case_ids_available_and_enforced(tmp_path) -> None:
    reqs = RequestParser.load_requests("dataset/marketing_requests.csv")
    assert len(reqs) == 500
    assert len({r.case_id for r in reqs}) == 500

    # BatchRunner with default expected_case_count=500 rejects an incomplete request CSV
    short_csv = tmp_path / "short_requests.csv"
    _write_subset_requests_csv(Path("dataset/sample_marketing_requests.csv"), short_csv, 3)
    runner = GrowthOrbitBatchRunner(
        dataset_dir="dataset",
        checkpoint_dir=tmp_path / "cp",
        log_path=tmp_path / "run.log",
        failure_report_path=tmp_path / "fail.json",
        final_report_path=tmp_path / "final.md",
        per_case_report_path=tmp_path / "eval.md",
        usage_report_path=tmp_path / "usage.md",
        orchestrator=_offline_orchestrator(),
        enable_rag=False,
        expected_case_count=500,
    )
    with pytest.raises(ValueError, match="Expected 500"):
        runner.run(requests_csv=short_csv, output_csv=tmp_path / "output.csv")


def test_single_case_and_batch_execution_schema_json_and_reconciliation(tmp_path) -> None:
    single_csv = tmp_path / "single.csv"
    _write_subset_requests_csv(Path("dataset/sample_marketing_requests.csv"), single_csv, 1)
    out_single = tmp_path / "out_single.csv"

    runner_single = GrowthOrbitBatchRunner(
        dataset_dir="dataset",
        checkpoint_dir=tmp_path / "cp_single",
        log_path=tmp_path / "single.log",
        failure_report_path=tmp_path / "single_fail.json",
        final_report_path=tmp_path / "single_final.md",
        per_case_report_path=tmp_path / "single_eval.md",
        usage_report_path=tmp_path / "single_usage.md",
        orchestrator=_offline_orchestrator(),
        enable_rag=False,
        expected_case_count=1,
    )
    res_single = runner_single.run(requests_csv=single_csv, output_csv=out_single)
    assert res_single.succeeded is True
    assert res_single.completed_cases == 1
    assert out_single.is_file()

    # Batch run across all 37 sample requests checking exact CSV header, JSON serialization & budget math
    out_batch = tmp_path / "out_batch.csv"
    runner_batch = GrowthOrbitBatchRunner(
        dataset_dir="dataset",
        checkpoint_dir=tmp_path / "cp_batch",
        log_path=tmp_path / "batch.log",
        failure_report_path=tmp_path / "batch_fail.json",
        final_report_path=tmp_path / "batch_final.md",
        per_case_report_path=tmp_path / "batch_eval.md",
        usage_report_path=tmp_path / "batch_usage.md",
        orchestrator=_offline_orchestrator(),
        enable_rag=False,
        expected_case_count=37,
    )
    res_batch = runner_batch.run(
        requests_csv="dataset/sample_marketing_requests.csv",
        output_csv=out_batch,
    )
    assert res_batch.succeeded is True
    assert res_batch.evaluation_summary is not None
    assert res_batch.evaluation_summary.passed is True
    assert res_batch.evaluation_summary.successful_cases == 37
    assert res_batch.evaluation_summary.failed_cases == 0

    with out_batch.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == RiskAndConstraintValidator.CSV_HEADER
        rows = list(reader)
        assert len(rows) == 37
        assert len({r["case_id"] for r in rows}) == 37
        for r in rows:
            for col in (
                "allocations_json",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
            ):
                assert isinstance(json.loads(r[col]), list)
            assert float(r["unallocated_budget_usd"]) >= 0.0


def test_final_evaluator_detects_missing_duplicates_bad_json_and_validator_rejections(tmp_path) -> None:
    req_csv = tmp_path / "req3.csv"
    case_ids = _write_subset_requests_csv(Path("dataset/sample_marketing_requests.csv"), req_csv, 3)
    good_out = tmp_path / "good3.csv"

    runner = GrowthOrbitBatchRunner(
        dataset_dir="dataset",
        checkpoint_dir=tmp_path / "cp3",
        log_path=tmp_path / "r3.log",
        failure_report_path=tmp_path / "f3.json",
        final_report_path=tmp_path / "rep3.md",
        per_case_report_path=tmp_path / "ev3.md",
        usage_report_path=tmp_path / "us3.md",
        orchestrator=_offline_orchestrator(),
        enable_rag=False,
        expected_case_count=3,
    )
    assert runner.run(requests_csv=req_csv, output_csv=good_out).succeeded is True
    evaluator = FinalEvaluator(dataset_dir="dataset")

    with good_out.open("r", encoding="utf-8", newline="") as f:
        base_rows = list(csv.DictReader(f))

    def _write_rows(path: Path, rows: list[dict[str, str]], fieldnames=RiskAndConstraintValidator.CSV_HEADER) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(fieldnames), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    # 1. Missing case & duplicate case detection
    dup_path = tmp_path / "dup.csv"
    _write_rows(dup_path, [base_rows[0], base_rows[0], base_rows[2]])
    sum_dup = evaluator.evaluate_csv(requests_csv=req_csv, output_csv=dup_path, expected_case_count=3)
    assert sum_dup.passed is False
    assert case_ids[0] in sum_dup.duplicate_case_ids
    assert case_ids[1] in sum_dup.missing_case_ids

    # 2. Wrong column order / extra column detection
    bad_hdr_path = tmp_path / "bad_hdr.csv"
    _write_rows(bad_hdr_path, base_rows, fieldnames=list(reversed(RiskAndConstraintValidator.CSV_HEADER)))
    sum_hdr = evaluator.evaluate_csv(requests_csv=req_csv, output_csv=bad_hdr_path, expected_case_count=3)
    assert sum_hdr.passed is False
    assert any("header mismatch" in e.lower() for e in sum_hdr.schema_errors)

    # 3. Invalid JSON & negative unallocated / overflow allocation detection
    bad_json_rows = [dict(r) for r in base_rows]
    bad_json_rows[0]["allocations_json"] = "{broken json"
    bad_json_rows[1]["unallocated_budget_usd"] = "-10"
    bad_allocs = json.loads(bad_json_rows[2]["allocations_json"])
    if bad_allocs:
        bad_allocs[0]["allocation_usd"] = 99999
    else:
        bad_allocs = [{"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 99999}]
    bad_json_rows[2]["allocations_json"] = json.dumps(bad_allocs)
    bad_vals_path = tmp_path / "bad_vals.csv"
    _write_rows(bad_vals_path, bad_json_rows)
    sum_vals = evaluator.evaluate_csv(requests_csv=req_csv, output_csv=bad_vals_path, expected_case_count=3)
    assert sum_vals.passed is False
    assert sum_vals.failed_cases == 3


def test_resume_behavior_failed_case_handling_and_atomic_output_protection(tmp_path) -> None:
    req_csv = tmp_path / "req3.csv"
    case_ids = _write_subset_requests_csv(Path("dataset/sample_marketing_requests.csv"), req_csv, 3)
    out_csv = tmp_path / "final_output.csv"
    cp_dir = tmp_path / "cp_resume"

    # First run fails on the 2nd case -> MUST NOT write final_output.csv, MUST leave failure report & 1st checkpoint
    class _FailOnCaseTwoOrchestrator(GrowthOrbitOrchestrator):
        def __init__(self, fail_id: str) -> None:
            super().__init__(
                dataset_dir="dataset",
                auto_init_rag=False,
                cache_service=GrowthOrbitCacheService(redis_manager=RedisManager(config=RedisConfig(enabled=False))),
                gemini_client=_OfflineGeminiClient(env_file=Path("/nonexistent/.env")),
            )
            self.fail_id = fail_id
            self.executed_ids: list[str] = []

        def run_case(self, request, *, max_validation_retries: int = 1):
            cid = request.case_id if hasattr(request, "case_id") else request["case_id"]
            self.executed_ids.append(cid)
            if cid == self.fail_id:
                raise RuntimeError("Simulated mid-batch failure on case 2")
            return super().run_case(request, max_validation_retries=max_validation_retries)

    orch_fail = _FailOnCaseTwoOrchestrator(case_ids[1])
    runner_1 = GrowthOrbitBatchRunner(
        dataset_dir="dataset",
        checkpoint_dir=cp_dir,
        log_path=tmp_path / "exec.log",
        failure_report_path=tmp_path / "fail_report.json",
        final_report_path=tmp_path / "final_rep.md",
        per_case_report_path=tmp_path / "per_case.md",
        usage_report_path=tmp_path / "usage.md",
        orchestrator=orch_fail,
        enable_rag=False,
        expected_case_count=3,
    )
    res1 = runner_1.run(requests_csv=req_csv, output_csv=out_csv, resume=False)
    assert res1.succeeded is False
    assert res1.failed_cases == 1
    assert res1.failed_case_ids == [case_ids[1]]
    assert not out_csv.exists()  # Atomic protection: incomplete batch MUST NOT create output.csv!
    assert (tmp_path / "fail_report.json").is_file()
    assert (cp_dir / f"{case_ids[0]}.json").is_file()

    # Second run with resume=True fixes case 2, reuses completed checkpoints without re-executing case 0 & case 2!
    class _TrackingOrchestrator(_FailOnCaseTwoOrchestrator):
        def run_case(self, request, *, max_validation_retries: int = 1):
            cid = request.case_id if hasattr(request, "case_id") else request["case_id"]
            self.executed_ids.append(cid)
            return GrowthOrbitOrchestrator.run_case(self, request, max_validation_retries=max_validation_retries)

    orch_resume = _TrackingOrchestrator("none")
    runner_2 = GrowthOrbitBatchRunner(
        dataset_dir="dataset",
        checkpoint_dir=cp_dir,
        log_path=tmp_path / "exec.log",
        failure_report_path=tmp_path / "fail_report.json",
        final_report_path=tmp_path / "final_rep.md",
        per_case_report_path=tmp_path / "per_case.md",
        usage_report_path=tmp_path / "usage.md",
        orchestrator=orch_resume,
        enable_rag=False,
        expected_case_count=3,
    )
    res2 = runner_2.run(requests_csv=req_csv, output_csv=out_csv, resume=True)
    assert res2.succeeded is True
    assert res2.resumed_cases == 2  # Case 1 and Case 3 loaded from valid checkpoints
    assert orch_resume.executed_ids == [case_ids[1]]  # Only previously failed Case 2 executed!
    assert out_csv.is_file()
    assert not (tmp_path / "fail_report.json").exists()

    # Also test atomic protection when optimizer rejects -> output.csv still not written
    class _BrokenOpt:
        def optimize(self, *, request, report) -> OptimizationResult:
            return OptimizationResult(
                case_id=request.case_id,
                objective=request.objective,
                budget_usd=request.budget_usd,
                allocations=[
                    AllocationDecision(
                        ad_variant_id="ad_12",
                        scope_id="scope_29",
                        delivery_id="delivery_04",
                        allocation_usd=9999,
                    )
                ],
                unallocated_budget_usd=0,
            )

    bad_out = tmp_path / "should_not_exist.csv"
    runner_bad = GrowthOrbitBatchRunner(
        dataset_dir="dataset",
        checkpoint_dir=tmp_path / "cp_bad",
        log_path=tmp_path / "bad.log",
        failure_report_path=tmp_path / "bad_fail.json",
        final_report_path=tmp_path / "bad_rep.md",
        per_case_report_path=tmp_path / "bad_ev.md",
        usage_report_path=tmp_path / "bad_us.md",
        orchestrator=_offline_orchestrator(optimizer=_BrokenOpt()),
        enable_rag=False,
        expected_case_count=1,
    )
    single_csv = tmp_path / "s1.csv"
    _write_subset_requests_csv(Path("dataset/sample_marketing_requests.csv"), single_csv, 1)
    res_bad = runner_bad.run(requests_csv=single_csv, output_csv=bad_out)
    assert res_bad.succeeded is False
    assert not bad_out.exists()
