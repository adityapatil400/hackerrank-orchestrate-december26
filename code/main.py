"""Production execution entry point (Stage 7) running all scored cases through LangGraph."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from pydantic import BaseModel, Field

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from cache.cache_service import GrowthOrbitCacheService
from cache.redis_manager import RedisConfig, RedisManager
from evaluation.final_evaluator import FinalEvaluationSummary, FinalEvaluator
from graph.workflow import GrowthOrbitOrchestrator
from llm.gemini_client import GeminiClient, GeminiUsageRecord
from rag.chunking import DocumentChunker
from rag.document_loader import DocumentLoader
from rag.embedding_manager import EmbeddingManager
from rag.retriever import CampaignKnowledgeRetriever
from rag.vector_store import ChromaVectorStore
from tools.brief_retriever import BriefRetriever
from tools.database_manager import DatabaseManager
from tools.evidence_retriever import EvidenceRetriever
from tools.request_parser import MarketingRequestRecord, RequestParser
from tools.validator import CaseOutputPlan, RiskAndConstraintValidator


class BatchExecutionResult(BaseModel):
    """Structured summary of a sequential Stage 7 batch execution run."""

    succeeded: bool
    requests_csv: str
    output_csv: str
    total_requests: int
    completed_cases: int
    resumed_cases: int
    failed_cases: int
    failed_case_ids: list[str] = Field(default_factory=list)
    errors: dict[str, list[str]] = Field(default_factory=dict)
    duration_seconds: float
    redis_available: bool = False
    gemini_configured: bool = False
    rag_indexed_chunks: int = 0
    evaluation_summary: FinalEvaluationSummary | None = None
    log_path: str
    failure_report_path: str | None = None


class GrowthOrbitBatchRunner:
    """Runs scored marketing requests sequentially through GrowthOrbitOrchestrator with resume & atomic output."""

    def __init__(
        self,
        *,
        dataset_dir: str | Path = "dataset",
        repo_root: str | Path = ".",
        checkpoint_dir: str | Path = "code/evaluation/checkpoints",
        log_path: str | Path = "code/evaluation/execution_log.jsonl",
        failure_report_path: str | Path = "code/evaluation/failure_report.json",
        final_report_path: str | Path = "code/evaluation/FINAL_EVALUATION_REPORT.md",
        per_case_report_path: str | Path = "code/evaluation/evaluation.md",
        usage_report_path: str | Path = "code/evaluation/usage_report.md",
        orchestrator: GrowthOrbitOrchestrator | None = None,
        enable_rag: bool = True,
        expected_case_count: int | None = 500,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.repo_root = Path(repo_root)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_path = Path(log_path)
        self.failure_report_path = Path(failure_report_path)
        self.final_report_path = Path(final_report_path)
        self.per_case_report_path = Path(per_case_report_path)
        self.usage_report_path = Path(usage_report_path)
        self.enable_rag = enable_rag
        self.expected_case_count = expected_case_count

        self.db_manager = DatabaseManager(self.dataset_dir)
        self.brief_retriever = BriefRetriever(self.dataset_dir / "campaign_briefs")
        self.evidence_retriever = EvidenceRetriever(self.db_manager, dataset_dir=self.dataset_dir)
        self.evaluator = FinalEvaluator(
            dataset_dir=self.dataset_dir,
            db_manager=self.db_manager,
            brief_retriever=self.brief_retriever,
            evidence_retriever=self.evidence_retriever,
        )
        self._orchestrator = orchestrator

    def _build_orchestrator(self) -> tuple[GrowthOrbitOrchestrator, bool, int]:
        if self._orchestrator is not None:
            redis_ok = self._orchestrator.cache.redis.health_check()
            rag_cnt = (
                self._orchestrator._rag_retriever.vector_store.count()
                if self._orchestrator._rag_retriever is not None
                else 0
            )
            return self._orchestrator, redis_ok, rag_cnt

        # Probe Redis once at startup so an absent Redis server falls back immediately without per-case socket stalls.
        probe_redis = RedisManager()
        redis_ok = probe_redis.health_check()
        cache_service = (
            GrowthOrbitCacheService(redis_manager=probe_redis)
            if redis_ok
            else GrowthOrbitCacheService(redis_manager=RedisManager(config=RedisConfig(enabled=False)))
        )

        rag_retriever: CampaignKnowledgeRetriever | None = None
        rag_cnt = 0
        if self.enable_rag:
            rag_retriever = CampaignKnowledgeRetriever(
                loader=DocumentLoader(dataset_dir=self.dataset_dir, repo_root=self.repo_root),
                chunker=DocumentChunker(),
                embedder=EmbeddingManager(),
                vector_store=ChromaVectorStore(),
            )
            rag_cnt = rag_retriever.build_index(include_measurement_definitions=True)

        gemini_client = GeminiClient()
        orch = GrowthOrbitOrchestrator(
            dataset_dir=self.dataset_dir,
            repo_root=self.repo_root,
            db_manager=self.db_manager,
            brief_retriever=self.brief_retriever,
            evidence_retriever=self.evidence_retriever,
            rag_retriever=rag_retriever,
            auto_init_rag=False,
            cache_service=cache_service,
            gemini_client=gemini_client,
        )
        self._orchestrator = orch
        return orch, redis_ok, rag_cnt

    def _append_log(self, event: dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"ts": datetime.now(timezone.utc).isoformat(), **event}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _checkpoint_path(self, case_id: str) -> Path:
        return self.checkpoint_dir / f"{case_id}.json"

    def _load_valid_checkpoint(self, req: MarketingRequestRecord) -> dict[str, Any] | None:
        cp_path = self._checkpoint_path(req.case_id)
        if not cp_path.is_file():
            return None
        try:
            raw = json.loads(cp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if raw.get("case_id") != req.case_id or raw.get("status") != "completed":
            return None
        plan_dict = raw.get("plan")
        if not isinstance(plan_dict, dict):
            return None
        try:
            brief = self.brief_retriever.get_brief(req.campaign_id)
            evidence = self.evidence_retriever.retrieve_case_evidence(
                case_id=req.case_id,
                campaign_id=req.campaign_id,
                as_of=req.as_of,
                success_event=req.success_event,
                secondary_metric=req.secondary_metric,
                reference_delivery_ids=req.directives.reference_delivery_ids,
            )
            confidence = self._orchestrator.confidence_engine.assess(  # type: ignore[union-attr]
                request=req, evidence=evidence, brief=brief
            )
            verdict = RiskAndConstraintValidator.validate_plan(
                raw_plan=plan_dict, request=req, evidence=evidence, report=confidence
            )
            if not verdict.passed or verdict.validated_plan is None:
                return None
            return verdict.validated_plan.to_csv_row()
        except Exception:
            return None

    def _write_checkpoint(
        self,
        *,
        req: MarketingRequestRecord,
        status: str,
        plan: CaseOutputPlan | None,
        errors: list[str],
        metadata: dict[str, Any],
    ) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "case_id": req.case_id,
            "status": status,
            "plan": plan.model_dump(mode="json") if plan is not None else None,
            "errors": errors,
            "execution_metadata": {
                "status": metadata.get("status"),
                "node_history": metadata.get("node_history", []),
                "gemini_used_fallback": metadata.get("gemini_used_fallback", False),
                "redis_available": metadata.get("redis_available"),
            },
        }
        cp_path = self._checkpoint_path(req.case_id)
        tmp_cp = self.checkpoint_dir / f".{req.case_id}.json.tmp.{os.getpid()}"
        tmp_cp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_cp, cp_path)

    @staticmethod
    def _write_usage_report(
        *,
        usage_records: list[GeminiUsageRecord],
        total_cases: int,
        gemini_configured: bool,
        redis_available: bool,
        rag_chunks: int,
        duration_seconds: float,
    ) -> str:
        by_model: dict[str, dict[str, Any]] = {}
        total_prompt = 0
        total_cand = 0
        total_tokens = 0
        total_calls = len(usage_records)
        cache_hits = sum(1 for r in usage_records if r.cache_hit)

        for rec in usage_records:
            total_prompt += rec.prompt_tokens
            total_cand += rec.candidate_tokens
            total_tokens += rec.total_tokens
            bucket = by_model.setdefault(
                rec.model_name,
                {"calls": 0, "prompt_tokens": 0, "candidate_tokens": 0, "total_tokens": 0},
            )
            bucket["calls"] += 1
            bucket["prompt_tokens"] += rec.prompt_tokens
            bucket["candidate_tokens"] += rec.candidate_tokens
            bucket["total_tokens"] += rec.total_tokens

        avg_tokens = round(total_tokens / total_cases, 2) if total_cases > 0 else 0.0
        lines = [
            "# GrowthOrbit AI — Full-Run Usage Report (`usage_report.md`)",
            "",
            f"- **Total Scored Cases:** {total_cases}",
            f"- **Execution Duration:** {duration_seconds:.2f}s",
            f"- **Gemini Live API Configured:** {gemini_configured}",
            f"- **Redis Connected:** {redis_available}",
            f"- **RAG Indexed Chunks:** {rag_chunks}",
            f"- **Total Gemini Calls:** {total_calls} (Cache hits logged: {cache_hits})",
            f"- **Total Tokens:** {total_tokens} (Input: {total_prompt}, Output: {total_cand})",
            f"- **Average Tokens / Case:** {avg_tokens}",
            "- **Estimated Cost (USD):** $0.0000 (deterministic offline execution)"
            if not gemini_configured and total_calls == 0
            else "- **Estimated Cost (USD):** Computed from logged Gemini token counts above.",
            "",
            "## Per-Model Breakdown",
            "",
        ]
        if not by_model:
            lines.append("- No external Gemini API calls executed (deterministic advisory fallback active).")
        else:
            lines.extend(
                [
                    "| Model | Calls | Input Tokens | Output Tokens | Total Tokens |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for model_name, stats in sorted(by_model.items()):
                lines.append(
                    f"| `{model_name}` | {stats['calls']} | {stats['prompt_tokens']} | "
                    f"{stats['candidate_tokens']} | {stats['total_tokens']} |"
                )
        return "\n".join(lines) + "\n"

    def run(
        self,
        *,
        requests_csv: str | Path = "dataset/marketing_requests.csv",
        output_csv: str | Path = "output.csv",
        resume: bool = False,
        limit: int | None = None,
    ) -> BatchExecutionResult:
        """Execute all requests sequentially, validate completely, and atomically write output.csv."""
        t0 = time.monotonic()
        req_path = Path(requests_csv)
        out_path = Path(output_csv)

        # Reset run log when starting a non-resumed execution
        if not resume and self.log_path.is_file():
            self.log_path.unlink()

        requests = RequestParser.load_requests(req_path)
        if limit is not None:
            requests = requests[:limit]

        # Ensure unique IDs and expected scored count when enforced
        unique_ids = {r.case_id for r in requests}
        if len(unique_ids) != len(requests):
            raise ValueError(f"Duplicate case_ids detected in {req_path}")
        if self.expected_case_count is not None and limit is None and len(requests) != self.expected_case_count:
            raise ValueError(
                f"Expected {self.expected_case_count} unique scored requests in {req_path}, found {len(requests)}."
            )

        orchestrator, redis_ok, rag_cnt = self._build_orchestrator()
        gemini_configured = orchestrator.gemini.is_configured

        self._append_log(
            {
                "event": "batch_start",
                "requests_csv": str(req_path),
                "output_csv": str(out_path),
                "total_requests": len(requests),
                "resume": resume,
                "redis_available": redis_ok,
                "gemini_configured": gemini_configured,
                "rag_chunks": rag_cnt,
            }
        )

        rows_by_case: dict[str, dict[str, Any]] = {}
        failed_errors: dict[str, list[str]] = {}
        resumed_count = 0
        completed_count = 0

        for req in requests:
            if resume:
                cached_row = self._load_valid_checkpoint(req)
                if cached_row is not None:
                    rows_by_case[req.case_id] = cached_row
                    resumed_count += 1
                    completed_count += 1
                    self._append_log({"event": "case_resumed", "case_id": req.case_id})
                    continue

            try:
                state = orchestrator.run_case(req)
                meta = state.get("execution_metadata") or {}
                verdict = state.get("validation_result")
                plan = state.get("assembled_plan")
                case_errors = list(state.get("errors") or [])

                if (
                    meta.get("status") == "completed"
                    and verdict is not None
                    and verdict.passed
                    and plan is not None
                ):
                    row_dict = plan.to_csv_row()
                    rows_by_case[req.case_id] = row_dict
                    completed_count += 1
                    self._write_checkpoint(
                        req=req,
                        status="completed",
                        plan=plan,
                        errors=[],
                        metadata=meta,
                    )
                    self._append_log(
                        {
                            "event": "case_completed",
                            "case_id": req.case_id,
                            "allocations": len(plan.allocations_json),
                            "unallocated": plan.unallocated_budget_usd,
                            "gemini_used_fallback": meta.get("gemini_used_fallback", False),
                        }
                    )
                else:
                    err_list = case_errors or [
                        f"Case ended with status={meta.get('status')} validation_passed={getattr(verdict, 'passed', None)}"
                    ]
                    failed_errors[req.case_id] = err_list
                    self._write_checkpoint(
                        req=req,
                        status="failed",
                        plan=None,
                        errors=err_list,
                        metadata=meta,
                    )
                    self._append_log(
                        {"event": "case_failed", "case_id": req.case_id, "errors": err_list}
                    )
            except Exception as exc:
                err_list = [f"UNHANDLED_EXCEPTION: {type(exc).__name__}: {exc}"]
                failed_errors[req.case_id] = err_list
                self._write_checkpoint(
                    req=req,
                    status="failed",
                    plan=None,
                    errors=err_list,
                    metadata={"status": "exception"},
                )
                self._append_log(
                    {"event": "case_exception", "case_id": req.case_id, "error": str(exc)}
                )

        duration = round(time.monotonic() - t0, 2)
        usage_md = self._write_usage_report(
            usage_records=orchestrator.gemini.usage_records,
            total_cases=len(requests),
            gemini_configured=gemini_configured,
            redis_available=redis_ok,
            rag_chunks=rag_cnt,
            duration_seconds=duration,
        )
        self.usage_report_path.parent.mkdir(parents=True, exist_ok=True)
        self.usage_report_path.write_text(usage_md, encoding="utf-8")

        if failed_errors or len(rows_by_case) != len(requests):
            failure_payload = {
                "requests_csv": str(req_path),
                "total_requests": len(requests),
                "completed_cases": completed_count,
                "failed_cases": len(failed_errors),
                "failed_case_ids": sorted(failed_errors.keys()),
                "errors": failed_errors,
            }
            self.failure_report_path.parent.mkdir(parents=True, exist_ok=True)
            self.failure_report_path.write_text(
                json.dumps(failure_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            self._append_log(
                {
                    "event": "batch_aborted_failures",
                    "failed_cases": len(failed_errors),
                    "duration_seconds": duration,
                }
            )
            return BatchExecutionResult(
                succeeded=False,
                requests_csv=str(req_path),
                output_csv=str(out_path),
                total_requests=len(requests),
                completed_cases=completed_count,
                resumed_cases=resumed_count,
                failed_cases=len(failed_errors),
                failed_case_ids=sorted(failed_errors.keys()),
                errors=failed_errors,
                duration_seconds=duration,
                redis_available=redis_ok,
                gemini_configured=gemini_configured,
                rag_indexed_chunks=rag_cnt,
                evaluation_summary=None,
                log_path=str(self.log_path),
                failure_report_path=str(self.failure_report_path),
            )

        # Write staging CSV and verify 100% pass BEFORE atomically promoting output.csv
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
        try:
            with tmp_out.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=list(RiskAndConstraintValidator.CSV_HEADER),
                    lineterminator="\n",
                )
                writer.writeheader()
                for req in requests:
                    writer.writerow(rows_by_case[req.case_id])

            expected_for_eval = (
                self.expected_case_count if (limit is None and self.expected_case_count is not None) else len(requests)
            )
            eval_summary = self.evaluator.evaluate_csv(
                requests_csv=req_path,
                output_csv=tmp_out,
                expected_case_count=expected_for_eval,
            )
            display_summary = (
                eval_summary.model_copy(update={"output_csv": str(out_path)})
                if eval_summary.passed
                else eval_summary
            )

            self.final_report_path.parent.mkdir(parents=True, exist_ok=True)
            self.final_report_path.write_text(
                self.evaluator.render_final_report_markdown(display_summary), encoding="utf-8"
            )
            self.per_case_report_path.parent.mkdir(parents=True, exist_ok=True)
            self.per_case_report_path.write_text(
                self.evaluator.render_per_case_evaluation_markdown(display_summary), encoding="utf-8"
            )

            if not eval_summary.passed:
                failure_payload = {
                    "requests_csv": str(req_path),
                    "total_requests": len(requests),
                    "failed_cases": eval_summary.failed_cases,
                    "schema_errors": eval_summary.schema_errors,
                    "unresolved_cases": eval_summary.unresolved_cases,
                }
                self.failure_report_path.parent.mkdir(parents=True, exist_ok=True)
                self.failure_report_path.write_text(
                    json.dumps(failure_payload, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                tmp_out.unlink(missing_ok=True)
                self._append_log(
                    {
                        "event": "final_evaluation_failed",
                        "failed_cases": eval_summary.failed_cases,
                        "duration_seconds": duration,
                    }
                )
                return BatchExecutionResult(
                    succeeded=False,
                    requests_csv=str(req_path),
                    output_csv=str(out_path),
                    total_requests=len(requests),
                    completed_cases=completed_count,
                    resumed_cases=resumed_count,
                    failed_cases=eval_summary.failed_cases,
                    failed_case_ids=[c["case_id"] for c in eval_summary.unresolved_cases],
                    errors={
                        c["case_id"]: c.get("errors", [c.get("reason", "Evaluation failed")])
                        for c in eval_summary.unresolved_cases
                    },
                    duration_seconds=duration,
                    redis_available=redis_ok,
                    gemini_configured=gemini_configured,
                    rag_indexed_chunks=rag_cnt,
                    evaluation_summary=eval_summary,
                    log_path=str(self.log_path),
                    failure_report_path=str(self.failure_report_path),
                )

            # Atomic rename ONLY after final validation succeeds!
            os.replace(tmp_out, out_path)
            if self.failure_report_path.is_file():
                self.failure_report_path.unlink()
        finally:
            if tmp_out.is_file():
                tmp_out.unlink(missing_ok=True)

        self._append_log(
            {
                "event": "batch_completed_verified",
                "total_cases": eval_summary.total_rows_in_output,
                "allocated_usd": eval_summary.total_allocated_budget_usd,
                "unallocated_usd": eval_summary.total_unallocated_budget_usd,
                "duration_seconds": duration,
            }
        )
        return BatchExecutionResult(
            succeeded=True,
            requests_csv=str(req_path),
            output_csv=str(out_path),
            total_requests=len(requests),
            completed_cases=completed_count,
            resumed_cases=resumed_count,
            failed_cases=0,
            duration_seconds=duration,
            redis_available=redis_ok,
            gemini_configured=gemini_configured,
            rag_indexed_chunks=rag_cnt,
            evaluation_summary=eval_summary,
            log_path=str(self.log_path),
            failure_report_path=None,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GrowthOrbit AI Stage 7 Production Batch Runner")
    parser.add_argument("--requests", default="dataset/marketing_requests.csv")
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--checkpoint-dir", default="code/evaluation/checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--disable-rag", action="store_true")
    parser.add_argument("--expected-count", type=int, default=500)
    args = parser.parse_args(argv)

    expected = None if args.expected_count <= 0 else args.expected_count
    runner = GrowthOrbitBatchRunner(
        dataset_dir=args.dataset_dir,
        repo_root=".",
        checkpoint_dir=args.checkpoint_dir,
        enable_rag=not args.disable_rag,
        expected_case_count=expected,
    )
    res = runner.run(
        requests_csv=args.requests,
        output_csv=args.output,
        resume=args.resume,
        limit=args.limit,
    )
    print(
        f"GrowthOrbit Batch {'SUCCEEDED' if res.succeeded else 'FAILED'}: "
        f"completed={res.completed_cases}/{res.total_requests}, "
        f"resumed={res.resumed_cases}, failed={res.failed_cases}, "
        f"duration={res.duration_seconds:.2f}s"
    )
    return 0 if res.succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
