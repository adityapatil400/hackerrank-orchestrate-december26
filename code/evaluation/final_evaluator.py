"""Final independent evaluator for Stage 7 GrowthOrbit AI output.csv verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from tools.brief_retriever import BriefRetriever
from tools.confidence_engine import EvidenceConfidenceEngine
from tools.database_manager import DatabaseManager
from tools.evidence_retriever import EvidenceRetriever
from tools.optimizer import BudgetOptimizationEngine
from tools.request_parser import MarketingRequestRecord, RequestParser
from tools.validator import CaseOutputPlan, RiskAndConstraintValidator


class CaseEvaluationRecord(BaseModel):
    """Per-case independent verification verdict for output.csv."""

    case_id: str
    campaign_id: str
    objective: str
    as_of: str
    passed: bool
    verdict: str  # PASS | FAIL
    budget_usd: float
    allocated_usd: float
    unallocated_usd: float
    allocation_count: int
    evidence_ref_count: int
    excluded_post_cutoff_count: int
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class FinalEvaluationSummary(BaseModel):
    """Complete audit report produced by FinalEvaluator."""

    requests_csv: str
    output_csv: str
    expected_case_count: int | None = None
    total_cases_in_requests: int
    total_rows_in_output: int
    successful_cases: int
    failed_cases: int
    validation_failures: int
    missing_case_ids: list[str] = Field(default_factory=list)
    duplicate_case_ids: list[str] = Field(default_factory=list)
    unexpected_case_ids: list[str] = Field(default_factory=list)
    schema_errors: list[str] = Field(default_factory=list)
    total_budget_usd: float
    total_allocated_budget_usd: float
    total_unallocated_budget_usd: float
    objective_counts: dict[str, int] = Field(default_factory=dict)
    warning_count: int = 0
    unresolved_cases: list[dict[str, Any]] = Field(default_factory=list)
    case_verdicts: list[CaseEvaluationRecord] = Field(default_factory=list)
    passed: bool = False


class FinalEvaluator:
    """Independently audits generated output.csv against SQLite, constraints, and as_of rules."""

    def __init__(
        self,
        *,
        dataset_dir: str | Path = "dataset",
        db_manager: DatabaseManager | None = None,
        brief_retriever: BriefRetriever | None = None,
        evidence_retriever: EvidenceRetriever | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.db_manager = db_manager or DatabaseManager(self.dataset_dir)
        self.brief_retriever = brief_retriever or BriefRetriever(self.dataset_dir / "campaign_briefs")
        self.evidence_retriever = evidence_retriever or EvidenceRetriever(
            self.db_manager, dataset_dir=self.dataset_dir
        )

    def evaluate_csv(
        self,
        *,
        requests_csv: str | Path,
        output_csv: str | Path,
        expected_case_count: int | None = 500,
    ) -> FinalEvaluationSummary:
        """Validate schema, row uniqueness, JSON payloads, financial totals, and constraints."""
        req_path = Path(requests_csv)
        out_path = Path(output_csv)

        requests: list[MarketingRequestRecord] = RequestParser.load_requests(req_path)
        req_map = {r.case_id: r for r in requests}
        expected_ids = [r.case_id for r in requests]
        expected_id_set = set(expected_ids)

        objective_counts: dict[str, int] = {}
        for r in requests:
            objective_counts[r.objective] = objective_counts.get(r.objective, 0) + 1

        schema_errors: list[str] = []
        if expected_case_count is not None and len(requests) != expected_case_count:
            schema_errors.append(
                f"Expected {expected_case_count} unique scored requests in {req_path}, found {len(requests)}."
            )

        if not out_path.is_file():
            schema_errors.append(f"Missing output CSV file: {out_path}")
            return FinalEvaluationSummary(
                requests_csv=str(req_path),
                output_csv=str(out_path),
                expected_case_count=expected_case_count,
                total_cases_in_requests=len(requests),
                total_rows_in_output=0,
                successful_cases=0,
                failed_cases=len(requests),
                validation_failures=len(requests),
                missing_case_ids=expected_ids,
                schema_errors=schema_errors,
                total_budget_usd=round(sum(r.budget_usd for r in requests), 2),
                total_allocated_budget_usd=0.0,
                total_unallocated_budget_usd=0.0,
                objective_counts=objective_counts,
                unresolved_cases=[{"case_id": cid, "reason": "Missing output CSV"} for cid in expected_ids],
                passed=False,
            )

        raw_rows: list[dict[str, str]] = []
        with out_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            actual_cols = tuple(reader.fieldnames or ())
            if actual_cols != RiskAndConstraintValidator.CSV_HEADER:
                schema_errors.append(
                    f"CSV header mismatch: expected {list(RiskAndConstraintValidator.CSV_HEADER)}, "
                    f"got {list(actual_cols)}"
                )
            for idx, row in enumerate(reader, start=1):
                if None in row or any(k not in RiskAndConstraintValidator.CSV_HEADER for k in row):
                    schema_errors.append(f"Row {idx} has unexpected or missing CSV columns.")
                raw_rows.append({k: (v if v is not None else "") for k, v in row.items() if k is not None})

        seen_ids: set[str] = set()
        duplicate_ids: list[str] = []
        unexpected_ids: list[str] = []
        rows_by_id: dict[str, dict[str, str]] = {}

        for row in raw_rows:
            cid = str(row.get("case_id", "")).strip()
            if not cid:
                schema_errors.append("Encountered row with empty case_id.")
                continue
            if cid in seen_ids:
                duplicate_ids.append(cid)
                continue
            seen_ids.add(cid)
            if cid not in expected_id_set:
                unexpected_ids.append(cid)
            rows_by_id[cid] = row

        missing_ids = [cid for cid in expected_ids if cid not in seen_ids]
        if expected_case_count is not None and len(raw_rows) != expected_case_count:
            schema_errors.append(
                f"Expected {expected_case_count} data rows in {out_path}, found {len(raw_rows)}."
            )

        case_verdicts: list[CaseEvaluationRecord] = []
        unresolved_cases: list[dict[str, Any]] = []
        total_budget = 0.0
        total_alloc = 0.0
        total_unalloc = 0.0
        successful_cases = 0
        failed_cases = 0
        validation_failures = 0
        warning_count = 0

        for req in requests:
            total_budget += float(req.budget_usd)
            row = rows_by_id.get(req.case_id)
            if row is None:
                failed_cases += 1
                validation_failures += 1
                msg = "Missing row in output.csv"
                case_verdicts.append(
                    CaseEvaluationRecord(
                        case_id=req.case_id,
                        campaign_id=req.campaign_id,
                        objective=req.objective,
                        as_of=req.as_of,
                        passed=False,
                        verdict="FAIL",
                        budget_usd=req.budget_usd,
                        allocated_usd=0.0,
                        unallocated_usd=0.0,
                        allocation_count=0,
                        evidence_ref_count=0,
                        excluded_post_cutoff_count=0,
                        errors=[msg],
                    )
                )
                unresolved_cases.append({"case_id": req.case_id, "errors": [msg]})
                continue

            row_errors: list[str] = []
            row_warnings: list[str] = []

            # Explicit JSON parse check for all 5 JSON columns
            for col in (
                "allocations_json",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
            ):
                raw_json = row.get(col, "")
                try:
                    decoded = json.loads(raw_json)
                    if not isinstance(decoded, list):
                        row_errors.append(f"{col} must decode to JSON array.")
                except (json.JSONDecodeError, TypeError) as exc:
                    row_errors.append(f"Invalid JSON in {col}: {exc}")

            try:
                unalloc_val = float(row.get("unallocated_budget_usd", ""))
                if unalloc_val < -1e-9:
                    row_errors.append(f"Negative unallocated_budget_usd: {unalloc_val}")
            except (TypeError, ValueError):
                unalloc_val = 0.0
                row_errors.append(
                    f"Invalid numeric unallocated_budget_usd: {row.get('unallocated_budget_usd')!r}"
                )

            alloc_sum = 0.0
            alloc_cnt = 0
            ev_ref_cnt = 0
            excluded_cnt = 0

            if not row_errors:
                brief = self.brief_retriever.get_brief(req.campaign_id)
                evidence = self.evidence_retriever.retrieve_case_evidence(
                    case_id=req.case_id,
                    campaign_id=req.campaign_id,
                    as_of=req.as_of,
                    success_event=req.success_event,
                    secondary_metric=req.secondary_metric,
                    reference_delivery_ids=req.directives.reference_delivery_ids,
                )
                excluded_cnt = len(evidence.registry.excluded_ids())
                confidence = EvidenceConfidenceEngine.assess(
                    request=req, evidence=evidence, brief=brief
                )
                expected_opt = BudgetOptimizationEngine.optimize(
                    request=req, report=confidence
                )

                verdict = RiskAndConstraintValidator.validate_plan(
                    raw_plan=row,
                    request=req,
                    evidence=evidence,
                    report=confidence,
                )
                row_warnings.extend(w.message for w in verdict.warnings)
                if not verdict.passed or verdict.validated_plan is None:
                    row_errors.extend(f"[{e.code}] {e.message}" for e in verdict.errors)
                else:
                    plan: CaseOutputPlan = verdict.validated_plan
                    alloc_sum = sum(float(a.allocation_usd) for a in plan.allocations_json)
                    alloc_cnt = len(plan.allocations_json)
                    ev_ref_cnt = len(plan.evidence_refs_json)
                    unalloc_val = float(plan.unallocated_budget_usd)

                    # Confirm allocations match deterministic optimizer total & per-placement amounts
                    expected_map = {
                        (a.ad_variant_id, a.scope_id): round(float(a.allocation_usd), 2)
                        for a in expected_opt.allocations
                    }
                    actual_map = {
                        (a.ad_variant_id, a.scope.scope_id): round(float(a.allocation_usd), 2)
                        for a in plan.allocations_json
                    }
                    if actual_map != expected_map:
                        row_errors.append(
                            f"Allocations mismatch deterministic optimizer: actual={actual_map} != expected={expected_map}"
                        )
                    if abs(unalloc_val - float(expected_opt.unallocated_budget_usd)) > 1e-6:
                        row_errors.append(
                            f"Unallocated budget {unalloc_val} != deterministic optimizer {expected_opt.unallocated_budget_usd}"
                        )

            total_alloc += alloc_sum
            total_unalloc += unalloc_val
            warning_count += len(row_warnings)

            if row_errors:
                failed_cases += 1
                validation_failures += 1
                unresolved_cases.append({"case_id": req.case_id, "errors": row_errors})
            else:
                successful_cases += 1

            case_verdicts.append(
                CaseEvaluationRecord(
                    case_id=req.case_id,
                    campaign_id=req.campaign_id,
                    objective=req.objective,
                    as_of=req.as_of,
                    passed=(len(row_errors) == 0),
                    verdict="PASS" if not row_errors else "FAIL",
                    budget_usd=round(float(req.budget_usd), 2),
                    allocated_usd=round(alloc_sum, 2),
                    unallocated_usd=round(unalloc_val, 2),
                    allocation_count=alloc_cnt,
                    evidence_ref_count=ev_ref_cnt,
                    excluded_post_cutoff_count=excluded_cnt,
                    errors=row_errors,
                    warnings=row_warnings,
                )
            )

        all_passed = (
            len(schema_errors) == 0
            and len(missing_ids) == 0
            and len(duplicate_ids) == 0
            and len(unexpected_ids) == 0
            and failed_cases == 0
            and validation_failures == 0
            and (expected_case_count is None or len(requests) == expected_case_count)
            and abs((total_alloc + total_unalloc) - total_budget) <= 1e-3
        )

        return FinalEvaluationSummary(
            requests_csv=str(req_path),
            output_csv=str(out_path),
            expected_case_count=expected_case_count,
            total_cases_in_requests=len(requests),
            total_rows_in_output=len(raw_rows),
            successful_cases=successful_cases,
            failed_cases=failed_cases,
            validation_failures=validation_failures,
            missing_case_ids=missing_ids,
            duplicate_case_ids=duplicate_ids,
            unexpected_case_ids=unexpected_ids,
            schema_errors=schema_errors,
            total_budget_usd=round(total_budget, 2),
            total_allocated_budget_usd=round(total_alloc, 2),
            total_unallocated_budget_usd=round(total_unalloc, 2),
            objective_counts=objective_counts,
            warning_count=warning_count,
            unresolved_cases=unresolved_cases,
            case_verdicts=case_verdicts,
            passed=all_passed,
        )

    @staticmethod
    def render_final_report_markdown(summary: FinalEvaluationSummary) -> str:
        """Render FINAL_EVALUATION_REPORT.md with summary metrics, objective breakdown, and issues."""
        lines: list[str] = [
            "# Final Evaluation Report — GrowthOrbit AI (Stage 7)",
            "",
            f"- **Requests CSV:** `{summary.requests_csv}`",
            f"- **Output CSV:** `{summary.output_csv}`",
            f"- **Overall Status:** **{'PASS' if summary.passed else 'FAIL'}**",
            "",
            "## 1. Case & Budget Summary",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Total cases processed | {summary.total_rows_in_output} / {summary.total_cases_in_requests} |",
            f"| Successful cases | {summary.successful_cases} |",
            f"| Failed cases | {summary.failed_cases} |",
            f"| Validation failures | {summary.validation_failures} |",
            f"| Missing case IDs | {len(summary.missing_case_ids)} |",
            f"| Duplicate case IDs | {len(summary.duplicate_case_ids)} |",
            f"| Total request budget (USD) | ${summary.total_budget_usd:,.2f} |",
            f"| Total allocated budget (USD) | ${summary.total_allocated_budget_usd:,.2f} |",
            f"| Total unallocated budget (USD) | ${summary.total_unallocated_budget_usd:,.2f} |",
            f"| Budget reconciliation delta | ${abs((summary.total_allocated_budget_usd + summary.total_unallocated_budget_usd) - summary.total_budget_usd):,.4f} |",
            f"| Total warnings | {summary.warning_count} |",
            "",
            "## 2. Objective-Wise Case Counts",
            "",
            "| Objective | Case Count |",
            "| --- | --- |",
        ]
        for obj, cnt in sorted(summary.objective_counts.items()):
            lines.append(f"| `{obj}` | {cnt} |")

        lines.extend(["", "## 3. Schema & Integrity Checks", ""])
        if summary.schema_errors:
            for err in summary.schema_errors:
                lines.append(f"- **Schema Error:** {err}")
        else:
            lines.append(
                f"- Exact 8-column header, unique `case_id` coverage ({summary.total_rows_in_output} rows), "
                "valid JSON arrays, strict `as_of` cutoff provenance, and deterministic budget/constraint reconciliation verified."
            )

        lines.extend(["", "## 4. Unresolved Cases / Warnings", ""])
        if not summary.unresolved_cases and summary.warning_count == 0:
            lines.append("- None. All cases passed deterministic validation with 0 warnings.")
        else:
            if summary.unresolved_cases:
                lines.append(f"- **Unresolved cases ({len(summary.unresolved_cases)}):**")
                for item in summary.unresolved_cases[:50]:
                    lines.append(f"  - `{item.get('case_id')}`: {item.get('errors') or item.get('reason')}")
            else:
                lines.append("- **Unresolved cases:** 0")
            if summary.warning_count > 0:
                lines.append(f"- **Advisory validation warnings observed across cases:** {summary.warning_count}")

        return "\n".join(lines) + "\n"

    @staticmethod
    def render_per_case_evaluation_markdown(summary: FinalEvaluationSummary) -> str:
        """Render code/evaluation/evaluation.md with one verdict per scored case_id."""
        lines: list[str] = [
            "# GrowthOrbit AI — Per-Case Evaluation Audit (`evaluation.md`)",
            "",
            f"- **Overall Verdict:** **{'PASS' if summary.passed else 'FAIL'}**",
            f"- **Passed / Total:** `{summary.successful_cases} / {summary.total_cases_in_requests}`",
            f"- **Failed:** `{summary.failed_cases}` | **Warnings:** `{summary.warning_count}`",
            "",
            "| case_id | campaign_id | objective | as_of | verdict | allocated_usd | unallocated_usd | excluded_post_cutoff | notes |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for rec in summary.case_verdicts:
            note = "; ".join(rec.errors) if rec.errors else (
                f"Evidence={rec.evidence_ref_count} refs; Allocations={rec.allocation_count}; cutoff-verified"
            )
            note = note.replace("|", "/").replace("\n", " ")
            lines.append(
                f"| `{rec.case_id}` | `{rec.campaign_id}` | `{rec.objective}` | `{rec.as_of}` | "
                f"**{rec.verdict}** | ${rec.allocated_usd:g} | ${rec.unallocated_usd:g} | "
                f"{rec.excluded_post_cutoff_count} | {note} |"
            )
        return "\n".join(lines) + "\n"
