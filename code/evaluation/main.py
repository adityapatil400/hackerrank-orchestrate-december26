"""CLI entry point for independent Stage 7 output.csv evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from evaluation.final_evaluator import FinalEvaluator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate GrowthOrbit AI output.csv")
    parser.add_argument("--requests", default="dataset/marketing_requests.csv")
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--expected-count", type=int, default=500)
    parser.add_argument(
        "--report-out",
        default="code/evaluation/FINAL_EVALUATION_REPORT.md",
    )
    parser.add_argument(
        "--per-case-out",
        default="code/evaluation/evaluation.md",
    )
    args = parser.parse_args(argv)

    expected = None if args.expected_count <= 0 else args.expected_count
    evaluator = FinalEvaluator(dataset_dir=args.dataset_dir)
    summary = evaluator.evaluate_csv(
        requests_csv=args.requests,
        output_csv=args.output,
        expected_case_count=expected,
    )

    if args.report_out:
        Path(args.report_out).write_text(
            evaluator.render_final_report_markdown(summary), encoding="utf-8"
        )
    if args.per_case_out:
        Path(args.per_case_out).write_text(
            evaluator.render_per_case_evaluation_markdown(summary), encoding="utf-8"
        )

    print(
        f"Evaluation {'PASSED' if summary.passed else 'FAILED'}: "
        f"{summary.successful_cases}/{summary.total_cases_in_requests} passed, "
        f"allocated=${summary.total_allocated_budget_usd:,.2f}, "
        f"unallocated=${summary.total_unallocated_budget_usd:,.2f}"
    )
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
