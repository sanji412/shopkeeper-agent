"""Command-line entrypoint for the 30-case Text-to-SQL benchmark."""

import argparse
import asyncio
import sys
from pathlib import Path

from app.clients.mysql_client_manager import dw_mysql_client_manager
from app.conf.app_config import app_config
from app.evaluation.dataset import load_cases
from app.evaluation.models import CaseResult, EvaluationRun, EvaluationSummary
from app.evaluation.report import write_reports
from app.evaluation.runner import run_evaluation
from app.evaluation.sse import AgentClient
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository

INFRASTRUCTURE_ERROR_TYPES = {
    "agent_client_error",
    "comparison_error",
    "gold_sql_error",
    "http_error",
    "invalid_result",
    "missing_result",
    "sse_parse_error",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the public CLI with stable, documented defaults."""

    parser = argparse.ArgumentParser(
        description="运行 30 条 Text-to-SQL 端到端评测并生成报告"
    )
    parser.add_argument("--cases", type=Path, default=Path("evals/cases.json"))
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8000/api/query",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output-dir", type=Path, default=Path("evals/results"))
    parser.add_argument(
        "--report", type=Path, default=Path("evals/reports/latest.md")
    )
    return parser


def format_progress(completed: int, total: int, result: CaseResult) -> str:
    """Format one concise terminal progress line."""

    if result.error_type:
        status = result.error_type.upper()
    elif result.execution_match:
        status = "PASS"
    else:
        status = "MISMATCH"
    correction = " corrected" if result.corrected else ""
    return (
        f"[{completed}/{total}] {result.case_id} {status}{correction} "
        f"{result.latency_ms:.2f} ms"
    )


def print_progress(completed: int, total: int, result: CaseResult) -> None:
    print(format_progress(completed, total, result), flush=True)


async def async_main(args: argparse.Namespace) -> int:
    """Run the benchmark and return a process-style exit code."""

    cases = load_cases(args.cases)
    print(f"开始评测：{len(cases)} 条用例，模型 {app_config.llm.model_name}")

    dw_mysql_client_manager.init()
    try:
        async with dw_mysql_client_manager.session_factory() as session:
            repository = DWMySQLRepository(session)
            async with AgentClient(args.endpoint, args.timeout) as client:
                run = await run_evaluation(
                    cases=cases,
                    repository=repository,
                    agent_client=client,
                    model_name=app_config.llm.model_name,
                    endpoint=args.endpoint,
                    progress_callback=print_progress,
                )

    finally:
        await dw_mysql_client_manager.close()

    _print_summary(run.summary)
    output_paths = publish_reports_if_valid(
        run,
        output_dir=args.output_dir,
        report_path=args.report,
    )
    if output_paths is None:
        print("评测基础设施异常：未覆盖最新基线报告", file=sys.stderr)
        return 1

    json_path, report_path = output_paths
    print(f"JSON 明细：{json_path}")
    print(f"Markdown 报告：{report_path}")
    return 0


def has_infrastructure_errors(results: list[CaseResult]) -> bool:
    """Return whether a run contains evaluator or service infrastructure failures."""

    has_explicit_infrastructure_error = any(
        result.error_type in INFRASTRUCTURE_ERROR_TYPES for result in results
    )
    all_agent_requests_timed_out = bool(results) and all(
        result.error_type == "timeout" for result in results
    )
    return has_explicit_infrastructure_error or all_agent_requests_timed_out


def publish_reports_if_valid(
    run: EvaluationRun, output_dir: Path, report_path: Path
) -> tuple[Path, Path] | None:
    """Publish a baseline only when evaluator infrastructure stayed healthy."""

    if has_infrastructure_errors(run.cases):
        return None
    return write_reports(run, output_dir=output_dir, report_path=report_path)


def _print_summary(summary: EvaluationSummary) -> None:
    print("评测完成")
    print(
        f"执行成功率 {summary.execution_success_rate:.2%} | "
        f"结果准确率 {summary.execution_accuracy:.2%} | "
        f"P50 {summary.p50_latency_ms:.2f} ms | "
        f"P95 {summary.p95_latency_ms:.2f} ms | "
        f"纠错率 {summary.correction_rate:.2%}"
    )


def main() -> None:
    args = build_parser().parse_args()
    try:
        exit_code = asyncio.run(async_main(args))
    except Exception as exc:
        print(f"评测基础设施错误：{exc}", file=sys.stderr)
        exit_code = 1
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
