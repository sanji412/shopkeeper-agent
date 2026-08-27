"""Serialize evaluation runs into JSON details and Markdown summaries."""

import json
import re
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from app.evaluation.models import CaseResult, EvaluationRun

SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"https?://[^\s/:@]+:[^@\s/]+@", re.IGNORECASE),
    re.compile(r"\bbearer\s+[A-Za-z0-9][A-Za-z0-9._~+/=-]{7,}", re.IGNORECASE),
    re.compile(
        r"\bauthorization\s*:\s*(?:basic|bearer)\s+"
        r"[A-Za-z0-9][A-Za-z0-9._~+/=-]{7,}",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:[?&]|\b|[\"'])(?:[A-Za-z0-9]+[_-])*"
        r"(?:api[_-]?key|access[_-]?token|token|password|passwd|secret)"
        r"[\"']?\s*[:=]\s*[\"']?[^&\s\"'|}]{4,}",
        re.IGNORECASE,
    ),
)
LATENCY_SCOPE_LABELS = {
    "agent_sse": "Agent SSE（不含标准 SQL）",
    "agent_and_gold_sql_legacy": "旧版 Agent + 标准 SQL 混合耗时",
}


class ReportSecurityError(ValueError):
    """Raised when report content appears to contain a secret."""


def write_reports(
    run: EvaluationRun, output_dir: Path, report_path: Path
) -> tuple[Path, Path]:
    """Write timestamped JSON details and the latest Markdown report."""

    payload = asdict(run)
    json_text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    markdown = _render_markdown(run)
    _reject_secrets(json_text, markdown)

    timestamp = (
        datetime.fromisoformat(run.started_at)
        .astimezone(UTC)
        .strftime("%Y%m%dT%H%M%SZ")
    )
    json_path = output_dir / f"eval-{timestamp}.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json_text + "\n", encoding="utf-8")
    report_path.write_text(markdown, encoding="utf-8")
    return json_path, report_path


def _render_markdown(run: EvaluationRun) -> str:
    summary = run.summary
    lines = [
        "# Text-to-SQL 评测报告",
        "",
        f"- 运行时间（UTC）：`{_safe_cell(run.started_at)}`",
        f"- 模型：`{_safe_cell(run.model_name)}`",
        f"- 接口：`{_safe_cell(run.endpoint)}`",
        f"- 延迟口径：`{_safe_cell(LATENCY_SCOPE_LABELS[run.latency_scope])}`",
        "- 运行方式：30 条固定用例串行调用真实 Agent SSE 接口",
        "",
        "## 总体指标",
        "",
        "| 指标 | 结果 |",
        "| --- | ---: |",
        f"| 总用例数 | {summary.total_cases} |",
        f"| 返回结果用例数 | {summary.completed_cases} |",
        f"| 执行成功率 | {_percent(summary.execution_success_rate)} |",
        f"| 结果准确率 | {_percent(summary.execution_accuracy)} |",
        f"| 字段结构一致率 | {_percent(summary.schema_match_rate)} |",
        f"| 平均延迟 | {summary.average_latency_ms:.2f} ms |",
        f"| P50 延迟 | {summary.p50_latency_ms:.2f} ms |",
        f"| P95 延迟 | {summary.p95_latency_ms:.2f} ms |",
        f"| 自动纠错率 | {_percent(summary.correction_rate)} |",
        "",
        "## 分难度准确率",
        "",
        "| 难度 | 准确率 |",
        "| --- | ---: |",
    ]
    lines.extend(
        f"| {_safe_cell(difficulty)} | {_percent(accuracy)} |"
        for difficulty, accuracy in summary.accuracy_by_difficulty.items()
    )
    lines.extend(
        [
            "",
            "## 分类别准确率",
            "",
            "| 类别 | 准确率 |",
            "| --- | ---: |",
        ]
    )
    lines.extend(
        f"| {_safe_cell(category)} | {_percent(accuracy)} |"
        for category, accuracy in summary.accuracy_by_category.items()
    )
    lines.extend(
        [
            "",
            "## 失败原因",
            "",
            "| 原因 | 数量 |",
            "| --- | ---: |",
        ]
    )
    if summary.failure_reasons:
        lines.extend(
            f"| {_safe_cell(reason)} | {count} |"
            for reason, count in summary.failure_reasons.items()
        )
    else:
        lines.append("| 无 | 0 |")

    lines.extend(
        [
            "",
            "## 失败用例",
            "",
            "| ID | 问题 | 失败类型 | 说明 |",
            "| --- | --- | --- | --- |",
        ]
    )
    failed_cases = [case for case in run.cases if not case.execution_match]
    if failed_cases:
        lines.extend(_failed_case_row(case) for case in failed_cases)
    else:
        lines.append("| - | 无失败用例 | - | - |")

    lines.extend(
        [
            "",
            "> 本报告由一次真实、串行的端到端评测自动生成；准确率和延迟均来自同一次运行，未进行人工修改。",
            "",
        ]
    )
    return "\n".join(lines)


def _failed_case_row(case: CaseResult) -> str:
    error_type = case.error_type or "result_mismatch"
    message = case.error_message or "执行结果与标准 SQL 结果不一致"
    bounded_message = message[:160]
    return (
        f"| {_safe_cell(case.case_id)} | {_safe_cell(case.question)} | "
        f"{_safe_cell(error_type)} | {_safe_cell(bounded_message)} |"
    )


def _percent(value: float) -> str:
    return f"{value:.2%}"


def _safe_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _reject_secrets(*contents: str) -> None:
    if any(
        pattern.search(content)
        for content in contents
        for pattern in SECRET_PATTERNS
    ):
        raise ReportSecurityError("报告包含疑似 API Key 的敏感信息，已拒绝写入")
