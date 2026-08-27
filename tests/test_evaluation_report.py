import json
from dataclasses import replace

import pytest

from app.evaluation.models import (
    CaseResult,
    EvaluationRun,
    EvaluationSummary,
)
from app.evaluation.report import ReportSecurityError, write_reports


def _run(error_message: str = "结果不一致") -> EvaluationRun:
    summary = EvaluationSummary(
        total_cases=2,
        completed_cases=2,
        execution_success_rate=1.0,
        execution_accuracy=0.5,
        schema_match_rate=0.5,
        accuracy_by_difficulty={"easy": 1.0, "medium": 0.0},
        accuracy_by_category={"aggregation": 0.5},
        average_latency_ms=150.0,
        p50_latency_ms=150.0,
        p95_latency_ms=195.0,
        correction_rate=0.5,
        failure_reasons={"result_mismatch": 1},
    )
    cases = [
        CaseResult(
            case_id="easy-01",
            difficulty="easy",
            category="aggregation",
            question="统计销售额",
            success=True,
            execution_match=True,
            schema_match=True,
            corrected=False,
            latency_ms=100.0,
            expected_result=[{"销售额": 10}],
            actual_result=[{"销售额": 10}],
        ),
        CaseResult(
            case_id="medium-01",
            difficulty="medium",
            category="aggregation",
            question="按地区统计销售额",
            success=True,
            execution_match=False,
            schema_match=False,
            corrected=True,
            latency_ms=200.0,
            expected_result=[{"大区": "华北", "销售额": 10}],
            actual_result=[{"大区": "华北", "销售额": 9}],
            error_message=error_message,
        ),
    ]
    return EvaluationRun(
        started_at="2026-08-27T10:00:00+00:00",
        model_name="deepseek-chat",
        endpoint="http://127.0.0.1:8000/api/query",
        summary=summary,
        cases=cases,
    )


def test_write_reports_creates_json_and_readable_markdown(tmp_path):
    json_path, markdown_path = write_reports(
        _run(),
        tmp_path / "results",
        tmp_path / "reports" / "latest.md",
    )

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")

    assert json_path.name == "eval-20260827T100000Z.json"
    assert payload["summary"]["execution_accuracy"] == 0.5
    assert payload["latency_scope"] == "agent_sse"
    assert len(payload["cases"]) == 2
    assert "Text-to-SQL 评测报告" in markdown
    assert "Agent SSE（不含标准 SQL）" in markdown
    assert "easy" in markdown
    assert "失败用例" in markdown
    assert "medium-01" in markdown
    assert "sk-" not in json_path.read_text(encoding="utf-8")
    assert "sk-" not in markdown


def test_write_reports_labels_legacy_mixed_latency(tmp_path):
    legacy_run = replace(_run(), latency_scope="agent_and_gold_sql_legacy")

    _, markdown_path = write_reports(
        legacy_run,
        tmp_path / "results",
        tmp_path / "latest.md",
    )

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "旧版 Agent + 标准 SQL 混合耗时" in markdown


def test_write_reports_refuses_api_key_shaped_content(tmp_path):
    fake_api_key = "sk-" + "secret123456"

    with pytest.raises(ReportSecurityError, match="敏感信息"):
        write_reports(
            _run(error_message=f"provider rejected {fake_api_key}"),
            tmp_path / "results",
            tmp_path / "latest.md",
        )


@pytest.mark.parametrize(
    "secret_text",
    [
        "request failed: https://example.com?api_key=plain-secret-value",
        "request failed: https://user:plain-password@example.com/api",
        "Authorization: Bearer plain-secret-token",
        "provider password=plain-secret-value",
        "LLM_API_KEY=plain-secret-value",
        '{"api_key":"plain-secret-value"}',
        "Authorization: Basic dXNlcjpwYXNzd29yZA==",
    ],
)
def test_write_reports_refuses_common_credential_formats(tmp_path, secret_text):
    with pytest.raises(ReportSecurityError, match="敏感信息"):
        write_reports(
            _run(error_message=secret_text),
            tmp_path / "results",
            tmp_path / "latest.md",
        )
