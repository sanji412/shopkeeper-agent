import asyncio
from pathlib import Path

from app.evaluation.metrics import summarize
from app.evaluation.models import AgentRun, EvaluationCase, EvaluationRun
from app.evaluation.runner import run_evaluation
from app.scripts.run_evaluation import (
    build_parser,
    format_progress,
    has_infrastructure_errors,
    publish_reports_if_valid,
)


class FakeRepository:
    def __init__(self, responses: dict[str, list[dict] | Exception]):
        self.responses = responses
        self.sql_calls: list[str] = []

    async def run(self, sql: str) -> list[dict]:
        self.sql_calls.append(sql)
        response = self.responses[sql]
        if isinstance(response, Exception):
            raise response
        return response


class FakeAgentClient:
    def __init__(self, responses: dict[str, AgentRun | Exception]):
        self.responses = responses
        self.questions: list[str] = []

    async def query(self, question: str) -> AgentRun:
        self.questions.append(question)
        response = self.responses[question]
        if isinstance(response, Exception):
            raise response
        return response


def _case(case_id: str, question: str, gold_sql: str) -> EvaluationCase:
    return EvaluationCase(
        id=case_id,
        difficulty="easy",
        category="aggregation",
        question=question,
        gold_sql=gold_sql,
        order_sensitive=False,
    )


def test_runner_processes_cases_in_order_and_keeps_agent_errors():
    cases = [
        _case("easy-01", "正确问题", "SELECT 1"),
        _case("easy-02", "错误问题", "SELECT 2"),
    ]
    repository = FakeRepository(
        {
            "SELECT 1": [{"销售额": 10}],
            "SELECT 2": [{"订单数": 2}],
        }
    )
    client = FakeAgentClient(
        {
            "正确问题": AgentRun(
                events=[
                    {"type": "progress", "step": "校正SQL", "status": "success"}
                ],
                result=[{"总销售额": 10.0}],
            ),
            "错误问题": AgentRun(
                events=[],
                result=None,
                error_type="agent_error",
                error_message="SQL 不安全",
            ),
        }
    )
    progress = []

    run = asyncio.run(
        run_evaluation(
            cases,
            repository,
            client,
            "deepseek-chat",
            "http://test/api/query",
            lambda completed, total, result: progress.append(
                (completed, total, result.case_id)
            ),
        )
    )

    assert [result.case_id for result in run.cases] == ["easy-01", "easy-02"]
    assert run.cases[0].execution_match is True
    assert run.cases[0].schema_match is False
    assert run.cases[0].corrected is True
    assert run.cases[1].error_type == "agent_error"
    assert client.questions == [case.question for case in cases]
    assert repository.sql_calls == [case.gold_sql for case in cases]
    assert progress == [(1, 2, "easy-01"), (2, 2, "easy-02")]
    assert run.summary.total_cases == 2
    assert run.summary.execution_accuracy == 0.5
    assert all(result.latency_ms >= 0 for result in run.cases)


def test_runner_records_gold_sql_error_and_continues():
    cases = [
        _case("easy-01", "基准失败", "SELECT bad"),
        _case("easy-02", "正常问题", "SELECT good"),
    ]
    repository = FakeRepository(
        {
            "SELECT bad": RuntimeError("unknown column"),
            "SELECT good": [{"订单数": 2}],
        }
    )
    client = FakeAgentClient(
        {
            "正常问题": AgentRun(events=[], result=[{"订单数": 2}]),
        }
    )

    run = asyncio.run(
        run_evaluation(
            cases,
            repository,
            client,
            "deepseek-chat",
            "http://test/api/query",
        )
    )

    assert len(run.cases) == 2
    assert run.cases[0].error_type == "gold_sql_error"
    assert "unknown column" in run.cases[0].error_message
    assert run.cases[1].execution_match is True
    assert client.questions == ["正常问题"]
    assert run.summary.failure_reasons == {"gold_sql_error": 1}


def test_runner_records_unexpected_agent_exception_and_continues():
    cases = [
        _case("easy-01", "客户端异常", "SELECT 1"),
        _case("easy-02", "正常问题", "SELECT 2"),
    ]
    repository = FakeRepository(
        {
            "SELECT 1": [{"订单数": 1}],
            "SELECT 2": [{"订单数": 2}],
        }
    )
    client = FakeAgentClient(
        {
            "客户端异常": RuntimeError("unexpected client failure"),
            "正常问题": AgentRun(events=[], result=[{"订单数": 2}]),
        }
    )

    run = asyncio.run(
        run_evaluation(
            cases,
            repository,
            client,
            "deepseek-chat",
            "http://test/api/query",
        )
    )

    assert len(run.cases) == 2
    assert run.cases[0].error_type == "agent_client_error"
    assert run.cases[0].success is False
    assert run.cases[1].execution_match is True
    assert client.questions == ["客户端异常", "正常问题"]


def test_runner_records_comparison_exception_and_continues():
    class UnprintableValue:
        def __str__(self):
            raise RuntimeError("cannot normalize value")

    cases = [
        _case("easy-01", "比较异常", "SELECT 1"),
        _case("easy-02", "正常问题", "SELECT 2"),
    ]
    repository = FakeRepository(
        {
            "SELECT 1": [{"订单数": 1}],
            "SELECT 2": [{"订单数": 2}],
        }
    )
    client = FakeAgentClient(
        {
            "比较异常": AgentRun(
                events=[], result=[{"订单数": UnprintableValue()}]
            ),
            "正常问题": AgentRun(events=[], result=[{"订单数": 2}]),
        }
    )

    run = asyncio.run(
        run_evaluation(
            cases,
            repository,
            client,
            "deepseek-chat",
            "http://test/api/query",
        )
    )

    assert len(run.cases) == 2
    assert run.cases[0].error_type == "comparison_error"
    assert run.cases[0].success is True
    assert run.cases[1].execution_match is True


def test_runner_starts_latency_timer_after_gold_sql(monkeypatch):
    events = []
    clock_values = iter([10.0, 10.5])

    class OrderedRepository:
        async def run(self, sql: str) -> list[dict]:
            events.append("gold_sql")
            return [{"订单数": 1}]

    class OrderedClient:
        async def query(self, question: str) -> AgentRun:
            events.append("agent")
            return AgentRun(events=[], result=[{"订单数": 1}])

    def fake_clock():
        events.append("timer")
        return next(clock_values)

    monkeypatch.setattr("app.evaluation.runner.perf_counter", fake_clock)

    run = asyncio.run(
        run_evaluation(
            [_case("easy-01", "统计订单", "SELECT 1")],
            OrderedRepository(),
            OrderedClient(),
            "deepseek-chat",
            "http://test/api/query",
        )
    )

    assert events == ["gold_sql", "timer", "agent", "timer"]
    assert run.cases[0].latency_ms == 500.0


def test_cli_parser_uses_documented_defaults():
    args = build_parser().parse_args([])

    assert args.cases == Path("evals/cases.json")
    assert args.endpoint == "http://127.0.0.1:8000/api/query"
    assert args.timeout == 120.0
    assert args.output_dir == Path("evals/results")
    assert args.report == Path("evals/reports/latest.md")


def test_format_progress_exposes_pass_mismatch_and_error_statuses():
    passed = _case_result("easy-01", execution_match=True)
    mismatched = _case_result("easy-02", execution_match=False)
    timed_out = _case_result(
        "easy-03", execution_match=False, error_type="timeout"
    )

    pass_line = format_progress(1, 30, passed)
    mismatch_line = format_progress(2, 30, mismatched)
    timeout_line = format_progress(3, 30, timed_out)

    assert "[1/30]" in pass_line
    assert "easy-01" in pass_line
    assert "PASS" in pass_line
    assert "123.45 ms" in pass_line
    assert "MISMATCH" in mismatch_line
    assert "TIMEOUT" in timeout_line


def test_cli_detects_infrastructure_errors_without_treating_agent_mistakes_as_infra():
    assert has_infrastructure_errors(
        [_case_result("easy-01", execution_match=False, error_type="http_error")]
    )
    assert has_infrastructure_errors(
        [
            _case_result(
                "easy-01", execution_match=False, error_type="comparison_error"
            )
        ]
    )


def test_cli_does_not_overwrite_latest_report_for_infrastructure_failure(tmp_path):
    results = [
        _case_result("easy-01", execution_match=False, error_type="http_error")
    ]
    run = EvaluationRun(
        started_at="2026-08-27T10:00:00+00:00",
        model_name="deepseek-chat",
        endpoint="http://127.0.0.1:8000/api/query",
        summary=summarize(results),
        cases=results,
    )
    report_path = tmp_path / "latest.md"

    output_paths = publish_reports_if_valid(
        run,
        output_dir=tmp_path / "results",
        report_path=report_path,
    )

    assert output_paths is None
    assert not report_path.exists()
    assert has_infrastructure_errors(
        [_case_result("easy-01", execution_match=False, error_type="missing_result")]
    )
    assert has_infrastructure_errors(
        [_case_result("easy-01", execution_match=False, error_type="invalid_result")]
    )
    assert not has_infrastructure_errors(
        [_case_result("easy-01", execution_match=False, error_type="agent_error")]
    )
    assert not has_infrastructure_errors(
        [
            _case_result("easy-01", execution_match=False, error_type="timeout"),
            _case_result("easy-02", execution_match=True),
        ]
    )
    assert has_infrastructure_errors(
        [
            _case_result("easy-01", execution_match=False, error_type="timeout"),
            _case_result("easy-02", execution_match=False, error_type="timeout"),
        ]
    )


def _case_result(
    case_id: str,
    *,
    execution_match: bool,
    error_type: str | None = None,
):
    from app.evaluation.models import CaseResult

    return CaseResult(
        case_id=case_id,
        difficulty="easy",
        category="aggregation",
        question=f"问题 {case_id}",
        success=error_type is None,
        execution_match=execution_match,
        schema_match=execution_match,
        corrected=False,
        latency_ms=123.45,
        error_type=error_type,
    )
