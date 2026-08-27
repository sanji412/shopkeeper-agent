import asyncio
from pathlib import Path

from app.evaluation.models import AgentRun, EvaluationCase
from app.evaluation.runner import run_evaluation
from app.scripts.run_evaluation import build_parser, format_progress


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
    def __init__(self, responses: dict[str, AgentRun]):
        self.responses = responses
        self.questions: list[str] = []

    async def query(self, question: str) -> AgentRun:
        self.questions.append(question)
        return self.responses[question]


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
