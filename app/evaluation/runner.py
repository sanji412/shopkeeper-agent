"""Sequential orchestration for the Text-to-SQL benchmark."""

from collections.abc import Callable
from datetime import UTC, datetime
from time import perf_counter
from typing import Protocol

from app.evaluation.comparison import compare_results
from app.evaluation.metrics import summarize
from app.evaluation.models import (
    AgentRun,
    CaseResult,
    ComparisonResult,
    EvaluationCase,
    EvaluationRun,
)


class EvaluationRepository(Protocol):
    async def run(self, sql: str) -> list[dict]: ...


class EvaluationAgentClient(Protocol):
    async def query(self, question: str) -> AgentRun: ...


ProgressCallback = Callable[[int, int, CaseResult], None]


async def run_evaluation(
    cases: list[EvaluationCase],
    repository: EvaluationRepository,
    agent_client: EvaluationAgentClient,
    model_name: str,
    endpoint: str,
    progress_callback: ProgressCallback | None = None,
) -> EvaluationRun:
    """Evaluate every case in order and isolate individual case failures."""

    started_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    results: list[CaseResult] = []
    total = len(cases)

    for completed, case in enumerate(cases, start=1):
        try:
            expected = await repository.run(case.gold_sql)
        except Exception as exc:
            result = CaseResult(
                case_id=case.id,
                difficulty=case.difficulty,
                category=case.category,
                question=case.question,
                success=False,
                execution_match=False,
                schema_match=False,
                corrected=False,
                latency_ms=0.0,
                expected_result=[],
                actual_result=None,
                error_type="gold_sql_error",
                error_message=str(exc),
            )
        else:
            started = perf_counter()
            try:
                agent_run = await agent_client.query(case.question)
            except Exception as exc:
                result = CaseResult(
                    case_id=case.id,
                    difficulty=case.difficulty,
                    category=case.category,
                    question=case.question,
                    success=False,
                    execution_match=False,
                    schema_match=False,
                    corrected=False,
                    latency_ms=0.0,
                    expected_result=expected,
                    actual_result=None,
                    error_type="agent_client_error",
                    error_message=str(exc),
                )
            else:
                try:
                    comparison = (
                        compare_results(
                            expected, agent_run.result, case.order_sensitive
                        )
                        if agent_run.result is not None
                        else ComparisonResult(False, False)
                    )
                except Exception as exc:
                    result = CaseResult(
                        case_id=case.id,
                        difficulty=case.difficulty,
                        category=case.category,
                        question=case.question,
                        success=agent_run.result is not None,
                        execution_match=False,
                        schema_match=False,
                        corrected=agent_run.corrected,
                        latency_ms=0.0,
                        expected_result=expected,
                        actual_result=agent_run.result,
                        error_type="comparison_error",
                        error_message=str(exc),
                    )
                else:
                    result = CaseResult(
                        case_id=case.id,
                        difficulty=case.difficulty,
                        category=case.category,
                        question=case.question,
                        success=agent_run.result is not None,
                        execution_match=comparison.execution_match,
                        schema_match=comparison.schema_match,
                        corrected=agent_run.corrected,
                        latency_ms=0.0,
                        expected_result=expected,
                        actual_result=agent_run.result,
                        error_type=agent_run.error_type,
                        error_message=agent_run.error_message,
                    )
            result.latency_ms = round((perf_counter() - started) * 1000, 2)

        results.append(result)
        if progress_callback is not None:
            progress_callback(completed, total, result)

    return EvaluationRun(
        started_at=started_at,
        model_name=model_name,
        endpoint=endpoint,
        summary=summarize(results),
        cases=results,
    )
