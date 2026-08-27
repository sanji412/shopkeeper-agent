from app.evaluation.metrics import percentile, summarize
from app.evaluation.models import CaseResult


def _result(
    case_id: str,
    difficulty: str,
    category: str,
    *,
    success: bool,
    execution_match: bool,
    schema_match: bool,
    corrected: bool,
    latency_ms: float,
    error_type: str | None = None,
) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        difficulty=difficulty,
        category=category,
        question=f"问题 {case_id}",
        success=success,
        execution_match=execution_match,
        schema_match=schema_match,
        corrected=corrected,
        latency_ms=latency_ms,
        error_type=error_type,
    )


def test_summarize_calculates_rates_percentiles_and_failures():
    results = [
        _result(
            "easy-01",
            "easy",
            "aggregation",
            success=True,
            execution_match=True,
            schema_match=True,
            corrected=False,
            latency_ms=100,
        ),
        _result(
            "easy-02",
            "easy",
            "aggregation",
            success=True,
            execution_match=True,
            schema_match=False,
            corrected=True,
            latency_ms=200,
        ),
        _result(
            "medium-01",
            "medium",
            "ranking",
            success=True,
            execution_match=False,
            schema_match=False,
            corrected=False,
            latency_ms=300,
        ),
        _result(
            "medium-02",
            "medium",
            "ranking",
            success=False,
            execution_match=False,
            schema_match=False,
            corrected=False,
            latency_ms=400,
            error_type="timeout",
        ),
    ]

    summary = summarize(results)

    assert summary.total_cases == 4
    assert summary.completed_cases == 3
    assert summary.execution_success_rate == 0.75
    assert summary.execution_accuracy == 0.5
    assert summary.schema_match_rate == 0.25
    assert summary.accuracy_by_difficulty == {"easy": 1.0, "medium": 0.0}
    assert summary.accuracy_by_category == {"aggregation": 1.0, "ranking": 0.0}
    assert summary.average_latency_ms == 250.0
    assert summary.p50_latency_ms == 250.0
    assert summary.p95_latency_ms == 385.0
    assert summary.correction_rate == 0.25
    assert summary.failure_reasons == {"result_mismatch": 1, "timeout": 1}


def test_empty_summary_uses_zero_values():
    summary = summarize([])

    assert summary.total_cases == 0
    assert summary.execution_accuracy == 0.0
    assert summary.p95_latency_ms == 0.0
    assert summary.failure_reasons == {}


def test_summary_excludes_gold_sql_failures_from_agent_latency():
    results = [
        _result(
            "easy-01",
            "easy",
            "aggregation",
            success=False,
            execution_match=False,
            schema_match=False,
            corrected=False,
            latency_ms=0,
            error_type="gold_sql_error",
        ),
        _result(
            "easy-02",
            "easy",
            "aggregation",
            success=True,
            execution_match=True,
            schema_match=True,
            corrected=False,
            latency_ms=100,
        ),
    ]

    summary = summarize(results)

    assert summary.average_latency_ms == 100.0
    assert summary.p50_latency_ms == 100.0
    assert summary.p95_latency_ms == 100.0


def test_percentile_handles_single_value():
    assert percentile([123.45], 0.95) == 123.45
