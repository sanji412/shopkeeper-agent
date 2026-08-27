"""Aggregate accuracy, latency, correction, and failure metrics."""

from collections import Counter, defaultdict
from math import ceil, floor

from app.evaluation.models import CaseResult, EvaluationSummary


def summarize(results: list[CaseResult]) -> EvaluationSummary:
    """Build a reproducible metric summary from per-case results."""

    total = len(results)
    completed = sum(result.success for result in results)
    execution_matches = sum(result.execution_match for result in results)
    schema_matches = sum(result.schema_match for result in results)
    corrected = sum(result.corrected for result in results)
    latencies = [
        result.latency_ms
        for result in results
        if result.error_type != "gold_sql_error"
    ]

    failure_reasons: Counter[str] = Counter()
    for result in results:
        if result.error_type:
            failure_reasons[result.error_type] += 1
        elif not result.execution_match:
            failure_reasons["result_mismatch"] += 1

    return EvaluationSummary(
        total_cases=total,
        completed_cases=completed,
        execution_success_rate=_rate(completed, total),
        execution_accuracy=_rate(execution_matches, total),
        schema_match_rate=_rate(schema_matches, total),
        accuracy_by_difficulty=_group_accuracy(results, "difficulty"),
        accuracy_by_category=_group_accuracy(results, "category"),
        average_latency_ms=(
            round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        ),
        p50_latency_ms=round(percentile(latencies, 0.50), 2),
        p95_latency_ms=round(percentile(latencies, 0.95), 2),
        correction_rate=_rate(corrected, total),
        failure_reasons=dict(sorted(failure_reasons.items())),
    )


def percentile(values: list[float], percentile_value: float) -> float:
    """Return a linearly interpolated percentile for numeric values."""

    ordered = sorted(values)
    if not ordered:
        return 0.0

    position = (len(ordered) - 1) * percentile_value
    lower = floor(position)
    upper = ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _group_accuracy(results: list[CaseResult], field_name: str) -> dict[str, float]:
    totals: defaultdict[str, int] = defaultdict(int)
    matches: defaultdict[str, int] = defaultdict(int)

    for result in results:
        group = str(getattr(result, field_name))
        totals[group] += 1
        matches[group] += int(result.execution_match)

    return {group: _rate(matches[group], totals[group]) for group in sorted(totals)}
