"""Shared data models for Text-to-SQL evaluation."""

from dataclasses import dataclass, field
from typing import Literal

Difficulty = Literal["easy", "medium", "hard"]
LatencyScope = Literal["agent_sse", "agent_and_gold_sql_legacy"]


@dataclass(frozen=True)
class EvaluationCase:
    """One natural-language question and its trusted SQL reference."""

    id: str
    difficulty: Difficulty
    category: str
    question: str
    gold_sql: str
    order_sensitive: bool


@dataclass(frozen=True)
class AgentRun:
    """Events and terminal output collected from one Agent request."""

    events: list[dict]
    result: list[dict] | None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def corrected(self) -> bool:
        """Whether the LangGraph correction node ran at least once."""

        return any(
            event.get("type") == "progress" and event.get("step") == "校正SQL"
            for event in self.events
        )


@dataclass(frozen=True)
class ComparisonResult:
    """Execution-value and output-schema comparison results."""

    execution_match: bool
    schema_match: bool


@dataclass
class CaseResult:
    """Evaluation result for one benchmark case."""

    case_id: str
    difficulty: Difficulty
    category: str
    question: str
    success: bool
    execution_match: bool
    schema_match: bool
    corrected: bool
    latency_ms: float
    expected_result: list[dict] = field(default_factory=list)
    actual_result: list[dict] | None = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate metrics for one benchmark run."""

    total_cases: int
    completed_cases: int
    execution_success_rate: float
    execution_accuracy: float
    schema_match_rate: float
    accuracy_by_difficulty: dict[str, float]
    accuracy_by_category: dict[str, float]
    average_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    correction_rate: float
    failure_reasons: dict[str, int]


@dataclass(frozen=True)
class EvaluationRun:
    """Metadata, summary, and case details for one benchmark run."""

    started_at: str
    model_name: str
    endpoint: str
    summary: EvaluationSummary
    cases: list[CaseResult]
    latency_scope: LatencyScope = "agent_sse"
