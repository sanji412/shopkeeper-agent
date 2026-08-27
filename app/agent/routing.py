"""Routing decisions for the SQL validation and correction loop."""

from typing import Any, Literal, Mapping

MAX_CORRECTION_ATTEMPTS = 2


def next_correction_attempt(state: Mapping[str, Any]) -> int:
    """Return the correction count after entering one more retry."""

    return int(state.get("correction_attempts", 0)) + 1


def route_after_validation(
    state: Mapping[str, Any],
) -> Literal["run_sql", "correct_sql", "fail_sql"]:
    """Run valid SQL, retry invalid SQL, or stop after the retry budget."""

    if state.get("error") is None:
        return "run_sql"
    if state.get("correction_attempts", 0) >= MAX_CORRECTION_ATTEMPTS:
        return "fail_sql"
    return "correct_sql"
