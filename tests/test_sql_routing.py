from app.agent.routing import next_correction_attempt, route_after_validation


def test_valid_sql_routes_to_execution():
    assert (
        route_after_validation({"error": None, "correction_attempts": 0}) == "run_sql"
    )


def test_invalid_sql_routes_to_correction_when_budget_remains():
    assert (
        route_after_validation({"error": "unknown column", "correction_attempts": 1})
        == "correct_sql"
    )


def test_invalid_sql_routes_to_failure_after_two_corrections():
    assert (
        route_after_validation({"error": "unknown column", "correction_attempts": 2})
        == "fail_sql"
    )


def test_next_correction_attempt_increments_missing_or_existing_count():
    assert next_correction_attempt({}) == 1
    assert next_correction_attempt({"correction_attempts": 1}) == 2
