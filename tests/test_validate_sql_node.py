import asyncio
from types import SimpleNamespace

from app.agent.nodes.validate_sql import validate_sql


class StubDWMySQLRepository:
    def __init__(self):
        self.validated_sql: str | None = None

    async def validate(self, sql: str):
        self.validated_sql = sql


def make_runtime(repository: StubDWMySQLRepository):
    events = []
    runtime = SimpleNamespace(
        context={"dw_mysql_repository": repository},
        stream_writer=events.append,
    )
    return runtime, events


def test_validate_sql_applies_guard_before_database_validation():
    repository = StubDWMySQLRepository()
    runtime, _ = make_runtime(repository)
    state = {
        "sql": "SELECT order_amount FROM fact_order",
        "table_infos": [{"name": "fact_order"}],
    }

    result = asyncio.run(validate_sql(state, runtime))

    assert result["error"] is None
    assert result["sql"].upper().endswith("LIMIT 200")
    assert repository.validated_sql == result["sql"]


def test_validate_sql_rejects_unsafe_sql_without_touching_database():
    repository = StubDWMySQLRepository()
    runtime, _ = make_runtime(repository)
    state = {
        "sql": "DELETE FROM fact_order",
        "table_infos": [{"name": "fact_order"}],
    }

    result = asyncio.run(validate_sql(state, runtime))

    assert result["error"] is not None
    assert repository.validated_sql is None


def test_validate_sql_rejects_table_outside_retrieved_context():
    repository = StubDWMySQLRepository()
    runtime, _ = make_runtime(repository)
    state = {
        "sql": "SELECT * FROM secret_table",
        "table_infos": [{"name": "fact_order"}],
    }

    result = asyncio.run(validate_sql(state, runtime))

    assert "secret_table" in result["error"]
    assert repository.validated_sql is None
