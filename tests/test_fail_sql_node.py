import asyncio
from types import SimpleNamespace

from app.agent.nodes.fail_sql import fail_sql


def test_fail_sql_emits_user_visible_error_event():
    events = []
    runtime = SimpleNamespace(stream_writer=events.append)

    asyncio.run(
        fail_sql(
            {"error": "unknown column", "correction_attempts": 2},
            runtime,
        )
    )

    assert events[-1]["type"] == "error"
    assert "2 次" in events[-1]["message"]
    assert "unknown column" in events[-1]["message"]
