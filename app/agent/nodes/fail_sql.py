"""Terminal node for SQL that remains invalid after bounded correction."""

from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.routing import MAX_CORRECTION_ATTEMPTS
from app.agent.state import DataAgentState
from app.core.log import logger


async def fail_sql(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    """Stop safely and expose a clear error to the streaming client."""

    writer = runtime.stream_writer
    step = "终止不安全SQL"
    error = state.get("error", "未知 SQL 校验错误")
    attempts = state.get("correction_attempts", MAX_CORRECTION_ATTEMPTS)
    message = f"SQL 自动修正 {attempts} 次后仍未通过安全校验：{error}"

    logger.warning(message)
    writer({"type": "progress", "step": step, "status": "error"})
    writer({"type": "error", "message": message})
