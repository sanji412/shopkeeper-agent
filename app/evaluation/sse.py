"""Incremental SSE parsing and HTTP access to the Agent query API."""

import json

import httpx

from app.evaluation.models import AgentRun


class SSEParseError(ValueError):
    """Raised when a server-sent event cannot be decoded."""


class SSEParser:
    """Parse SSE events even when network chunks split lines or JSON values."""

    def __init__(self):
        self._buffer = ""
        self._data_lines: list[str] = []

    def feed(self, chunk: str) -> list[dict]:
        """Consume one network text chunk and return complete decoded events."""

        self._buffer += chunk
        events: list[dict] = []

        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            events.extend(self._consume_line(line.rstrip("\r")))

        return events

    def finish(self) -> list[dict]:
        """Flush a final line or event when the stream closes."""

        events: list[dict] = []
        if self._buffer:
            events.extend(self._consume_line(self._buffer.rstrip("\r")))
            self._buffer = ""
        events.extend(self._dispatch())
        return events

    def _consume_line(self, line: str) -> list[dict]:
        if not line:
            return self._dispatch()
        if line.startswith(":"):
            return []
        if line.startswith("data:"):
            data = line[5:]
            if data.startswith(" "):
                data = data[1:]
            self._data_lines.append(data)
        return []

    def _dispatch(self) -> list[dict]:
        if not self._data_lines:
            return []

        raw_event = "\n".join(self._data_lines)
        self._data_lines.clear()
        try:
            event = json.loads(raw_event)
        except json.JSONDecodeError as exc:
            raise SSEParseError(f"SSE data 不是有效 JSON：{exc}") from exc
        if not isinstance(event, dict):
            raise SSEParseError("SSE data 必须是 JSON 对象")
        return [event]


class AgentClient:
    """Call the real streaming Agent endpoint and collect its terminal result."""

    def __init__(
        self,
        endpoint: str,
        timeout_seconds: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.endpoint = endpoint
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self._client.aclose()

    async def query(self, question: str) -> AgentRun:
        """Run one question and classify terminal SSE or transport failures."""

        parser = SSEParser()
        events: list[dict] = []
        try:
            async with self._client.stream(
                "POST",
                self.endpoint,
                json={"query": question},
                headers={"Accept": "text/event-stream"},
            ) as response:
                response.raise_for_status()
                async for chunk in response.aiter_text():
                    events.extend(parser.feed(chunk))
            events.extend(parser.finish())
        except httpx.TimeoutException as exc:
            return AgentRun(events, None, "timeout", str(exc))
        except httpx.HTTPError as exc:
            return AgentRun(events, None, "http_error", str(exc))
        except SSEParseError as exc:
            return AgentRun(events, None, "sse_parse_error", str(exc))

        error_events = [event for event in events if event.get("type") == "error"]
        if error_events:
            message = str(error_events[-1].get("message", "Agent 返回未知错误"))
            return AgentRun(events, None, "agent_error", message)

        result_events = [event for event in events if event.get("type") == "result"]
        if not result_events:
            return AgentRun(events, None, "missing_result", "SSE 流结束但没有结果事件")

        result = result_events[-1].get("data")
        if not isinstance(result, list) or not all(isinstance(row, dict) for row in result):
            return AgentRun(events, None, "invalid_result", "结果事件 data 必须是对象数组")

        return AgentRun(events, result)
