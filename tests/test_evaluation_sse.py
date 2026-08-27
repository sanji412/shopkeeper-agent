import asyncio

import httpx
import pytest

from app.evaluation.sse import AgentClient, SSEParseError, SSEParser


def test_parser_handles_network_chunks_and_multiple_events():
    parser = SSEParser()
    events = []
    events += parser.feed('data: {"type":"progress","step":"生成')
    events += parser.feed('SQL","status":"success"}\n\n')
    events += parser.feed('data: {"type":"result","data":[{"销售额":10}]}\n\n')
    events += parser.finish()

    assert [event["type"] for event in events] == ["progress", "result"]


def test_parser_rejects_invalid_json_event():
    parser = SSEParser()

    with pytest.raises(SSEParseError):
        parser.feed("data: not-json\n\n")


def test_finish_flushes_last_event_without_blank_line():
    parser = SSEParser()
    parser.feed('data: {"type":"error","message":"bad"}')

    assert parser.finish() == [{"type": "error", "message": "bad"}]


def test_agent_client_collects_result_and_correction_event():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        return httpx.Response(
            200,
            text=(
                'data: {"type":"progress","step":"校正SQL","status":"success"}\n\n'
                'data: {"type":"result","data":[{"销售额":10}]}\n\n'
            ),
            headers={"content-type": "text/event-stream"},
        )

    async def run():
        async with AgentClient(
            "http://test/api/query",
            timeout_seconds=5,
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.query("统计销售额")

    result = asyncio.run(run())

    assert result.result == [{"销售额": 10}]
    assert result.error_type is None
    assert result.corrected is True


def test_agent_client_returns_agent_error_event():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='data: {"type":"error","message":"SQL 不安全"}\n\n',
        )

    async def run():
        async with AgentClient(
            "http://test/api/query",
            timeout_seconds=5,
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.query("删除订单")

    result = asyncio.run(run())

    assert result.result is None
    assert result.error_type == "agent_error"
    assert result.error_message == "SQL 不安全"


def test_agent_client_classifies_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    async def run():
        async with AgentClient(
            "http://test/api/query",
            timeout_seconds=0.01,
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.query("慢查询")

    result = asyncio.run(run())

    assert result.result is None
    assert result.error_type == "timeout"
