import asyncio
import json
from contextlib import asynccontextmanager

from aiohttp.test_utils import TestClient, TestServer
from test_server import Device, Renderer

from trillium.layout import MODEL
from trillium.server import Service, application


@asynccontextmanager
async def session(pause=0):
    service = Service(Device(pause), Renderer(), chunk=32, concurrency=8, queue=8)
    async with (
        TestClient(
            TestServer(application(service, realtime=True), handler_cancellation=True)
        ) as client,
        client.ws_connect("/v1/realtime?model=" + MODEL) as ws,
    ):
        frame = await ws.receive_json(timeout=2)
        assert frame["type"] == "session.created"
        yield ws, service, client


async def until(ws, kind):
    events = []
    for _ in range(32):
        event = await ws.receive_json(timeout=2)
        events.append(event)
        if event["type"] == kind:
            return events
        assert event["type"] != "error", event
    raise AssertionError("missing frame")


async def send(ws, kind, **values):
    await ws.send_json({"type": kind, **values})


def test_only_committed_input_reaches_the_model_and_usage_counts_real_tokens():
    async def run():
        async with session() as (ws, service, client):
            await send(
                ws,
                "session.update",
                session={"model": MODEL, "temperature": 0, "max_output_tokens": 5},
            )
            await until(ws, "session.updated")
            await send(ws, "input_buffer.append", delta="123")
            await send(ws, "input_buffer.clear")
            await until(ws, "input_buffer.cleared")
            await send(ws, "input_text_buffer.append", delta="3")
            await send(ws, "input_buffer.set", text="11")
            await send(ws, "input_buffer.commit")
            await until(ws, "input_buffer.committed")
            assert service.engine.steps == 0
            await send(ws, "response.create")
            events = await until(ws, "response.done")
            assert events[0]["type"] == "response.created"
            assert (
                "".join(
                    e["delta"]
                    for e in events
                    if e["type"] == "response.output_text.delta"
                )
                == "BC"
            )
            response = events[-1]["response"]
            assert response["status"] == "completed"
            assert response["usage"]["output_tokens"] == 2
            assert not service.scheduler
            assert (await client.get("/health")).status == 200

    asyncio.run(run())


def test_ws_cancel_only_matching_response_with_no_stale_output():
    async def run():
        async with session(0.02) as (ws, service, _):
            await send(ws, "input_buffer.commit", text="30")
            await send(ws, "response.create", response={"max_output_tokens": 90})
            events = await until(ws, "response.created")
            active = events[-1]["response"]["id"]
            await send(ws, "response.cancel", response_id="other")
            await until(ws, "error")
            await send(ws, "response.cancel", response_id=active)
            done = (await until(ws, "response.done"))[-1]
            assert done["response"]["status"] == "cancelled"
            assert done["response"]["id"] == active
            assert not service.clients and service.cancelled == 1
            await send(ws, "response.create", response={"max_output_tokens": 2})
            frames = await until(ws, "response.done")
            assert frames[0]["response"]["id"] != active
            assert frames[-1]["response"]["usage"]["output_tokens"] == 2

    asyncio.run(run())


def test_closing_realtime_session_drops_active_requests_and_chat_cache():
    async def run():
        async with session(0.02) as (ws, service, _):
            await send(ws, "input_buffer.commit", text="30")
            await send(ws, "response.create", response={"max_output_tokens": 60})
            await until(ws, "response.output_text.delta")
            await ws.close()
            for _ in range(100):
                if not service.clients:
                    break
                await asyncio.sleep(0.005)
            assert not service.clients and not service.scheduler.parked
            assert service.cancelled == 1

    asyncio.run(run())


def test_realtime_reports_invalid_input_and_recovers():
    async def run():
        async with session() as (ws, service, _):
            await ws.send_str("{")
            await until(ws, "error")
            await ws.send_str(json.dumps({"type": "unknown"}))
            await until(ws, "error")
            await send(ws, "response.create")
            await until(ws, "error")
            assert not service.clients

    asyncio.run(run())
