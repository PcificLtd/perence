import asyncio
import json
import time
from contextlib import asynccontextmanager

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from trillium.chat import Input
from trillium.layout import MODEL, Layout
from trillium.schedule import Sampling
from trillium.server import Service, application


class Device:
    layout = Layout(1024, 1024)

    def __init__(self, pause=0):
        self.steps = 0
        self.pause = pause

    def run(self, batch):
        self.steps += 1
        if self.pause:
            time.sleep(self.pause)
        logits = np.full((len(batch.outputs), 128), -300.0, "f")
        for i, j in enumerate(batch.outputs):
            token = 34 if j.prompt[-1] == 30 else (35, 36, 106)[len(j.generated)]
            logits[i, token] = 2
        return logits


class Renderer:
    calls = 0

    def encode(self, body, cancel=None):
        if "messages" not in body:
            raise ValueError("missing messages")
        return Input(
            [2, 11, int(body["messages"][0]["content"])],
            [],
            body.get("max_completion_tokens", body.get("max_tokens", 16)),
            Sampling(body.get("temperature", 0), 1),
            41,
        )

    def stream(self, req):
        return self

    def feed(self, token):
        return [{"content": chr(token + 31)}]

    def finish(self):
        return []


@asynccontextmanager
async def connection(pause=0, queue=16):
    service = Service(Device(pause), Renderer(), chunk=32, concurrency=8, queue=queue)
    app = application(service)
    async with TestClient(TestServer(app, handler_cancellation=True)) as client:
        yield client, service


def body(text="11", **kwargs):
    return {"messages": [{"role": "user", "content": text}], "model": MODEL, **kwargs}


async def consume(resp):
    assert resp.status == 200
    lines = await resp.text()
    assert lines.endswith("data: [DONE]\n\n")
    return [
        json.loads(row[6:]) for row in lines.splitlines() if row.startswith("data: {")
    ]


def test_streaming_and_nonstreaming_match_and_usage_has_no_padding():
    async def run():
        async with connection() as (client, service):
            health = await (await client.get("/health")).json()
            assert health["max_seq_len"] == 1024 and health["model"] == MODEL
            meta = await (await client.get("/v1/models")).json()
            assert meta["data"][0]["id"] == MODEL

            async def issue(stream):
                r = await client.post(
                    "/v1/chat/completions",
                    json=body(
                        stream=stream,
                        temperature=0.2,
                        stream_options={"include_usage": True},
                    ),
                )
                return await consume(r) if stream else await r.json()

            data, chunks = await asyncio.gather(issue(False), issue(True))
            assert data["choices"][0]["message"] == {
                "role": "assistant",
                "content": "BC",
            }
            assert data["choices"][0]["finish_reason"] == "stop"
            assert (
                "".join(
                    c["delta"].get("content", "") for x in chunks for c in x["choices"]
                )
                == "BC"
            )
            usage = data["usage"]
            assert usage == chunks[-1]["usage"] and usage["prompt_tokens"] == 3
            assert usage["completion_tokens"] == 2 and usage["total_tokens"] == 5
            assert usage["prompt_tokens_details"]["cached_tokens"] == 0
            assert all(x["model"] == MODEL for x in chunks)
            assert not service.scheduler and not service.scheduler.parked

    asyncio.run(run())


def test_reuse_scoped_and_opt_out_and_delete():
    async def run():
        async with connection() as (client, service):
            uri = "/v1/chat/completions"
            headers = {"x-perence-tenant-id": "a", "x-perence-run-id": "b"}

            async def cached(**kwargs):
                r = await client.post(uri, json=body(**kwargs), headers=headers)
                return (await r.json())["usage"]["prompt_tokens_details"][
                    "cached_tokens"
                ]

            assert await cached() == 0 and await cached() == 2
            assert await cached(store=False) == 0
            assert (
                await client.delete(
                    "/v1/cache/run/b", headers={"x-perence-tenant-id": "c"}
                )
            ).status == 204
            assert await cached() == 2
            assert (
                await client.delete("/v1/cache/run/b", headers=headers)
            ).status == 204
            assert not service.scheduler.parked
            assert await cached() == 0

    asyncio.run(run())


def test_invalid_or_wrong_model_does_not_consume_a_device_step():
    async def run():
        async with connection() as (client, service):
            for data in (
                {},
                body(max_tokens=0),
                body(model="wrong"),
                body(max_tokens=1025),
            ):
                response = await client.post("/v1/chat/completions", json=data)
                assert response.status in (400, 404)
                assert "error" in await response.json()
            assert service.engine.steps == 0
            assert (await client.get("/v1/realtime")).status == 404

    asyncio.run(run())


def test_disconnect_after_first_token_frees_pool_and_unblocks_next_request():
    async def run():
        async with connection(0.025, queue=1) as (client, service):
            uri = "/v1/chat/completions"
            r = await client.post(uri, json=body("30", max_tokens=100, stream=True))
            while b'"content"' not in await asyncio.wait_for(r.content.readline(), 4):
                assert not r.content.at_eof()
            busy = await client.post(uri, json=body())
            assert busy.status == 429
            start = service.engine.steps
            r.close()
            for _ in range(40):
                await asyncio.sleep(0.01)
                if not service.scheduler:
                    break
            assert not service.scheduler and not service.scheduler.parked
            assert service.engine.steps <= start + 1
            r2 = await client.post(uri, json=body())
            assert (await r2.json())["choices"][0]["message"]["content"] == "BC"

    asyncio.run(run())


def test_nonstreaming_rejoins_incremental_tool_calls():
    from trillium.server import merge

    message = {"role": "assistant"}
    merge(
        message,
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "query", "arguments": "{"},
                }
            ]
        },
    )
    merge(
        message,
        {"tool_calls": [{"index": 0, "function": {"arguments": '"city":"Paris"}'}}]},
    )
    merge(
        message,
        {
            "tool_calls": [
                {
                    "index": 1,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "time", "arguments": "{}"},
                }
            ]
        },
    )
    calls = message["tool_calls"]
    assert len(calls) == 2 and "index" not in calls[0]
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}
    assert calls[1]["function"] == {"name": "time", "arguments": "{}"}


def test_startup_overlaps_chat_preparation_and_device_loading(monkeypatch):
    from threading import Event
    from types import SimpleNamespace

    from trillium import server

    tokenizer_started = Event()
    device_started = Event()
    args = SimpleNamespace(model="checkpoint")
    device = object()
    tokenizer = object()

    def load_tokenizer(path):
        assert path == args.model
        tokenizer_started.set()
        assert device_started.wait(timeout=3)
        return tokenizer

    def load_engine(options):
        assert options is args
        device_started.set()
        assert tokenizer_started.wait(timeout=3)
        return device

    monkeypatch.setattr(server, "load_tokenizer", load_tokenizer)
    monkeypatch.setattr(server, "load_engine", load_engine)
    engine, chat = server.startup(args)
    assert engine is device and chat.tok is tokenizer


def test_dedicated_gemma_tokenizer_does_not_load_auto_model_registry(
    tmp_path, monkeypatch
):
    import sys
    from types import SimpleNamespace

    from trillium.server import load_tokenizer

    def read(**kwargs):
        assert kwargs == {
            "tokenizer_file": str(tmp_path / "tokenizer.json"),
            "chat_template": "template",
            "bos_token": "<bos>",
        }
        return "official"

    (tmp_path / "tokenizer_config.json").write_text('{"bos_token":"<bos>"}')
    (tmp_path / "chat_template.jinja").write_text("template")
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "transformers.tokenization_utils_tokenizers",
        SimpleNamespace(TokenizersBackend=read),
    )
    assert load_tokenizer(tmp_path) == "official"


def test_tokenizer_preserves_serialized_model_and_special_tokens(tmp_path):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

    from trillium.server import load_tokenizer

    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "<mask>": 4,
        "hi": 5,
        "Hi": 6,
        "<|image|>": 7,
    }
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(list(vocab)[:5] + ["<|image|>"])
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        '{"bos_token":"<bos>", "eos_token":"<eos>", "image_token":"<|image|>"}'
    )
    (tmp_path / "chat_template.jinja").write_text(
        "{{ bos_token }}{{ messages[0]['content'] }}"
    )
    loaded = load_tokenizer(tmp_path)
    text = "Hi hi"
    assert loaded.image_token_id == 7
    assert loaded.apply_chat_template(
        [{"role": "user", "content": text}], return_dict=False
    ) == [2, 5, 5]
    assert loaded.decode([2, 5, 5, 1], skip_special_tokens=True) == "hi hi"


def test_delete_during_tokenization_cannot_recreate_the_erased_session():
    import threading

    class Paused(Renderer):
        entered = threading.Event()
        resume = threading.Event()

        def encode(self, data, cancel=None):
            self.entered.set()
            assert self.resume.wait(8)
            return super().encode(data)

    async def run():
        async with connection() as (client, service):
            path = "/v1/chat/completions"
            headers = {"x-perence-tenant-id": "home", "x-perence-run-id": "plan"}
            slow = Paused()
            service.chat = slow
            active = asyncio.create_task(
                client.post(path, json=body(), headers=headers)
            )
            try:
                assert await asyncio.to_thread(slow.entered.wait, 5)
                result = await client.delete("/v1/cache/run/plan", headers=headers)
            finally:
                slow.resume.set()
            response = await active
            assert response.status == 200
            assert (await response.json())["choices"][0]["message"]["content"] == "BC"
            assert not service.scheduler.parked
            assert result.status == 204
            assert not service.preparing
            for n in [0, 2]:
                r = await client.post(path, json=body(), headers=headers)
                assert r.headers["Cache-Control"] == "no-store"
                assert r.headers["X-Perence-Cached-Tokens"] == str(n)
                assert (await r.json())["usage"]["prompt_tokens_details"][
                    "cached_tokens"
                ] == n
            bad = await client.post(path, json={}, headers=headers)
            assert bad.status == 400
            assert not service.preparing

    asyncio.run(run())


def test_idle_cache_deletion_releases_host_pages_without_another_request():
    from trillium.pages import Archive

    async def run():
        async with connection() as (client, service):
            engine = service.engine
            engine.archive = Archive(Layout(1024, 128, context=1024))
            header = {"x-perence-tenant-id": "ship", "x-perence-run-id": "route"}
            r = await client.post("/v1/chat/completions", json=body(), headers=header)
            assert r.status == 200
            await r.read()
            uid = next(iter(service.scheduler.parked))
            owner = service.scheduler.full
            owner.owners[128] = uid
            owner.used = 129
            engine.archive.pages[0] = {5: engine.archive.empty(0)}
            await client.delete("/v1/cache/run/route", headers=header)
            assert not engine.archive.pages
            assert not service.scheduler.parked

    asyncio.run(run())


def test_benchmark_snapshot_does_not_drain_work_or_leak_cache_keys(monkeypatch):
    monkeypatch.setattr(
        "trillium.server.telemetry",
        lambda: {"time_ns": 184, "duty_cycle_pct": [43.12], "peak_bytes_in_use": 152},
    )

    async def run():
        async with connection() as (client, service):
            headers = {
                "x-perence-tenant-id": "tenant-abc",
                "x-perence-run-id": "tenant-run",
            }
            assert (
                await client.post("/v1/chat/completions", json=body(), headers=headers)
            ).status == 200
            ids = list(service.scheduler.parked)
            steps = service.steps
            assert ids and steps == 3
            req = await client.get("/debug/ecu")
            assert req.status == 200
            assert req.headers["Cache-Control"] == "no-store"
            record = await req.json()
            assert "tenant-" not in json.dumps(record)
            assert record["device"]["duty_cycle_pct"] == [43.12]
            assert record["device"].get("power_w") is None
            assert record["cache"] == {
                "dtype": "fp8",
                "local_rows": 5,
                "global_rows": 5,
            }
            assert record["steps"] == steps
            assert record["active"] == record["waiting"] == 0
            assert service.steps == steps and list(service.scheduler.parked) == ids
            again = await client.post(
                "/v1/chat/completions", json=body(), headers=headers
            )
            assert (await again.json())["usage"]["prompt_tokens_details"][
                "cached_tokens"
            ] == 2

    asyncio.run(run())


def test_tokenization_pressure_cannot_starve_active_device_work():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        started = asyncio.Event()
        advance = threading.Event()
        release = threading.Event()
        async with connection() as (client, service):

            def gated(batch):
                if service.engine.steps == 0:
                    loop.call_soon_threadsafe(started.set)
                    assert advance.wait(5)
                return Device.run(service.engine, batch)

            service.engine.run = gated
            req = asyncio.create_task(client.post("/v1/chat/completions", json=body()))
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
                busy = loop.run_in_executor(None, release.wait, 5)
                advance.set()
                reply = await asyncio.wait_for(req, timeout=2)
                assert reply.status == 200 and service.steps == 3
                assert not busy.done()
            finally:
                advance.set()
                release.set()

    asyncio.run(run())


def test_aborted_delivery_cannot_publish_the_generated_prefix():
    from trillium.chat import Scope

    async def run():
        async with connection() as (client, service):
            scope = Scope("shop", "inbox", "")
            stream = service.frames(body(max_tokens=1), scope)
            uid, *_ = await anext(stream)
            assert (await anext(stream))[1] == {"content": "B"}
            headers = {"x-perence-tenant-id": "shop", "x-perence-run-id": "inbox"}
            r = await client.post("/v1/chat/completions", json=body(), headers=headers)
            cached = (await r.json())["usage"]["prompt_tokens_details"]["cached_tokens"]
            await stream.aclose()
            assert cached == 0
            assert service.cancelled == 1
            assert uid not in service.scheduler.parked
            assert not np.any(service.scheduler.local.owners == uid)
            assert not np.any(service.scheduler.full.owners == uid)
            assert len(service.scheduler.parked) == 1
            r = await client.post("/v1/chat/completions", json=body(), headers=headers)
            assert (await r.json())["usage"]["prompt_tokens_details"][
                "cached_tokens"
            ] == 2

    asyncio.run(run())


def test_cancellation_reaches_inflight_image_preparation_before_device_admission():
    import threading

    class Slow(Renderer):
        entered = threading.Event()
        stopped = threading.Event()

        def encode(self, data, cancel=None):
            self.entered.set()
            if cancel is not None and cancel.wait(2):
                self.stopped.set()
            return super().encode(data)

    async def run():
        slow = Slow()
        service = Service(Device(), slow, chunk=32, concurrency=8, queue=1)
        frames = service.frames(body(), None)
        task = asyncio.create_task(anext(frames))
        assert await asyncio.to_thread(slow.entered.wait, 2)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await frames.aclose()
        assert await asyncio.to_thread(slow.stopped.wait, 1)
        assert not service.admitted and not service.clients
        assert not service.scheduler and not service.engine.steps

    asyncio.run(run())
