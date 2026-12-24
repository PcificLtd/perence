import argparse
import asyncio
import contextlib
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Event
from typing import NamedTuple

import jax
import numpy as np
from aiohttp import web

from .assistant import check_capacity, load_assistant
from .chat import Chat, Input, RequestError, merge, scope_for
from .layout import MODEL, Layout
from .measure import check_chip, machine, telemetry
from .model import Engine, Evaluated
from .output import Ranking
from .schedule import EOS, Scheduler, greedy, sample
from .vision import Vision
from .weights import load


def log(**fields):
    print(json.dumps({"time_ns": time.time_ns(), **fields}, default=str), flush=True)


class Ticket(NamedTuple):
    request: Input
    rng: np.random.Generator
    queue: asyncio.Queue


@jax.jit
def shortlist(logits):
    if isinstance(logits, Ranking):
        values, order = jax.lax.top_k(logits.scores, 64)
        return values, jax.numpy.take_along_axis(logits.ids, order, axis=1)
    return jax.lax.top_k(logits, 64)


def execute(engine, batch, tickets):
    logits = engine.run(batch)
    if not tickets:
        jax.block_until_ready(engine.cache)
        return []
    if isinstance(logits, Evaluated):
        results = choose(logits.logits, batch, tickets)
        for i, (job, result) in enumerate(zip(batch.outputs, results, strict=True)):
            offset = i * (batch.lookahead + 1) + (
                len(result) - 1 if batch.lookahead else 0
            )
            job.hidden = logits.hidden[offset].copy()
        return results
    return choose(logits, batch, tickets)


def choose(logits, batch, tickets):
    depth = batch.lookahead
    cols = depth + 1
    direct = all(t.request.sampling.temperature == 0 for t in tickets)
    if direct:
        best = greedy(logits, len(tickets) * cols)
        if not depth:
            return best
    elif isinstance(logits, Ranking) and isinstance(logits.scores, np.ndarray):
        order = np.lexsort((logits.ids, -logits.scores), axis=1)[:, :64]
        values, indices = (np.take_along_axis(a, order, axis=1) for a in logits)
    else:
        values, indices = jax.device_get(shortlist(logits))
    results = []
    for i, ticket in enumerate(tickets):
        tokens = []
        job = batch.outputs[i]
        for j in range(min(cols, job.limit - len(job.generated))):
            row = i * cols + j
            token = (
                best[row]
                if direct
                else sample(
                    values[row], indices[row], ticket.request.sampling, ticket.rng
                )
            )
            tokens.append(token)
            if token in EOS or j == depth or token != batch.step.tokens[row + 1]:
                break
        results.append(tuple(tokens) if depth else tokens[0])
    return results


def failure(status, message):
    return web.json_response(
        {
            "error": {
                "message": message,
                "type": "invalid_request_error" if status < 500 else "server_error",
            }
        },
        status=status,
    )


def usage(job, reasoning):
    prompt = len(job.prompt)
    generated = len(job.generated)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": generated,
        "total_tokens": prompt + generated,
        "prompt_tokens_details": {"cached_tokens": job.cached},
        "completion_tokens_details": {
            "reasoning_tokens": reasoning,
            "accepted_prediction_tokens": job.accepted,
            "rejected_prediction_tokens": job.rejected,
        },
    }


class Service:
    def __init__(
        self,
        engine,
        chat,
        chunk=128,
        concurrency=32,
        queue=256,
        local=False,
        prefill=None,
        draft=0,
    ):
        self.engine = engine
        self.chat = chat
        self.scheduler = Scheduler(
            engine.layout, chunk, concurrency, retain=1024, prefill=prefill, draft=draft
        )
        self.limit = queue
        self.local = local
        self.clients = {}
        self.preparing = {}
        self.work = asyncio.Event()
        self.failed = False
        self.admitted = 0
        self.steps = 0
        self.cancelled = 0

    async def loop(self, worker):
        loop = asyncio.get_running_loop()
        try:
            while True:
                await self.work.wait()
                self.work.clear()
                while self.scheduler:
                    batch = self.scheduler.plan()
                    tickets = [self.clients[j] for j in batch.outputs]
                    results = await loop.run_in_executor(
                        worker, execute, self.engine, batch, tickets
                    )
                    self.steps += 1
                    self.scheduler.commit(batch, results)
                    if not self.scheduler:
                        self.reclaim()
                    for job, ticket, token in zip(
                        batch.outputs, tickets, results, strict=True
                    ):
                        if job.reason != "cancelled":
                            group = token if batch.lookahead else (token,)
                            for item in group[:-1]:
                                ticket.queue.put_nowait((item, None))
                            ticket.queue.put_nowait((group[-1], job.reason))
        except (
            RuntimeError,
            ValueError,
            ArithmeticError,
            MemoryError,
            TypeError,
            AssertionError,
        ):
            self.failed = True
            traceback.print_exc()
            for ticket in self.clients.values():
                ticket.queue.put_nowait((None, "error"))

    async def health(self, _request):
        return web.json_response(
            {
                "model": MODEL,
                "max_seq_len": self.engine.layout.extent,
                "max_concurrent_slots": self.scheduler.concurrency,
                "active": len(self.scheduler.active),
                "waiting": len(self.scheduler.waiting),
                "cancelled": self.cancelled,
                "steps": self.steps,
                "preemptions": self.scheduler.preemptions,
                "healthy": not self.failed,
            },
            status=503 if self.failed else 200,
        )

    async def snapshot(self, _request):
        device = await asyncio.to_thread(telemetry)
        s = self.scheduler

        def occupied(pool):
            return int(np.count_nonzero(pool.owners[: pool.used] >= 0))

        return web.json_response(
            {
                "steps": self.steps,
                "active": len(s.active),
                "waiting": len(s.waiting),
                "preemptions": s.preemptions,
                "cancelled": self.cancelled,
                "device": device,
                "cache": {
                    "dtype": s.layout.cache,
                    "local_rows": occupied(s.local),
                    "global_rows": occupied(s.full),
                },
            },
            headers={"Cache-Control": "no-store"},
        )

    async def models(self, _request):
        return web.json_response(
            {
                "object": "list",
                "data": [{"object": "model", "id": MODEL, "owned_by": "google"}],
            }
        )

    async def delete(self, req):
        tenant = req.headers.get("x-perence-tenant-id")
        if not tenant:
            return failure(400, "missing tenant")
        run = req.match_info["run"]
        self.clear(lambda s: (s.tenant, s.run) == (tenant, run))
        return web.Response(status=204)

    def reclaim(self):
        archive = getattr(self.engine, "archive", None)
        if archive is not None and self.scheduler.pending is None and archive.pages:
            full = self.scheduler.full
            archive.reclaim(full.owners[: full.used])

    def clear(self, match):
        for pending, scope in list(self.preparing.items()):
            if match(scope):
                self.preparing.pop(pending)
        for job in self.clients:
            if job.scope and match(job.scope):
                job.scope = None
        for uid, (scope, _) in list(self.scheduler.parked.items()):
            if match(scope):
                self.scheduler.release(uid)
                self.scheduler.parked.pop(uid)
        self.reclaim()

    async def frames(self, body, scope):
        if self.failed:
            raise RequestError(503, "device unavailable")
        if self.admitted >= self.limit:
            raise RequestError(429, "request queue full")
        if body.get("model", MODEL) != MODEL:
            raise RequestError(404, "unknown model")
        self.admitted += 1
        pending = Event()
        if scope:
            self.preparing[pending] = scope
        start = time.perf_counter()
        job = None
        delivered = False
        first = None
        try:
            try:
                data = await asyncio.to_thread(self.chat.encode, body, pending)
                parser = await asyncio.to_thread(self.chat.stream, data)
                ticket = Ticket(data, np.random.default_rng(data.seed), asyncio.Queue())
                if self.failed:
                    raise RequestError(503, "device unavailable")
                job = self.scheduler.submit(
                    data.tokens,
                    data.limit,
                    self.preparing.pop(pending, None),
                    data.images,
                )
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise RequestError(
                    400, "invalid chat request or context length"
                ) from exc
            self.clients[job] = ticket
            self.scheduler.delivering.add(job.id)
            self.work.set()
            enqueued = time.perf_counter()
            yield job.id, {"role": "assistant"}, None, None
            reasoning = 0
            while True:
                token, reason = await ticket.queue.get()
                if reason == "error":
                    raise RequestError(503, "device computation failed")
                if first is None:
                    first = time.perf_counter()
                if token not in EOS:
                    parts = list(parser.feed(token))
                    reasoning += int(any("reasoning_content" in p for p in parts))
                    for part in parts:
                        yield job.id, part, None, None
                if reason:
                    break
            for part in parser.finish():
                yield job.id, part, None, None
            finish = "tool_calls" if parser.calls and reason == "stop" else reason
            yield job.id, {}, finish, usage(job, reasoning)
            delivered = True
        finally:
            pending.set()
            self.admitted -= 1
            self.preparing.pop(pending, None)
            if job is not None:
                self.clients.pop(job)
                if not delivered:
                    self.scheduler.cancel(job)
                    self.cancelled += 1
                    self.reclaim()
                self.scheduler.delivering.discard(job.id)
                log(
                    event="request",
                    id=job.id,
                    reason=job.reason,
                    prompt=len(job.prompt),
                    completion=len(job.generated),
                    cached=job.cached,
                    accepted=job.accepted,
                    rejected=job.rejected,
                    images=len(job.images),
                    prepare_s=enqueued - start,
                    first_s=None if first is None else first - start,
                    total_s=time.perf_counter() - start,
                )

    async def post(self, req):
        try:
            body = await req.json()
            if not isinstance(body, dict) or not isinstance(
                body.get("stream_options") or {}, dict
            ):
                raise TypeError
        except (ValueError, TypeError):
            return failure(400, "invalid JSON object")
        stream = body.get("stream", False)
        output = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-store"}
        )
        meta = {
            "created": int(time.time()),
            "model": MODEL,
            "object": "chat.completion.chunk" if stream else "chat.completion",
        }
        message = {}

        async def send(obj):
            await output.write(
                b"data: "
                + json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
                + b"\n\n"
            )

        scope = scope_for(req.headers, body, self.local)
        try:
            async with contextlib.aclosing(self.frames(body, scope)) as frames:
                async for uid, delta, finish, info in frames:
                    if "id" not in meta:
                        meta["id"] = f"chatcmpl-{uid}"
                        if stream:
                            await output.prepare(req)
                    if stream:
                        await send(
                            {
                                **meta,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": delta,
                                        "finish_reason": finish,
                                    }
                                ],
                            }
                        )
                    else:
                        merge(message, delta)
        except RequestError as exc:
            if not output.prepared:
                return failure(exc.status, str(exc))
            await send({"error": {"message": str(exc)}})
            return output
        if stream:
            if (body.get("stream_options") or {}).get("include_usage"):
                await send({**meta, "choices": [], "usage": info})
            await output.write(b"data: [DONE]\n\n")
            await output.write_eof()
            return output
        return web.json_response(
            {
                **meta,
                "usage": info,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            },
            headers={
                "Cache-Control": "no-store",
                "X-Perence-Cached-Tokens": str(
                    info["prompt_tokens_details"]["cached_tokens"]
                ),
            },
        )


def application(service, realtime=False):
    app = web.Application(client_max_size=32 * 1024**2)

    async def context(_app):
        with ThreadPoolExecutor(max_workers=1) as worker:
            task = asyncio.create_task(service.loop(worker))
            yield
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    app.cleanup_ctx.append(context)
    if realtime:
        from .realtime import socket_chat

        app.router.add_get("/v1/realtime", partial(socket_chat, service=service))
    app.router.add_get("/health", service.health)
    app.router.add_get("/debug/ecu", service.snapshot)
    app.router.add_get("/v1/models", service.models)
    app.router.add_post("/v1/chat/completions", service.post)
    app.router.add_delete("/v1/cache/run/{run}", service.delete)
    return app


async def monitor(_app):
    async def sample_device():
        while True:
            log(event="sample", stats=await asyncio.to_thread(telemetry))
            await asyncio.sleep(5)

    task = asyncio.create_task(sample_device())
    yield
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def load_tokenizer(path):
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    source = Path(path)
    return TokenizersBackend(
        tokenizer_file=str(source / "tokenizer.json"),
        chat_template=(source / "chat_template.jinja").read_text(),
        **json.loads((source / "tokenizer_config.json").read_text()),
    )


def load_engine(args):
    start = time.perf_counter()
    check_chip(jax.devices())
    host = machine()
    log(event="start", host=host, args=vars(args))
    layout = Layout(
        args.local, args.full, args.cache, compact=args.compact, context=args.context
    )
    fp8 = args.kernel == "pallas"
    with ThreadPoolExecutor(1) as pool:
        proposal = None
        if args.assistant:
            check_capacity(layout, host["hbm_limit"], fp8=fp8)
            proposal = pool.submit(load_assistant, args.assistant, fp8=fp8)
        else:
            layout.check(host["hbm_limit"])
        weights = load(
            args.packed, put=jax.device_put, workers=args.workers, compact=args.compact
        )
        assistant = proposal.result() if proposal else None
    engine = Engine(weights, layout, args.kernel, assistant)
    jax.block_until_ready((weights, engine.cache, assistant))
    log(event="weights", load_s=time.perf_counter() - start)
    return engine


def startup(args):
    with ThreadPoolExecutor(1) as workers:
        tokenizer = workers.submit(load_tokenizer, args.model)
        engine = load_engine(args)
        return engine, Chat(tokenizer.result(), Vision(args.model))


def main(args):
    start = time.perf_counter()
    if args.compile_only:
        if (
            not jax.config.jax_compilation_cache_dir
            or not jax.config.jax_enable_compilation_cache
        ):
            raise ValueError(
                "--compile-only requires JAX_COMPILATION_CACHE_DIR and caching enabled"
            )
        engine = load_engine(args)
    else:
        engine, chat = startup(args)
    if args.compile_only or args.preload:
        from .warmup import warmup

        warmup(
            engine,
            args.prefill or args.chunk,
            args.draft if args.assistant else 0,
            args.workers,
            log,
        )
        log(event="compiled", elapsed_s=time.perf_counter() - start, stats=telemetry())
        if args.compile_only:
            return
    service = Service(
        engine,
        chat,
        args.chunk,
        args.concurrency,
        args.queue,
        args.local_cache,
        args.prefill,
        args.draft if args.assistant else 0,
    )
    app = application(service, args.realtime)
    app.cleanup_ctx.append(monitor)
    log(event="ready", load_s=time.perf_counter() - start, stats=telemetry())
    web.run_app(
        app,
        host="127.0.0.1",
        port=args.port,
        handler_cancellation=True,
        access_log=None,
        print=None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("--local-cache", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    for key, default in (
        ("workers", 4),
        ("local", 1536),
        ("full", 4096),
        ("context", None),
        ("chunk", 128),
        ("prefill", None),
        ("concurrency", 32),
        ("queue", 256),
        ("port", 8000),
    ):
        parser.add_argument("--" + key, type=int, default=default)
    preparation = parser.add_mutually_exclusive_group()
    preparation.add_argument("--compile-only", action="store_true")
    preparation.add_argument("--preload", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--assistant", type=Path)
    parser.add_argument("--draft", type=int, choices=range(1, 8), default=6)
    parser.add_argument("--cache", choices=("fp8", "bf16"), default="fp8")
    parser.add_argument(
        "--kernel", choices=("pallas", "mixed", "xla"), default="pallas"
    )
    main(parser.parse_args())
