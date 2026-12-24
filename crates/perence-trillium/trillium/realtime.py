import asyncio
import contextlib
import secrets

from aiohttp import WSMsgType, web

from .chat import RequestError, merge, scope_for
from .layout import MODEL


class Session:
    def __init__(self, service, ws, headers):
        self.service = service
        self.ws = ws
        self.headers = headers
        self.id = "session_" + secrets.token_hex(12)
        self.options = {"model": MODEL}
        self.draft = ""
        self.history = []
        self.response = None
        self.active = None

    async def send(self, kind, **fields):
        await self.ws.send_json({"type": kind, **fields})

    async def error(self, message):
        await self.send("error", error={"message": message})

    async def cancel(self):
        if self.active is not None:
            self.active.cancel()
            with contextlib.suppress(asyncio.CancelledError, ConnectionError):
                await self.active
            self.active = None

    async def answer(self, options):
        rid = "resp_" + secrets.token_hex(12)
        self.response = rid
        history = (
            self.history[:-1]
            if self.history[-1]["role"] == "assistant"
            else self.history[:]
        )
        messages = history[:]
        if instructions := options.get("instructions"):
            messages.insert(0, {"role": "system", "content": instructions})
        body = {
            **options,
            "messages": messages,
            "max_completion_tokens": options.get("max_output_tokens", 512),
        }
        scope = scope_for(self.headers, body, True)
        if scope:
            scope = scope._replace(key=self.id)
        reply = {}
        try:
            async with contextlib.aclosing(self.service.frames(body, scope)) as frames:
                async for _, part, finish, info in frames:
                    merge(reply, part)
                    if part.get("role"):
                        await self.send(
                            "response.created",
                            response={"id": rid, "status": "in_progress"},
                        )
                    for key, name in (
                        ("content", "output_text"),
                        ("reasoning_content", "reasoning_text"),
                    ):
                        if key in part:
                            await self.send(
                                "response." + name + ".delta",
                                response_id=rid,
                                delta=part[key],
                            )
                    for call in part.get("tool_calls", []):
                        await self.send(
                            "response.function_call_arguments.delta",
                            response_id=rid,
                            output_index=call["index"],
                            delta=call["function"]["arguments"],
                        )
            for i, call in enumerate(reply.get("tool_calls", [])):
                await self.send(
                    "response.function_call_arguments.done",
                    response_id=rid,
                    output_index=i,
                    call_id=call["id"],
                    **call["function"],
                )
            self.history = [*history, reply]
            usage = {
                "input_tokens": info["prompt_tokens"],
                "output_tokens": info["completion_tokens"],
                "total_tokens": info["total_tokens"],
            }
            await self.send(
                "response.done",
                response={
                    "id": rid,
                    "status": "completed",
                    "finish_reason": finish,
                    "usage": usage,
                },
            )
        except asyncio.CancelledError:
            if not self.ws.closed:
                await self.send(
                    "response.done", response={"id": rid, "status": "cancelled"}
                )
            raise
        except RequestError as exc:
            await self.error(str(exc))
        finally:
            self.response = None

    async def receive(self, frame):
        kind = frame["type"].replace("input_text_buffer.", "input_buffer.")
        if kind == "session.update":
            options = frame["session"]
            if not isinstance(options, dict) or options.get("model", MODEL) != MODEL:
                raise ValueError
            self.options.update(options)
            await self.send("session.updated", session={"id": self.id, "model": MODEL})
        elif kind == "input_buffer.clear":
            self.draft = ""
            await self.send("input_buffer.cleared", discarded_prefill_tokens=0)
        elif kind in ("input_buffer.append", "input_buffer.set"):
            draft = (
                self.draft + frame["delta"]
                if kind.endswith(".append")
                else frame["text"]
            )
            if not isinstance(draft, str) or len(draft) > 1024**2:
                raise ValueError
            self.draft = draft
        elif kind == "response.cancel":
            if (
                not self.active
                or self.active.done()
                or frame.get("response_id", self.response) != self.response
            ):
                raise ValueError
            await self.cancel()
        elif self.active and not self.active.done():
            await self.error("finish or cancel the active response")
        elif kind == "input_buffer.commit":
            text = frame.get("text", self.draft)
            if not isinstance(text, str) or not text:
                raise ValueError
            self.history.append({"role": "user", "content": text})
            self.draft = ""
            await self.send("input_buffer.committed", wasted_prefill_tokens=0)
        elif kind == "conversation.item.create":
            item = frame["item"]
            if item.get("role") not in ("user", "tool") or "content" not in item:
                raise ValueError
            self.history.append(item)
            await self.send("conversation.item.created", item=item)
        elif kind == "response.create" and self.history:
            options = {**self.options, **frame.get("response", {})}
            self.active = asyncio.create_task(self.answer(options))
        else:
            raise ValueError


async def socket_chat(request, *, service):
    if request.query.get("model", MODEL) != MODEL:
        raise web.HTTPNotFound()
    ws = web.WebSocketResponse(max_msg_size=32 * 1024**2)
    await ws.prepare(request)
    session = Session(service, ws, request.headers)
    await session.send("session.created", session={"id": session.id, "model": MODEL})
    try:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                break
            try:
                await session.receive(msg.json())
            except (KeyError, TypeError, ValueError, AttributeError):
                await session.error("invalid realtime event")
    finally:
        await session.cancel()
        service.clear(lambda scope: scope.key == session.id)
    return ws
