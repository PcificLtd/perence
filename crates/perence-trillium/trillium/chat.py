import json
from copy import deepcopy
from typing import NamedTuple

from .schedule import Image, Sampling
from .vision import patches, read_image


class Scope(NamedTuple):
    tenant: str
    run: str
    key: str


def scope_for(headers, body, local=False):
    if (
        body.get("store") is False
        or headers.get("x-perence-zdr", "").lower() in ("true", "1")
        or "no-store" in headers.get("cache-control", "").lower()
    ):
        return None
    tenant = headers.get("x-perence-tenant-id")
    if not tenant and not local:
        return None
    return Scope(
        tenant or "",
        headers.get("x-perence-run-id", ""),
        headers.get("x-perence-cache-key", ""),
    )


class Input(NamedTuple):
    tokens: list[int]
    images: list[Image]
    limit: int
    sampling: Sampling
    seed: int


def add_format(messages, fmt):
    if fmt.get("type", "text") == "text":
        return
    instruction = "Return only JSON, without Markdown fences or commentary."
    if fmt.get("type") == "json_schema":
        schema = fmt.get("json_schema", {}).get("schema")
        if not isinstance(schema, dict):
            raise ValueError("missing JSON schema")
        instruction += " Follow this JSON Schema.\n" + json.dumps(
            schema, separators=(",", ":"), ensure_ascii=False
        )
    elif fmt.get("type") != "json_object":
        raise ValueError("unsupported response_format")
    if messages[0]["role"] in ("system", "developer"):
        content = messages[0]["content"]
        if isinstance(content, list):
            content.append({"type": "text", "text": instruction})
        else:
            messages[0]["content"] = content + "\n" + instruction
    else:
        messages.insert(0, {"role": "system", "content": instruction})


class Chat:
    def __init__(self, tokenizer, vision=None):
        self.tok = tokenizer
        self.vision = vision

    def encode(self, body, cancel=None):
        messages = deepcopy(body.get("messages"))
        if not isinstance(messages, list) or not any(
            m.get("role") == "user" for m in messages
        ):
            raise ValueError("missing user messages")
        effort = body.get("reasoning_effort", "none")
        if effort not in ("none", "low", "medium", "high"):
            raise ValueError("unknown reasoning effort")
        limit = body.get("max_completion_tokens", body.get("max_tokens", 512))
        seed = body.get("seed", 0)
        if type(limit) is not int or limit < 1 or type(seed) is not int or seed < 0:
            raise ValueError("invalid token limit or seed")
        sampling = Sampling(
            float(body.get("temperature", 1)), float(body.get("top_p", 0.95))
        )
        pictures = []
        for msg in messages:
            if msg.get("role") not in (
                "developer",
                "system",
                "user",
                "assistant",
                "tool",
            ):
                raise ValueError("unknown message role")
            for call in msg.get("tool_calls", []):
                fn = call["function"]
                if isinstance(fn["arguments"], str):
                    fn["arguments"] = json.loads(fn["arguments"])
                if not isinstance(fn["arguments"], dict):
                    raise TypeError("expected object arguments")
            if isinstance(msg.get("content"), list):
                for item in msg["content"]:
                    if item["type"] == "image_url":
                        if self.vision is None or len(pictures) >= 8:
                            raise ValueError("vision unavailable or too many images")
                        pictures.append(read_image(item["image_url"]["url"]))
                    elif item["type"] != "text":
                        raise ValueError("unsupported content")
        add_format(messages, body.get("response_format") or {})
        tools = body.get("tools") or []
        tokens = self.tok.apply_chat_template(
            messages,
            tools=tools or None,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=effort in ("medium", "high"),
            sanitize_control_tokens=True,
        )
        images = []
        if pictures:
            tokens, images = patches(
                tokens, self.vision.project(pictures, cancel), self.tok
            )
        return Input(tokens, images, limit, sampling, seed)

    def stream(self, request):
        spec = deepcopy(self.tok.response_template)
        spec["fields"]["tool_calls"] = {
            "open": "<|tool_call>",
            "close": "<tool_call|>",
            "content": "text",
            "repeats": True,
        }
        return Stream(
            self.tok.get_response_parser(
                response_template=spec, prefix=request.tokens, token_ids=True
            )
        )


class Call:
    def __init__(self, index):
        self.index = index
        self.header = ""
        self.started = False
        self.mode = ""
        self.stack = []
        self.key = False
        self.escaped = False

    def encode(self, text):
        pieces = []
        while text:
            if self.mode in ("", "gemma") and text.startswith('<|"|>'):
                self.mode = "" if self.mode else "gemma"
                self.key = False
                pieces.append('"')
                text = text[5:]
                continue
            c, text = text[0], text[1:]
            if self.mode == "gemma":
                pieces.append(json.dumps(c, ensure_ascii=False)[1:-1])
                continue
            if self.mode == "json":
                if not self.escaped and c == '"':
                    self.mode = ""
                self.escaped = not self.escaped and c == "\\"
                pieces.append(c)
                continue
            if self.mode == "key" and (c == ":" or c.isspace()):
                pieces.append('"')
                self.mode = ""
            if self.key and not c.isspace():
                if c not in '"}':
                    pieces.append('"')
                    self.mode = "key"
                self.key = False
            if c == '"':
                self.mode = "json"
            elif c in "{[":
                self.stack.append(c)
                self.key = c == "{"
            elif c in "}]" and self.stack:
                self.stack.pop()
            elif c == ",":
                self.key = bool(self.stack and self.stack[-1] == "{")
            pieces.append(c)
        return "".join(pieces)

    def feed(self, text):
        first = not self.started
        if first:
            name, opening, rest = text.partition("{")
            self.header += name
            if not opening:
                return None
            text = opening + rest
            self.started = True
        args = self.encode(text)
        if not args:
            return None
        call = {"index": self.index, "function": {"arguments": args}}
        if first:
            call.update(id=f"call_{self.index}", type="function")
            call["function"]["name"] = self.header.removeprefix("call:").strip()
        return {"tool_calls": [call]}


class Stream:
    def __init__(self, parser):
        self.parser = parser
        self.calls = 0
        self.call = None

    def translate(self, events):
        for event in events:
            field = event["field"]
            kind = event["type"]
            if field == "tool_calls":
                if kind == "region_open":
                    self.call = Call(self.calls)
                elif kind == "region_chunk":
                    if part := self.call.feed(event["text"]):
                        yield part
                elif kind == "region_close":
                    if self.call.started:
                        self.calls += 1
                    else:
                        yield {"content": self.call.header}
                    self.call = None
            elif (
                kind == "region_chunk"
                and field in ("content", "thinking")
                and event["text"]
            ):
                yield {
                    "content" if field == "content" else "reasoning_content": event[
                        "text"
                    ]
                }

    def feed(self, token):
        return self.translate(self.parser.feed([token]))

    def finish(self):
        return self.translate(self.parser.finalize()[1])


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def merge(message, delta):
    for key, value in delta.items():
        if key != "tool_calls":
            message[key] = message.get(key, "") + value
            continue
        calls = message.setdefault(key, [])
        for call in value:
            i = call["index"]
            if len(calls) == i:
                calls.append({k: v for k, v in call.items() if k != "index"})
            else:
                calls[i]["function"]["arguments"] += call["function"]["arguments"]
