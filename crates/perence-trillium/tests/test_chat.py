import base64
import copy
import io
import json

import numpy as np
import pytest
from PIL import Image as PILImage

from trillium.chat import Chat, Stream, scope_for
from trillium.vision import patches, read_image


class Tokenizer:
    image_token_id = 258880
    boi_token_id = 255999
    eoi_token_id = 258882

    def apply_chat_template(self, messages, **settings):
        self.messages = messages
        self.settings = settings
        pictures = sum(
            1
            for m in messages
            if isinstance(m.get("content"), list)
            for c in m["content"]
            if c["type"] == "image_url"
        )
        return [2, 31] + [self.image_token_id, 45] * pictures + [7]

    def get_response_parser(self, **kwargs):
        self.parser = kwargs
        return self


def message(**kwargs):
    return {
        "messages": [{"role": "user", "content": "Tell me the time in Florence."}],
        **kwargs,
    }


def png():
    buf = io.BytesIO()
    PILImage.new("RGB", (8, 10), (255, 162, 34)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_gemma_prompt_and_sampling_preserve_settings():
    t = Tokenizer()
    body = message(
        reasoning_effort="low", max_tokens=151, seed=87, temperature=0.2, top_p=0.87
    )
    req = Chat(t).encode(body)
    assert req.tokens == [2, 31, 7] and req.limit == 151 and req.seed == 87
    assert req.sampling.temperature == 0.2 and req.sampling.top_p == 0.87
    assert t.messages == body["messages"] and not t.settings["enable_thinking"]
    assert t.settings["add_generation_prompt"]
    assert t.settings["sanitize_control_tokens"]
    medium = Chat(t).encode(
        message(reasoning_effort="medium", max_completion_tokens=316)
    )
    assert medium.limit == 316 and t.settings["enable_thinking"]


def test_schema_is_passed_to_the_model_without_answer_injection():
    t = Tokenizer()
    schema = {
        "type": "object",
        "required": ["price"],
        "properties": {"price": {"type": "number"}},
    }
    body = message(
        response_format={
            "type": "json_schema",
            "json_schema": {"strict": True, "schema": schema},
        }
    )
    original = copy.deepcopy(body)
    Chat(t).encode(body)
    assert t.messages[-1] == original["messages"][0]
    assert t.messages[0]["role"] == "system"
    assert json.dumps(schema, separators=(",", ":")) in t.messages[0]["content"]
    assert body == original


def test_tool_history_string_arguments_become_objects():
    t = Tokenizer()
    body = message(
        tools=[
            {
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}},
            }
        ]
    )
    body["messages"].extend(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {
                            "name": "weather",
                            "arguments": '{"city":"Seoul"}',
                        },
                    }
                ],
            },
            {"role": "tool", "content": "Cloudy", "tool_call_id": "call_0"},
        ]
    )
    Chat(t).encode(body)
    assert t.messages[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Seoul"}
    assert t.settings["tools"] == body["tools"]
    assert (
        body["messages"][1]["tool_calls"][0]["function"]["arguments"]
        == '{"city":"Seoul"}'
    )


def test_bad_chat_requests_are_rejected():
    for body in (
        {},
        message(max_tokens=-5),
        message(temperature=-1),
        message(top_p=1.1),
        message(seed=-18),
        message(reasoning_effort="extra"),
        message(response_format={"type": "invalid"}),
        message(max_completion_tokens="19"),
        message(messages=[{"role": "assistant", "content": ""}]),
    ):
        with pytest.raises(ValueError):
            Chat(Tokenizer()).encode(body)


def test_stream_preserves_utf8_and_translates_tool_arguments_and_thinking():
    class Parser:
        def feed(self, ids):
            assert ids == [992]
            return [
                {"type": "region_chunk", "field": "thinking", "text": "checking"},
                {"type": "region_chunk", "field": "content", "text": "你好"},
                {"type": "region_open", "field": "tool_calls"},
                {
                    "type": "region_chunk",
                    "field": "tool_calls",
                    "text": 'call:check{list:[1,false,<|"|>你<|"|>]}',
                },
                {"type": "region_close", "field": "tool_calls"},
            ]

        def finalize(self):
            return {}, [{"type": "region_chunk", "field": "content", "text": "!"}]

    stream = Stream(Parser())
    a = list(stream.feed(992))
    assert a[:2] == [{"reasoning_content": "checking"}, {"content": "你好"}]
    call = a[2]["tool_calls"][0]
    assert len(a) == 3 and call["index"] == 0 and call["function"]["name"] == "check"
    assert json.loads(call["function"]["arguments"]) == {"list": [1, False, "你"]}
    assert list(stream.finish()) == [{"content": "!"}]
    assert stream.calls == 1


def test_isolation_opt_out_precedes_cache_key_and_scoped_to_run():
    headers = {
        "x-perence-tenant-id": "t",
        "x-perence-run-id": "r",
        "x-perence-cache-key": "k",
    }
    a = scope_for(headers, {})
    assert a and a != scope_for({**headers, "x-perence-tenant-id": "v"}, {})
    assert a != scope_for({**headers, "x-perence-run-id": "v"}, {})
    assert not scope_for(headers, {"store": False})
    assert not scope_for({**headers, "x-perence-zdr": "true"}, {})
    assert not scope_for({**headers, "cache-control": "private, no-store"}, {})
    assert not scope_for({}, {})
    assert scope_for({}, {}, local=True)
    assert not scope_for({}, {"store": False}, local=True)


def test_image_extraction_only_decodes_local_data_and_projects_every_image():
    with pytest.raises(ValueError):
        read_image("https://invalid.example/never-fetch.png")
    with pytest.raises(ValueError):
        read_image("data:image/png;base64,not-an-image")
    assert read_image(png()).size == (8, 10)
    rows = np.ones((3, 5376), "f")
    t = Tokenizer()
    with pytest.raises(ValueError):
        patches([2, 3], [rows], t)

    class Vision:
        def project(self, images, cancel=None):
            assert len(images) == 2 and all(x.size == (8, 10) for x in images)
            return [rows, rows[:2]]

    picture = {"type": "image_url", "image_url": {"url": png()}}
    req = Chat(t, Vision()).encode(
        message(
            messages=[
                {
                    "role": "user",
                    "content": [picture, {"type": "text", "text": "Compare"}, picture],
                }
            ]
        )
    )
    assert req.tokens == [
        2,
        31,
        255999,
        258880,
        258880,
        258880,
        258882,
        45,
        255999,
        258880,
        258880,
        258882,
        45,
        7,
    ]
    assert [p.start for p in req.images] == [3, 9]
    assert [len(p.rows) for p in req.images] == [3, 2]


def test_native_arguments_are_streamed_before_the_call_closes():
    chunks = [
        "call",
        "\u003asearch",
        "{",
        "q",
        "uery",
        ":",
        '<|"|>',
        "Navy",
        ' "sale"',
        "\n",
        "{s:1}\\",
        '<|"|>',
        ",",
        "filters",
        ":",
        "[{",
        "brand",
        ":",
        '<|"|>',
        "海",
        '<|"|>',
        "},{",
        "max_price",
        ":",
        "4",
        ".99",
        "}],",
        "sale:",
        "true,",
        '"codes":',
        "[4,5,6],",
        "notes:null}",
    ]

    class Parser:
        def feed(self, ids):
            if ids[0] == -1:
                return [{"type": "region_open", "field": "tool_calls"}]
            if ids[0] == len(chunks):
                return [{"type": "region_close", "field": "tool_calls"}]
            return [
                {"type": "region_chunk", "field": "tool_calls", "text": chunks[ids[0]]}
            ]

    stream = Stream(Parser())
    for i in range(2):
        frames = []
        for idx in range(-1, len(chunks)):
            frames.extend(stream.feed(idx))
        assert len(frames) > 10
        calls = [e["tool_calls"][0] for e in frames]
        assert {c["index"] for c in calls} == {i}
        assert calls[0]["function"]["name"] == "search" and all(
            "name" not in c["function"] for c in calls[1:]
        )
        text = "".join(c["function"]["arguments"] for c in calls)
        assert json.loads(text) == {
            "query": 'Navy "sale"\n{s:1}\\',
            "filters": [{"brand": "海"}, {"max_price": 4.99}],
            "sale": True,
            "codes": [4, 5, 6],
            "notes": None,
        }
        assert list(stream.feed(len(chunks))) == []
    assert stream.calls == 2
