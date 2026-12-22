import argparse
import array
import json
import os
import resource
import struct
import sys

LIMIT = 1_048_576
FRAME_LIMIT = 64 << 20
CHAT_KEYS = {"messages", "tools", "reasoning_effort", "response_format", "continue_final_message"}


def read_exact(count):
    data = bytearray()
    while len(data) < count:
        chunk = os.read(0, min(count - len(data), 1 << 20))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return data


def write_all(fd, data):
    view = memoryview(data).cast("B")
    while view:
        view = view[os.write(fd, view):]


def encode(body, tokenizer, request_type):
    if not isinstance(body, dict):
        raise ValueError
    if body.keys() == {"prompt"} and isinstance(body["prompt"], str):
        return tokenizer.instruct_tokenizer.tokenizer.encode(body["prompt"], bos=True, eos=False)
    if body.keys() - CHAT_KEYS or not isinstance(body.get("messages"), list) or not body["messages"]:
        raise ValueError
    for message in body["messages"]:
        if message.get("role") == "developer":
            message["role"] = "system"
        if message.get("role") == "assistant" and "prefix" in message:
            prefix = message["prefix"]
            if not isinstance(prefix, bool) or (prefix and message is not body["messages"][-1]):
                raise ValueError
            if message is body["messages"][-1] and body.setdefault("continue_final_message", prefix) != prefix:
                raise ValueError
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") in ("text", "input_text"):
                    part["type"] = "text"
                    continue
                if part.get("type") == "thinking" and message["role"] == "assistant":
                    continue
                if part.get("type") not in ("image_url", "input_image"):
                    raise ValueError
                image = part.get("image_url", part)
                url = image if isinstance(image, str) else image["url"]
                header, _, data = url.partition(",")
                if header not in ("data:image/png;base64", "data:image/jpeg;base64") or not data:
                    raise ValueError
                part["type"] = "image_url"
                if image is part:
                    part["image_url"] = {"url": part.pop("url")}
        elif content is not None and not isinstance(content, str):
            raise ValueError
    if body.get("reasoning_effort") == "medium":
        body["reasoning_effort"] = "high"
    convert = getattr(request_type, "from_openai", request_type)
    return tokenizer.encode_chat_completion(convert(**body)).tokens


def respond(fd, size, tokenizer, request_type):
    data = read_exact(size)
    try:
        tokens = encode(json.loads(data.decode("utf-8")), tokenizer, request_type)
        if not 0 < len(tokens) <= LIMIT:
            raise ValueError
        result = array.array("I", tokens)
        if sys.byteorder != "little":
            result.byteswap()
    except Exception:
        write_all(fd, bytes(4))
        return
    write_all(fd, struct.pack("<I", len(result)))
    write_all(fd, result)


def main():
    output = os.dup(1)
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    parser = argparse.ArgumentParser()
    parser.add_argument("tekken")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    if args.private:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if sys.platform == "linux":
            import ctypes
            if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:
                return 1
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tokenizer = MistralTokenizer.from_file(args.tekken)
    write_all(output, b"MISTV015")
    while True:
        try:
            size, = struct.unpack("<I", read_exact(4))
        except EOFError:
            return 0
        if size > FRAME_LIMIT:
            write_all(output, bytes(4))
            return 1
        if args.private:
            pid = os.fork()
            if pid:
                if os.waitpid(pid, 0) != (pid, 0):
                    return 1
                write_all(output, b"R")
                continue
            try:
                respond(output, size, tokenizer, ChatCompletionRequest)
            except BaseException:
                os._exit(1)
            os._exit(0)
        respond(output, size, tokenizer, ChatCompletionRequest)


if __name__ == "__main__":
    raise SystemExit(main())
