#!/usr/bin/env python3
"""Probe the Perence NemoChonk WebSocket prefill endpoint + chat telemetry.

Stdlib-only client for the `perence-ws-prefill` OpenCode plugin protocol:
  connect -> expect {"type":"ready",...}
  send {"type":"system","session_id":...,"messages":[{"role":"system",...}],...}
       -> expect {"type":"prefill_ack","stage":...}
  send {"type":"draft","session_id":...,"text":...,"min_delta_tokens":4}
       -> expect {"type":"prefill_ack","stage":...}

Optionally (--chat) sends two identical /v1/chat/completions requests and
prints x-perence-* telemetry headers + usage cached_tokens and latency.

Exit codes:
  0 = OK
  2 = WebSocket handshake failed (route missing / wrong server build)
  3 = protocol assertion failed
  4 = chat cached-token assertion failed (with --require-cached)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import select
import socket
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def ws_connect(host: str, port: int, path: str, timeout: float):
    """Open a TCP connection and perform the RFC6455 client handshake."""
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.settimeout(timeout)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "User-Agent: perence-ws-prefill-probe/1.0\r\n"
        "\r\n"
    )
    sock.sendall(req.encode("ascii"))
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
        if len(buf) > 65536:
            break
    head, _, rest = buf.partition(b"\r\n\r\n")
    lines = head.decode("latin-1", errors="replace").split("\r\n")
    status = lines[0] if lines else ""
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    if " 101 " not in status + " ":
        try:
            sock.close()
        except OSError:
            pass
        body = rest[:512].decode("utf-8", errors="replace")
        raise ConnectionError(f"WS handshake failed: {status!r} body={body!r}")
    expect = base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")
    got = headers.get("sec-websocket-accept", "")
    if got != expect:
        sock.close()
        raise ConnectionError(f"WS accept mismatch: got {got!r} expected {expect!r}")
    return sock, rest


class WsClient:
    def __init__(self, sock: socket.socket, initial: bytes = b""):
        self.sock = sock
        self.buf = bytearray(initial)

    def _fill(self, n: int, deadline: float) -> bool:
        while len(self.buf) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            r, _, _ = select.select([self.sock], [], [], remaining)
            if not r:
                return False
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("WebSocket closed by server")
            self.buf.extend(chunk)
        return True

    def send_frame(self, opcode: int, payload: bytes, fin: bool = True):
        b0 = (0x80 if fin else 0) | (opcode & 0x0F)
        n = len(payload)
        mask = os.urandom(4)
        hdr = bytearray([b0])
        if n < 126:
            hdr.append(0x80 | n)
        elif n <= 0xFFFF:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def send_json(self, obj: dict):
        data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_frame(0x1, data)

    def send_pong(self, payload: bytes):
        self.send_frame(0xA, payload)

    def recv_frame(self, timeout: float):
        """Return (opcode, payload_bytes) or None on timeout."""
        deadline = time.monotonic() + timeout
        if not self._fill(2, deadline):
            return None
        b0, b1 = self.buf[0], self.buf[1]
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        pos = 2
        if length == 126:
            if not self._fill(pos + 2, deadline):
                return None
            length = struct.unpack("!H", bytes(self.buf[pos:pos + 2]))[0]
            pos += 2
        elif length == 127:
            if not self._fill(pos + 8, deadline):
                return None
            length = struct.unpack("!Q", bytes(self.buf[pos:pos + 8]))[0]
            pos += 8
        mask_key = b""
        if masked:
            if not self._fill(pos + 4, deadline):
                return None
            mask_key = bytes(self.buf[pos:pos + 4])
            pos += 4
        if not self._fill(pos + length, deadline):
            return None
        payload = bytes(self.buf[pos:pos + length])
        del self.buf[:pos + length]
        if masked:
            payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        # Handle fragmented messages conservatively.
        if not fin:
            combined = bytearray(payload)
            while True:
                nxt = self.recv_frame(max(0.05, deadline - time.monotonic()))
                if nxt is None:
                    raise ConnectionError("timed out waiting for continuation frame")
                nop, npl = nxt
                if nop == 0x8:
                    raise ConnectionError("server closed during fragmented message")
                if nop == 0x9:
                    self.send_pong(npl)
                    continue
                combined.extend(npl)
                # Best-effort: return combined when next frame has FIN; recursively
                # read raw until final continuation without FIN is handled by caller.
                if len(combined) >= length:
                    payload = bytes(combined)
                    break
        return opcode, payload

    def recv_json(self, timeout: float):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            frame = self.recv_frame(remaining)
            if frame is None:
                return None
            opcode, payload = frame
            if opcode == 0x8:
                code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else None
                raise ConnectionError(f"server sent WS close frame (code={code})")
            if opcode == 0x9:
                self.send_pong(payload)
                continue
            if opcode == 0xA:
                continue
            if opcode in (0x1, 0x2):
                text = payload.decode("utf-8", errors="replace")
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return {"type": "_non_json", "raw": text}

    def close(self):
        try:
            self.send_frame(0x8, struct.pack("!H", 1000))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def recv_until(ws: WsClient, want_type: str, timeout: float, label: str, stop_on_ack: bool = False):
    """Read frames until want_type arrives (or timeout / error frame)."""
    deadline = time.monotonic() + timeout
    frames = []
    ack = None
    while time.monotonic() < deadline:
        remaining = max(0.05, deadline - time.monotonic())
        msg = ws.recv_json(remaining)
        if msg is None:
            break
        frames.append(msg)
        print(f"  << {json.dumps(msg, separators=(',', ':'))}", flush=True)
        mtype = msg.get("type")
        if mtype == "ping":
            try:
                ws.send_json({"type": "pong"})
            except OSError:
                pass
        if mtype == "error":
            raise RuntimeError(f"server error frame during {label}: {msg.get('message') or msg}")
        if mtype == want_type:
            ack = msg
            if stop_on_ack or mtype == "prefill_ack":
                break
    if ack is None:
        raise TimeoutError(f"timed out waiting for '{want_type}' ({label}); frames={frames}")
    return ack, frames


def probe_ws(args, base_http: str):
    parsed = urllib.parse.urlparse(args.ws_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    path = parsed.path or "/v1/ws/prefill"
    if parsed.query:
        path += "?" + parsed.query
    print(f"[ws] connecting to {args.ws_url} ({host}:{port}{path})")
    try:
        sock, rest = ws_connect(host, port, path, args.timeout)
    except Exception as exc:  # noqa: BLE001
        print(f"WS_CONNECT_FAIL: {exc}", file=sys.stderr)
        print(
            "WS_WS_ERROR: /v1/ws/prefill route may not be available on this server build "
            "(OpenCode plugin will fall back to HTTP until the WS route lands)",
            file=sys.stderr,
        )
        return 2
    ws = WsClient(sock, rest)
    print("[ws] handshake 101 Switching Protocols OK")
    session_id = args.session_id or f"probe-{int(time.time())}"
    try:
        # ready frame is optional only if --no-wait-ready; otherwise required.
        if not args.no_wait_ready:
            ready, _ = recv_until(ws, "ready", args.timeout, "ready", stop_on_ack=True)
            print(
                f"[ws] ready: model={ready.get('model')} max_seq_len={ready.get('max_seq_len')} "
                f"protocol={ready.get('protocol')}"
            )
        if not args.skip_ping:
            try:
                ws.send_json({"type": "ping"})
                print("  >> {\"type\":\"ping\"}")
                msg = ws.recv_json(min(3.0, args.timeout))
                if msg is not None:
                    print(f"  << {json.dumps(msg, separators=(',', ':'))}")
            except Exception as exc:  # noqa: BLE001
                print(f"[ws] ping/pong note: {exc}")

        effort = args.effort
        system_payload = {
            "type": "system",
            "session_id": session_id,
            "messages": [{"role": "system", "content": args.system}],
            "reasoning_effort": effort,
        }
        if effort == "none":
            system_payload["enable_thinking"] = False
        print(f"  >> {json.dumps(system_payload, separators=(',', ':'))}")
        ws.send_json(system_payload)
        sys_ack, _ = recv_until(ws, "prefill_ack", args.timeout, "system prefill_ack")
        print(
            "[ws] system ack: "
            f"stage={sys_ack.get('stage')} session_id={sys_ack.get('session_id')} "
            f"total_tokens={sys_ack.get('total_tokens')} reused_tokens={sys_ack.get('reused_tokens')} "
            f"prefilled_tokens={sys_ack.get('prefilled_tokens')} prefill_ms={sys_ack.get('prefill_ms')} "
            f"restore_ms={sys_ack.get('restore_ms')} cached_snapshot={sys_ack.get('cached_snapshot')}"
        )

        draft_payload = {
            "type": "draft",
            "session_id": session_id,
            "text": args.draft,
            "min_delta_tokens": 4,
        }
        print(f"  >> {json.dumps(draft_payload, separators=(',', ':'))}")
        ws.send_json(draft_payload)
        draft_ack, _ = recv_until(ws, "prefill_ack", args.timeout, "draft prefill_ack")
        print(
            "[ws] draft ack: "
            f"stage={draft_ack.get('stage')} session_id={draft_ack.get('session_id')} "
            f"total_tokens={draft_ack.get('total_tokens')} reused_tokens={draft_ack.get('reused_tokens')} "
            f"prefilled_tokens={draft_ack.get('prefilled_tokens')} prefill_ms={draft_ack.get('prefill_ms')} "
            f"restore_ms={draft_ack.get('restore_ms')} cached_snapshot={draft_ack.get('cached_snapshot')}"
        )

        if not args.skip_reset:
            ws.send_json({"type": "reset", "session_id": session_id})
            print(f"  >> {{\"type\":\"reset\",\"session_id\":\"{session_id}\"}}")

        print(
            f"WS_PREFILL_OK url={args.ws_url} session_id={session_id} "
            f"system_ack_stage={sys_ack.get('stage')} system_total_tokens={sys_ack.get('total_tokens')} "
            f"draft_ack_stage={draft_ack.get('stage')} draft_total_tokens={draft_ack.get('total_tokens')} "
            f"draft_reused_tokens={draft_ack.get('reused_tokens')} draft_prefilled_tokens={draft_ack.get('prefilled_tokens')} "
            f"draft_prefill_ms={draft_ack.get('prefill_ms')}"
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"WS_PROBE_FAIL: {exc}", file=sys.stderr)
        return 3
    finally:
        ws.close()


def chat_request(url: str, payload: dict, timeout: float):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            elapsed = time.monotonic() - t0
            headers = {k.lower(): v for k, v in resp.headers.items()}
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        elapsed = time.monotonic() - t0
        headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        status = exc.code
    return status, headers, raw, elapsed


def probe_chat(args, base_http: str):
    url = base_http.rstrip("/") + "/v1/chat/completions"
    chat_system = args.chat_system if args.chat_system is not None else args.system
    messages = [
        {"role": "system", "content": chat_system},
        {"role": "user", "content": args.chat_user},
    ]
    payload = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "stream": False,
        "reasoning_effort": args.effort,
    }
    if args.effort == "none":
        payload["enable_thinking"] = False
    print(f"[chat] POST {url} model={args.model} max_tokens={args.max_tokens} reasoning_effort={args.effort}")
    results = []
    for attempt in (1, 2):
        status, headers, raw, elapsed = chat_request(url, payload, args.chat_timeout)
        telemetry = {k: v for k, v in headers.items() if k.startswith("x-perence-")}
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = None
        usage = body.get("usage") if isinstance(body, dict) else None
        cached = None
        if isinstance(usage, dict):
            ptd = usage.get("prompt_tokens_details")
            if isinstance(ptd, dict):
                cached = ptd.get("cached_tokens")
        header_cached = telemetry.get("x-perence-cached-tokens")
        if header_cached is not None:
            try:
                header_cached_num = int(header_cached)
            except ValueError:
                header_cached_num = None
        else:
            header_cached_num = None
        choice = None
        if isinstance(body, dict) and body.get("choices"):
            choice = body["choices"][0]
        msg = (choice or {}).get("message") or {}
        content = msg.get("content")
        reasoning = msg.get("reasoning_content")
        finish = (choice or {}).get("finish_reason")
        print(
            f"[chat] attempt {attempt}: status={status} wall_s={elapsed:.3f} "
            f"telemetry={json.dumps(telemetry, sort_keys=True)} usage={json.dumps(usage)} finish={finish}"
        )
        if isinstance(content, str):
            print(f"[chat] attempt {attempt}: content={content[:200]!r}")
        if isinstance(reasoning, str):
            print(f"[chat] attempt {attempt}: reasoning_content={reasoning[:200]!r}")
        if status != 200:
            preview = raw[:500].decode("utf-8", errors="replace")
            print(f"[chat] attempt {attempt}: non-200 body={preview!r}", file=sys.stderr)
        results.append(
            {
                "status": status,
                "elapsed": elapsed,
                "cached": cached,
                "header_cached": header_cached_num,
                "telemetry": telemetry,
                "usage": usage,
            }
        )
    first, second = results
    eff_cached = second["header_cached"] if second["header_cached"] is not None else second["cached"]
    eff_cached = eff_cached if eff_cached is not None else 0
    improved = second["elapsed"] <= first["elapsed"] + 0.05
    ok = second["status"] == 200 and eff_cached > 0
    print(
        f"CHAT_TELEMETRY url={url} first_wall_s={first['elapsed']:.3f} second_wall_s={second['elapsed']:.3f} "
        f"second_cached_tokens={eff_cached} latency_improved={improved} "
        f"header_cached={second['header_cached']} usage_cached={second['cached']} "
        f"telemetry_headers={json.dumps(second['telemetry'], sort_keys=True)}"
    )
    if ok:
        print("CHAT_TELEMETRY_OK")
        return 0
    print("CHAT_TELEMETRY_MISSING: second chat request did not report cached tokens > 0", file=sys.stderr)
    return 4 if args.require_cached else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Probe Perence WS prefill protocol and chat telemetry")
    ap.add_argument("--base-url", default="http://127.0.0.1:18605", help="HTTP base URL (used for ws URL + chat)")
    ap.add_argument("--ws-url", default=None, help="override WS URL (default derives <ws>/v1/ws/prefill)")
    ap.add_argument("--model", default="NemoChonk-Nano-95B-A7B-NVFP4")
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--system", default="You are a helpful assistant.")
    ap.add_argument("--draft", default="Explain how a B-tree page split keeps lookups balanced in one sentence.")
    ap.add_argument("--effort", default="low", choices=["none", "low", "medium", "high", "max", "xhigh"])
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--no-wait-ready", action="store_true", help="do not require initial ready frame")
    ap.add_argument("--skip-ping", action="store_true")
    ap.add_argument("--skip-reset", action="store_true")
    ap.add_argument("--ws-only", action="store_true", help="skip chat probe")
    ap.add_argument("--chat", action="store_true", help="also run two chat completions to check cached tokens")
    ap.add_argument("--chat-only", action="store_true", help="skip WS probe, only chat probe")
    ap.add_argument("--chat-system", default=None, help="system prompt for chat probe (default: same as --system)")
    ap.add_argument("--chat-user", default="Reply with hi.")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--chat-timeout", type=float, default=60.0)
    ap.add_argument("--require-cached", action="store_true", help="exit 4 if second chat request lacks cached tokens")
    args = ap.parse_args()

    base_http = args.base_url.rstrip("/")
    if args.ws_url is None:
        u = urllib.parse.urlparse(base_http)
        ws_scheme = "wss" if u.scheme == "https" else "ws"
        prefix = u.path.rstrip("/")
        ws_path = f"{prefix}/ws/prefill" if prefix.endswith("/v1") else "/v1/ws/prefill"
        args.ws_url = f"{ws_scheme}://{u.netloc}{ws_path}"

    rc = 0
    if not args.chat_only:
        rc = probe_ws(args, base_http)
        if rc != 0 and not args.chat and not args.require_cached:
            return rc
    if args.chat or args.chat_only:
        chat_rc = probe_chat(args, base_http)
        if chat_rc != 0:
            return chat_rc
        if rc != 0 and args.chat_only:
            return rc
        if rc != 0 and args.require_cached:
            return rc
    return rc


if __name__ == "__main__":
    sys.exit(main())
