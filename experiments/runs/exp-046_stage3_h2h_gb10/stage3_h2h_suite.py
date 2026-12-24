#!/usr/bin/env python3
"""Identical Stage 3 head-to-head OpenAI-compatible benchmark client.

Runs >=3 repeats per point and reports median + min..max spread across:
  1. TTFT ladder (128, 1024, 4096, 16384 prompt tokens)
  2. Single-stream decode (256 tok, T=0.2 and T=0.0)
  3. Concurrency ladder (C=1, 4, 8, 16, 32 x 128 tok prose)
  4. Mixed (1 short decode + 1x 4K prefill) and bursty staggered traffic (16 reqs)
  5. Long multi-turn chat (4 turns growing ~2.5K -> ~4.5K tok)
  6. Strict JSON Schema (C=1, C=8) and OpenAI Tool Calls (C=1, C=8)
  7. Cancellations (mid-prefill 8K cancel + mid-decode cancel)
  8. WebSocket /v1/realtime probe (plus HTTP/SSE baseline)
  9. 3-minute sustained mixed C=4..8 soak test (3x 60s windows)
"""

import base64
import concurrent.futures
import hashlib
import http.client
import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def median_spread(vals):
    if not vals:
        return {"median": 0.0, "min": 0.0, "max": 0.0, "values": []}
    s = sorted(vals)
    return {
        "median": round(statistics.median(s), 2),
        "min": round(s[0], 2),
        "max": round(s[-1], 2),
        "values": [round(v, 2) for v in vals],
    }


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]


def post_json(base_url, payload, timeout=240):
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return data, (time.perf_counter() - t0) * 1000.0


def post_sse(base_url, payload, timeout=240):
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms = None
    last_t = None
    itls = []
    chunks = 0
    usage = None
    content_parts = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            has_tc = bool(delta.get("tool_calls"))
            if txt or has_tc:
                now = time.perf_counter()
                if ttft_ms is None:
                    ttft_ms = (now - t0) * 1000.0
                else:
                    itls.append((now - last_t) * 1000.0)
                last_t = now
                chunks += 1
                if delta.get("content"):
                    content_parts.append(delta["content"])
    wall_ms = (time.perf_counter() - t0) * 1000.0
    comp_toks = (usage or {}).get("completion_tokens", chunks)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    cached_toks = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    decode_s = max((wall_ms - (ttft_ms or wall_ms)) / 1000.0, 1e-4)
    return {
        "ttft_ms": ttft_ms if ttft_ms is not None else wall_ms,
        "wall_ms": wall_ms,
        "itls": itls,
        "chunks": chunks,
        "completion_tokens": comp_toks,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "decode_tps": comp_toks / decode_s if comp_toks > 0 else 0.0,
        "e2e_tps": comp_toks / max(wall_ms / 1000.0, 1e-4),
        "content": "".join(content_parts),
    }


CORPUS = None


def prompt(tag, default):
    return default if CORPUS is None else CORPUS[tag]


def make_text_approx_tokens(target_tokens, tag):
    if CORPUS is not None:
        return CORPUS[tag]
    # ~16 tokens per sentence
    n = max(1, target_tokens // 16)
    return " ".join(
        f"[{tag}] Clause {i}: system node {1000 + i} verified latency budget and checksum status OK."
        for i in range(n)
    )


def gpu_snapshot():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,clocks.current.sm,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {"temp_c": float(parts[0]), "sm_mhz": float(parts[1]), "power_w": float(parts[2])}
    except Exception:
        return {}


def probe_websocket(base_url, model):
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    key = base64.b64encode(os.urandom(16)).decode()
    req = (
        f"GET /v1/realtime?model={model} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Upgrade: websocket\r\n"
        f"Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        f"Sec-WebSocket-Version: 13\r\n"
        f"Sec-WebSocket-Protocol: perence.realtime.v1\r\n\r\n"
    )
    t0 = time.perf_counter()
    s = socket.create_connection((host, port), timeout=10)
    try:
        s.sendall(req.encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = s.recv(4096)
            if not chunk:
                break
            resp += chunk
        hs_ms = (time.perf_counter() - t0) * 1000.0
        status_line = resp.split(b"\r\n", 1)[0].decode("utf-8", errors="replace")
        upgraded = "101" in status_line
        return {"upgraded": upgraded, "status_line": status_line, "handshake_ms": round(hs_ms, 2)}
    finally:
        s.close()


def cancel_request_after_ms(base_url, payload, abort_ms):
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    body = json.dumps(payload).encode()
    conn = http.client.HTTPConnection(host, port, timeout=60)
    t0 = time.perf_counter()
    conn.putrequest("POST", "/v1/chat/completions")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(len(body)))
    conn.endheaders()
    conn.send(body)
    time.sleep(abort_ms / 1000.0)
    conn.close()
    return (time.perf_counter() - t0) * 1000.0


def main():
    global CORPUS
    if len(sys.argv) > 6:
        with open(sys.argv[6], "rb") as f:
            source = f.read()
        CORPUS = json.loads(source)
        if not isinstance(CORPUS, dict) or not all(isinstance(v, str) and v.strip() for v in CORPUS.values()):
            raise ValueError("invalid Stage 3 prompts")
    base_url = sys.argv[1].rstrip("/")
    model = sys.argv[2]
    label = sys.argv[3]
    out_path = sys.argv[4]
    soak_secs = int(sys.argv[5]) if len(sys.argv) > 5 else 180

    print(f"=== Stage 3 H2H Suite: {label} ({base_url}, model={model}) ===", flush=True)
    # Warmup
    post_json(
        base_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )

    out = {"label": label, "base_url": base_url, "model": model, "gpu_start": gpu_snapshot()}

    if CORPUS is not None:
        out["prompt_source_sha256"] = hashlib.sha256(source).hexdigest()

    # 1. TTFT ladder (128, 1024, 4096, 16384 tokens x 3 repeats, unique tag per rep to avoid prefix cache)
    print("--- [1/9] TTFT Ladder (128, 1024, 4096, 16384 tok x 3 reps) ---", flush=True)
    ttft_res = {}
    for depth in (128, 1024, 4096, 16384):
        vals = []
        ptoks = []
        for rep in range(3):
            tag = f"ttft-{depth}-r{rep}"
            if CORPUS is None:
                tag += f"-{int(time.time()*1000)%100000}"
            txt = make_text_approx_tokens(depth, tag)
            r = post_sse(
                base_url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": txt + "\nReply with OK."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                },
            )
            vals.append(r["ttft_ms"])
            ptoks.append(r["prompt_tokens"])
        ttft_res[str(depth)] = {**median_spread(vals), "prompt_tokens": ptoks}
        print(f"  TTFT ~{depth:5d} tok (actual {ptoks}): median={ttft_res[str(depth)]['median']:7.1f} ms [{ttft_res[str(depth)]['min']}..{ttft_res[str(depth)]['max']}]", flush=True)
    out["ttft_ladder_ms"] = ttft_res

    # 2. Single-stream decode (256 tok, T=0.2 and T=0.0 x 3 reps)
    print("--- [2/9] Single-Stream Decode (256 tok x 3 reps) ---", flush=True)
    ss_prompts = [
        "Explain in detail how B-tree page splits preserve balanced lookup latency on NVMe SSDs.",
        "Explain how TCP BBR estimates bottleneck bandwidth and round-trip propagation time.",
        "Describe how modern GPUs hide LPDDR5X memory latency using warp scheduling and register files.",
    ]
    ss_res = {}
    for temp_label, temp in (("t02", 0.2), ("t00", 0.0)):
        e2e_vals, dec_vals, itl_p50s, itl_p95s, ttfts = [], [], [], [], []
        for rep in range(3):
            r = post_sse(
                base_url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"[ss-{temp_label}-{rep}] " + ss_prompts[rep]}],
                    "max_tokens": 256,
                    "temperature": temp,
                    "seed": 42 + rep,
                    "reasoning_effort": "none",
                },
            )
            e2e_vals.append(r["e2e_tps"])
            dec_vals.append(r["decode_tps"])
            ttfts.append(r["ttft_ms"])
            itl_p50s.append(pct(r["itls"], 0.50))
            itl_p95s.append(pct(r["itls"], 0.95))
        ss_res[temp_label] = {
            "e2e_tps": median_spread(e2e_vals),
            "decode_tps": median_spread(dec_vals),
            "ttft_ms": median_spread(ttfts),
            "itl_p50_ms": median_spread(itl_p50s),
            "itl_p95_ms": median_spread(itl_p95s),
        }
        print(f"  Single ({temp_label}): dec={ss_res[temp_label]['decode_tps']['median']:.1f} tok/s [{ss_res[temp_label]['decode_tps']['min']}..{ss_res[temp_label]['decode_tps']['max']}] | e2e={ss_res[temp_label]['e2e_tps']['median']:.1f} | ITL p50={ss_res[temp_label]['itl_p50_ms']['median']:.1f}ms p95={ss_res[temp_label]['itl_p95_ms']['median']:.1f}ms", flush=True)
    out["single_stream_256"] = ss_res

    # 3. Concurrency ladder C=1, 4, 8, 16, 32 x 3 reps (128 tok SSE)
    print("--- [3/9] Concurrency Ladder C=1, 4, 8, 16, 32 (128 tok x 3 reps) ---", flush=True)
    base_prompts = [
        "Explain how B-trees keep database lookups fast even on large disks.",
        "Compare TCP congestion control algorithms CUBIC and BBR in practical deployments.",
        "Explain why virtual memory paging prevents external fragmentation.",
        "Describe how modern GPUs hide memory latency with warp scheduling.",
        "Explain the difference between optimistic and pessimistic concurrency control.",
        "How does Raft achieve consensus when network partitions occur?",
        "Describe how write-ahead logging ensures crash recovery in storage engines.",
        "Explain how CPU branch predictors work and why mispredictions hurt.",
    ]
    ladder_res = {}
    for c in (1, 4, 8, 16, 32):
        agg_vals, ttft_p50s, ttft_p95s, itl_p50s, itl_p95s = [], [], [], [], []
        for rep in range(3):
            reqs = [
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt(f"lad-c{c}-r{rep}-i{i}", f"[lad-c{c}-r{rep}-i{i}] " + base_prompts[i % 8])}],
                    "max_tokens": 128,
                    "temperature": 0.2,
                    "seed": 2000 + rep * 100 + i,
                    "reasoning_effort": "none",
                }
                for i in range(c)
            ]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                rs = list(ex.map(lambda p: post_sse(base_url, p), reqs))
            wall_s = time.perf_counter() - t0
            toks = sum(r["completion_tokens"] for r in rs)
            agg_vals.append(toks / wall_s)
            ttft_p50s.append(pct([r["ttft_ms"] for r in rs], 0.50))
            ttft_p95s.append(pct([r["ttft_ms"] for r in rs], 0.95))
            all_itls = [x for r in rs for x in r["itls"]]
            itl_p50s.append(pct(all_itls, 0.50))
            itl_p95s.append(pct(all_itls, 0.95))
        ladder_res[str(c)] = {
            "agg_tps": median_spread(agg_vals),
            "per_req_tps": round(statistics.median(agg_vals) / c, 2),
            "ttft_p50_ms": median_spread(ttft_p50s),
            "ttft_p95_ms": median_spread(ttft_p95s),
            "itl_p50_ms": median_spread(itl_p50s),
            "itl_p95_ms": median_spread(itl_p95s),
            "gpu": gpu_snapshot(),
        }
        lr = ladder_res[str(c)]
        print(f"  C={c:2d}: agg={lr['agg_tps']['median']:6.1f} tok/s [{lr['agg_tps']['min']}..{lr['agg_tps']['max']}] ({lr['per_req_tps']:5.1f}/req) | TTFT p50/p95={lr['ttft_p50_ms']['median']:.0f}/{lr['ttft_p95_ms']['median']:.0f}ms | ITL p50/p95={lr['itl_p50_ms']['median']:.1f}/{lr['itl_p95_ms']['median']:.1f}ms | {lr['gpu']}", flush=True)
    out["concurrency_ladder"] = ladder_res

    # 4. Mixed (1 short decode + 1x 4K prefill) & Bursty staggered traffic x 3 reps
    print("--- [4/9] Mixed (Short + 4K Prefill) & Bursty Traffic (x 3 reps) ---", flush=True)
    mix_p50s, mix_p95s, mix_maxs, mix_lttfts = [], [], [], []
    for rep in range(3):
        long_txt = make_text_approx_tokens(4096, f"mix4k-r{rep}")
        def run_short():
            return post_sse(base_url, {
                "model": model, "temperature": 0.0, "seed": 42 + rep, "max_tokens": 220, "reasoning_effort": "none",
                "messages": [{"role": "user", "content": prompt(f"mix-s-{rep}", f"[mix-s-{rep}] Write a 200-word technical explanation of how SSD page caches interact with unified memory.")}],
            })
        def run_long():
            time.sleep(0.35)
            return post_sse(base_url, {
                "model": model, "temperature": 0.0, "seed": 42 + rep, "max_tokens": 32, "reasoning_effort": "none",
                "messages": [{"role": "user", "content": long_txt + "\nSummarize the final node number in one sentence."}],
            })
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fs = ex.submit(run_short)
            fl = ex.submit(run_long)
            rs = fs.result()
            rl = fl.result()
        mix_p50s.append(pct(rs["itls"], 0.50))
        mix_p95s.append(pct(rs["itls"], 0.95))
        mix_maxs.append(max(rs["itls"]) if rs["itls"] else 0.0)
        mix_lttfts.append(rl["ttft_ms"])
    out["mixed_short_plus_4k"] = {
        "short_itl_p50_ms": median_spread(mix_p50s),
        "short_itl_p95_ms": median_spread(mix_p95s),
        "short_itl_max_ms": median_spread(mix_maxs),
        "long_ttft_ms": median_spread(mix_lttfts),
    }
    print(f"  Mixed short+4K: ITL p50={out['mixed_short_plus_4k']['short_itl_p50_ms']['median']:.1f} p95={out['mixed_short_plus_4k']['short_itl_p95_ms']['median']:.1f} max={out['mixed_short_plus_4k']['short_itl_max_ms']['median']:.1f}ms | long TTFT={out['mixed_short_plus_4k']['long_ttft_ms']['median']:.0f}ms", flush=True)

    burst_tps, burst_ttft95, burst_itl95 = [], [], []
    for rep in range(3):
        jobs = []
        # Wave 1 (t=0): 4 short + 2 medium (1K); Wave 2 (t=0.4s): 4 short + 2 long (3K); Wave 3 (t=0.9s): 4 short
        for i in range(4):
            jobs.append((0.0, {"model": model, "max_tokens": 96, "temperature": 0.2, "seed": 300+rep*50+i, "reasoning_effort": "none", "messages": [{"role": "user", "content": prompt(f"b1s-{rep}-{i}", f"[b1s-{rep}-{i}] " + base_prompts[i])}]}))
        for i in range(2):
            jobs.append((0.0, {"model": model, "max_tokens": 96, "temperature": 0.2, "seed": 310+rep*50+i, "reasoning_effort": "none", "messages": [{"role": "user", "content": make_text_approx_tokens(1024, f"b1m-{rep}-{i}") + "\nSummarize in 3 sentences."}]}))
        for i in range(4):
            jobs.append((0.4, {"model": model, "max_tokens": 96, "temperature": 0.2, "seed": 320+rep*50+i, "reasoning_effort": "none", "messages": [{"role": "user", "content": prompt(f"b2s-{rep}-{i}", f"[b2s-{rep}-{i}] " + base_prompts[i+4])}]}))
        for i in range(2):
            jobs.append((0.4, {"model": model, "max_tokens": 64, "temperature": 0.2, "seed": 330+rep*50+i, "reasoning_effort": "none", "messages": [{"role": "user", "content": make_text_approx_tokens(3072, f"b2l-{rep}-{i}") + "\nList the final 3 clause numbers."}]}))
        for i in range(4):
            jobs.append((0.9, {"model": model, "max_tokens": 96, "temperature": 0.2, "seed": 340+rep*50+i, "reasoning_effort": "none", "messages": [{"role": "user", "content": prompt(f"b3s-{rep}-{i}", f"[b3s-{rep}-{i}] " + base_prompts[i])}]}))
        def run_delayed(item):
            delay, p = item
            if delay > 0:
                time.sleep(delay)
            return post_sse(base_url, p)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            rs = list(ex.map(run_delayed, jobs))
        wall_s = time.perf_counter() - t0
        burst_tps.append(sum(r["completion_tokens"] for r in rs) / wall_s)
        burst_ttft95.append(pct([r["ttft_ms"] for r in rs], 0.95))
        burst_itl95.append(pct([x for r in rs for x in r["itls"]], 0.95))
    out["bursty_16req"] = {
        "agg_tps": median_spread(burst_tps),
        "ttft_p95_ms": median_spread(burst_ttft95),
        "itl_p95_ms": median_spread(burst_itl95),
    }
    print(f"  Bursty 16-req: agg={out['bursty_16req']['agg_tps']['median']:.1f} tok/s | TTFT p95={out['bursty_16req']['ttft_p95_ms']['median']:.0f}ms | ITL p95={out['bursty_16req']['itl_p95_ms']['median']:.1f}ms", flush=True)

    # 5. Long multi-turn chat (4 turns x 3 reps)
    print("--- [5/9] Long Multi-Turn Chat (4 turns x 3 reps) ---", flush=True)
    mt_turns = {str(t): {"ttft_ms": [], "decode_tps": [], "cached": []} for t in range(1, 5)}
    for rep in range(3):
        sys_msg = "You are a senior systems engineer. Answer concisely with exact clause numbers."
        doc = make_text_approx_tokens(2400, f"mt-doc-r{rep}")
        msgs = [{"role": "system", "content": sys_msg}]
        qs = [
            doc + "\nSummarize the verification rule for clause 5 and clause 10 in 3 sentences.",
            "Now compare clause 20 and clause 40 and cite their node numbers in 3 sentences.",
            "Now list the node numbers for clauses 60, 70, and 80 in a short bulleted list.",
            "Finally, write a 4-sentence executive summary referencing clauses 5, 40, and 80.",
        ]
        for ti, q in enumerate(qs, start=1):
            msgs.append({"role": "user", "content": q})
            r = post_sse(base_url, {
                "model": model, "messages": msgs, "max_tokens": 128, "temperature": 0.0, "seed": 42, "reasoning_effort": "none",
            })
            msgs.append({"role": "assistant", "content": r["content"] or "Summary recorded."})
            mt_turns[str(ti)]["ttft_ms"].append(r["ttft_ms"])
            mt_turns[str(ti)]["decode_tps"].append(r["decode_tps"])
            mt_turns[str(ti)]["cached"].append(r["cached_tokens"])
    out["multi_turn_4turns"] = {}
    for ti in range(1, 5):
        d = mt_turns[str(ti)]
        out["multi_turn_4turns"][f"turn_{ti}"] = {
            "ttft_ms": median_spread(d["ttft_ms"]),
            "decode_tps": median_spread(d["decode_tps"]),
            "cached_tokens": median_spread(d["cached"]),
        }
        o = out["multi_turn_4turns"][f"turn_{ti}"]
        print(f"  Turn {ti}: TTFT={o['ttft_ms']['median']:6.1f}ms [{o['ttft_ms']['min']}..{o['ttft_ms']['max']}] | dec={o['decode_tps']['median']:5.1f} tok/s | cached={o['cached_tokens']['median']:.0f}", flush=True)

    # 6. Strict JSON Schema (C=1, C=8 x 3 reps) & Tool Calls (C=1, C=8 x 3 reps)
    print("--- [6/9] Strict JSON Schema & Tool Calls (C=1, C=8 x 3 reps) ---", flush=True)
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "order_audit",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
                    "total_cents": {"type": "integer"},
                    "summary": {"type": "string"},
                },
                "required": ["order_id", "risk_level", "total_cents", "summary"],
                "additionalProperties": False,
            },
        },
    }
    json_res = {}
    for c in (1, 8):
        tps_vals, valid_cnt, total_cnt = [], 0, 0
        for rep in range(3):
            reqs = [{
                "model": model, "temperature": 0.2, "seed": 6000 + rep * 100 + i,
                "max_tokens": 384, "reasoning_effort": "low", "response_format": schema,
                "messages": [{"role": "user", "content": prompt(f"audit-{c}-{rep}-{i}", f"Audit order ORD-{6000+rep*100+i} for ${100+i*17}.50 from verified buyer #{i}.")}],
            } for i in range(c)]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                rs = list(ex.map(lambda p: post_json(base_url, p)[0], reqs))
            wall_s = time.perf_counter() - t0
            toks = sum(r["usage"]["completion_tokens"] for r in rs)
            tps_vals.append(toks / wall_s)
            for r in rs:
                total_cnt += 1
                try:
                    parsed = json.loads(r["choices"][0]["message"].get("content") or "")
                    if all(k in parsed for k in ("order_id", "risk_level", "total_cents", "summary")):
                        valid_cnt += 1
                except Exception:
                    pass
        json_res[f"c{c}"] = {"agg_tps": median_spread(tps_vals), "valid": f"{valid_cnt}/{total_cnt}"}
        print(f"  Strict JSON C={c}: median={json_res[f'c{c}']['agg_tps']['median']:.1f} tok/s [{json_res[f'c{c}']['agg_tps']['min']}..{json_res[f'c{c}']['agg_tps']['max']}] valid={valid_cnt}/{total_cnt}", flush=True)
    out["strict_json"] = json_res

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_order",
                "description": "Look up an order record by order ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "issue_refund",
                "description": "Issue a refund in cents for an order ID with a reason.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "amount_cents": {"type": "integer"},
                        "reason": {"type": "string"},
                    },
                    "required": ["order_id", "amount_cents", "reason"],
                },
            },
        },
    ]
    tc_res = {}
    for c in (1, 8):
        tps_vals, valid_cnt, total_cnt = [], 0, 0
        for rep in range(3):
            reqs = [{
                "model": model, "temperature": 0.0, "seed": 7000 + rep * 100 + i,
                "max_tokens": 256, "reasoning_effort": "low", "tools": tools,
                "messages": [{"role": "user", "content": prompt(f"refund-{c}-{rep}-{i}", f"Please issue a $45.00 refund (4500 cents) for order ORD-{7000+rep*100+i} due to damaged packaging.")}],
            } for i in range(c)]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                rs = list(ex.map(lambda p: post_json(base_url, p)[0], reqs))
            wall_s = time.perf_counter() - t0
            toks = sum(r["usage"]["completion_tokens"] for r in rs)
            tps_vals.append(toks / wall_s)
            for r in rs:
                total_cnt += 1
                tcs = r["choices"][0]["message"].get("tool_calls") or []
                if tcs and tcs[0].get("function", {}).get("name") in ("issue_refund", "lookup_order"):
                    try:
                        args = json.loads(tcs[0]["function"]["arguments"])
                        if isinstance(args, dict) and "order_id" in args:
                            valid_cnt += 1
                    except Exception:
                        pass
        tc_res[f"c{c}"] = {"agg_tps": median_spread(tps_vals), "valid": f"{valid_cnt}/{total_cnt}"}
        print(f"  Tool Calls  C={c}: median={tc_res[f'c{c}']['agg_tps']['median']:.1f} tok/s [{tc_res[f'c{c}']['agg_tps']['min']}..{tc_res[f'c{c}']['agg_tps']['max']}] valid={valid_cnt}/{total_cnt}", flush=True)
    out["tool_calls"] = tc_res

    # 7. Cancellations (mid-prefill 8K + mid-decode x 3 reps)
    print("--- [7/9] Cancellations (Mid-Prefill 8K & Mid-Decode x 3 reps) ---", flush=True)
    pf_rec_ms, dec_rec_ms = [], []
    for rep in range(3):
        big = make_text_approx_tokens(8192, f"cancel-pf-{rep}")
        cancel_request_after_ms(base_url, {
            "model": model, "stream": True, "max_tokens": 64, "temperature": 0.0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": big + "\nSummarize."}],
        }, abort_ms=150)
        probe = post_sse(base_url, {
            "model": model, "max_tokens": 16, "temperature": 0.0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": prompt(f"post-cancel-pf-{rep}", f"[post-cancel-pf-{rep}] Reply with OK.")}],
        })
        pf_rec_ms.append(probe["ttft_ms"])

        # Mid-decode cancel after 10 chunks
        parsed = urllib.parse.urlparse(base_url)
        conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 80, timeout=60)
        body = json.dumps({
            "model": model, "stream": True, "max_tokens": 256, "temperature": 0.0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": prompt(f"cancel-dec-{rep}", f"[cancel-dec-{rep}] Write a long essay on distributed consensus algorithms.")}],
        }).encode()
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        seen = 0
        for line in resp:
            if line.startswith(b"data: "):
                seen += 1
                if seen >= 10:
                    break
        conn.close()
        probe2 = post_sse(base_url, {
            "model": model, "max_tokens": 16, "temperature": 0.0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": prompt(f"post-cancel-dec-{rep}", f"[post-cancel-dec-{rep}] Reply with OK.")}],
        })
        dec_rec_ms.append(probe2["ttft_ms"])
    out["cancellations"] = {
        "post_prefill_cancel_probe_ttft_ms": median_spread(pf_rec_ms),
        "post_decode_cancel_probe_ttft_ms": median_spread(dec_rec_ms),
    }
    print(f"  Cancel recovery TTFT: post-8K-prefill={out['cancellations']['post_prefill_cancel_probe_ttft_ms']['median']:.1f}ms | post-decode={out['cancellations']['post_decode_cancel_probe_ttft_ms']['median']:.1f}ms", flush=True)

    # 8. WebSocket /v1/realtime probe (x 3 reps)
    print("--- [8/9] WebSocket /v1/realtime Probe (x 3 reps) ---", flush=True)
    ws_reps = [probe_websocket(base_url, model) for _ in range(3)]
    out["websocket_probe"] = {
        "supported": all(r["upgraded"] for r in ws_reps),
        "status_lines": [r["status_line"] for r in ws_reps],
        "handshake_ms": median_spread([r["handshake_ms"] for r in ws_reps]),
    }
    print(f"  WS /v1/realtime: supported={out['websocket_probe']['supported']} status={ws_reps[0]['status_line']} hs={out['websocket_probe']['handshake_ms']['median']:.2f}ms", flush=True)

    # 9. Sustained Soak (soak_secs split into 3 equal windows, C=4 mixed traffic)
    print(f"--- [9/9] Sustained Soak ({soak_secs}s, C=4 continuous) ---", flush=True)
    soak_t0 = time.perf_counter()
    soak_end = soak_t0 + soak_secs
    win_len = soak_secs / 3.0
    win_toks = [0, 0, 0]
    win_reqs = [0, 0, 0]
    win_errs = [0, 0, 0]
    soak_ttfts, soak_itls = [], []
    counter = 0

    def soak_worker(wid):
        nonlocal counter
        local_idx = 0
        while time.perf_counter() < soak_end:
            local_idx += 1
            p_txt = base_prompts[(wid + local_idx) % 8]
            if local_idx % 5:
                p_txt = prompt(f"soak-w{wid}-{local_idx}", p_txt)
            if local_idx % 5 == 0:
                p_txt = make_text_approx_tokens(1024, f"soak-w{wid}-{local_idx}") + "\nSummarize in 2 sentences."
            try:
                r = post_sse(base_url, {
                    "model": model, "max_tokens": 96, "temperature": 0.2, "seed": 9000 + wid * 1000 + local_idx,
                    "reasoning_effort": "none",
                    "messages": [{"role": "user", "content": f"[soak-w{wid}-{local_idx}] " + p_txt}],
                })
                elapsed = time.perf_counter() - soak_t0
                wi = min(2, int(elapsed / win_len))
                win_toks[wi] += r["completion_tokens"]
                win_reqs[wi] += 1
                soak_ttfts.append(r["ttft_ms"])
                soak_itls.extend(r["itls"])
            except Exception:
                elapsed = time.perf_counter() - soak_t0
                wi = min(2, int(elapsed / win_len))
                win_errs[wi] += 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(soak_worker, w) for w in range(4)]
        for f in futs:
            f.result()
    win_tps = [round(t / win_len, 1) for t in win_toks]
    out["soak"] = {
        "duration_s": soak_secs,
        "window_tps": win_tps,
        "window_reqs": win_reqs,
        "window_errs": win_errs,
        "total_reqs": sum(win_reqs),
        "total_errs": sum(win_errs),
        "ttft_p50_ms": round(pct(soak_ttfts, 0.50), 1),
        "ttft_p95_ms": round(pct(soak_ttfts, 0.95), 1),
        "itl_p50_ms": round(pct(soak_itls, 0.50), 1),
        "itl_p95_ms": round(pct(soak_itls, 0.95), 1),
        "gpu_end": gpu_snapshot(),
    }
    print(f"  Soak ({soak_secs}s): win_tps={win_tps} reqs={sum(win_reqs)} errs={sum(win_errs)} | TTFT p50/p95={out['soak']['ttft_p50_ms']}/{out['soak']['ttft_p95_ms']}ms | ITL p50/p95={out['soak']['itl_p50_ms']}/{out['soak']['itl_p95_ms']}ms | {out['soak']['gpu_end']}", flush=True)

    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}", flush=True)

    # Emit compact single-line summary for first-party `perence-hub bench` ingestion
    summary_metrics = extract_summary_metrics(out)
    if summary_metrics:
        print(f"PERENCE_METRICS_JSON:{json.dumps(summary_metrics)}", flush=True)


def extract_summary_metrics(out: dict) -> dict:
    summary_metrics = {}
    try:
        conc = out.get("concurrency_ladder", {})
        for c_key in ("1", "4", "8", "16", "32"):
            if c_key in conc and "agg_tps" in conc[c_key]:
                summary_metrics[f"c{c_key}_tps"] = conc[c_key]["agg_tps"]["median"]
        ttft = out.get("ttft_ladder_ms", {})
        if "16384" in ttft and "median" in ttft["16384"]:
            summary_metrics["ttft_16k_ms"] = ttft["16384"]["median"]
        if "4096" in ttft and "median" in ttft["4096"]:
            summary_metrics["ttft_4k_ms"] = ttft["4096"]["median"]
        single = out.get("single_stream_256", {})
        if "t00" in single and "e2e_tps" in single["t00"]:
            summary_metrics["single_t0_tps"] = single["t00"]["e2e_tps"]["median"]
        mixed = out.get("mixed_short_plus_4k", {})
        if "short_itl_max_ms" in mixed:
            summary_metrics["mixed_short_max_itl_ms"] = mixed["short_itl_max_ms"]["median"]
        if out.get("soak", {}).get("window_tps"):
            summary_metrics["soak_tps"] = round(statistics.median(out["soak"]["window_tps"]), 2)
    except Exception:
        pass
    return summary_metrics


if __name__ == "__main__":
    main()
