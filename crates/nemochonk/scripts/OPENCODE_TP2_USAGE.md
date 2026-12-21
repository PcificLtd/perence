# Perence TP2 in OpenCode

Provider `perence-tp2` points at the live Perence NemoChonk TP2 server:
`http://127.0.0.1:18605/v1` (through the local SSH tunnel on port 18605), model
`NemoChonk-Nano-95B-A7B-NVFP4`.

## Model and reasoning variants

Use the model id `perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4`. The model's
default body now sends `reasoning_effort=none` and `enable_thinking=false`, so
plain `opencode run` is fast and does not sit in long unbounded reasoning.
Deeper reasoning remains available through explicit `#variant` suffixes:

- `perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4` (default, `none`, fastest CLI path)
- `perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4#none` (explicit no-thinking fast path)
- `perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4#minimal` (low effort alias)
- `perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4#low` (short reasoning; can still run long on large tool prompts)
- `perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4#medium` (server maps to high effort)
- `perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4#high` (full reasoning; cap output for CLI smoke tests)
- `perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4#xhigh` (server maps to max effort)
- `perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4#max` (maximum reasoning effort)

The server supports `reasoning_effort` values `none|off`, `low|minimal`,
`medium|high`, `xhigh|max` (see `ReasoningEffort::parse`). The OpenCode default
global model stays unchanged (`opencode-go/deepseek-v4.1-flash`).

## Examples

```bash
# Fast default (reasoning_effort=none)
~/.opencode/bin/opencode run --standalone \
  -m perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4 "Reply with hi."

# Explicit fast variant
~/.opencode/bin/opencode run --standalone \
  -m perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4#none "Reply with hi."

# Deeper reasoning (keep a timeout; opencode does not cap output unless limited)
timeout 120 ~/.opencode/bin/opencode run --standalone \
  -m perence-tp2/NemoChonk-Nano-95B-A7B-NVFP4#high "Explain B-tree page splits."

# Capped direct streaming request with high effort
curl -sS -N http://127.0.0.1:18605/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"NemoChonk-Nano-95B-A7B-NVFP4",
       "messages":[{"role":"user","content":"Reply with hi."}],
       "max_tokens":64,"stream":true,"reasoning_effort":"high"}'
```

## WebSocket prefill and plugin log

The TUI plugin uses the WebSocket prefill path at
`ws://127.0.0.1:18605/v1/ws/prefill` (`perence-ws-prefill-v2`). The OpenCode
server plugin `perence-ws-prefill/index.js` hooks HTTP chat requests and logs
`captured_http_request` / `http_response_telemetry` (including
`x-perence-ttft-ms`, `x-perence-cached-tokens`, `x-perence-prefix-reused`,
`x-perence-state-restore-ms`) to `~/.cache/opencode/perence-ws-prefill.log`.
The shared `PerenceWsPrefillClient` logs `ws_open`, `ws_ready`, and
`prefill_ack` frames (`stage=system|draft`, `reused_tokens`, `prefilled_tokens`,
`cached_snapshot`) for the TUI/WS client path.

Validate the live tunnel and protocol from the repo:

```bash
cd crates/nemochonk/scripts
python3 ws_prefill_probe.py --base-url http://127.0.0.1:18605 \
  --model NemoChonk-Nano-95B-A7B-NVFP4 --chat --require-cached --max-tokens 16
```

## Notes and troubleshooting

- `opencode run` sends the full tool prompt (12 tools, ~8.8k cached prefix tokens
  after warmup). Even `#low` can generate very long reasoning on that prompt
  while the server remains healthy; that was the cause of earlier CLI timeouts,
  not a server crash. Use the default `none` or `#none` for fast CLI checks, or
  cap `max_tokens` in scripts.
- `/v1/ws/prefill` warm requests run at lowest priority in the scheduler and
  return `prefilled_tokens: 0` with `fallback: true` if live traffic is active;
  subsequent HTTP chat requests reuse the cached system snapshot (`cached_tokens > 0`).
- Live service and tunnel: `start_tp2_live.sh` / `stop_tp2_live.sh`; endpoint
  `http://127.0.0.1:18605/v1`, model `NemoChonk-Nano-95B-A7B-NVFP4`.
