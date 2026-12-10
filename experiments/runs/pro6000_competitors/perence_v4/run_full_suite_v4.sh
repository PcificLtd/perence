#!/usr/bin/env bash
set -euo pipefail

OUT=/workspace/results/perence_v4
MODEL=Qwen4-35B-A3B-NVFP4
URL=http://127.0.0.1:18600
mkdir -p "$OUT"
cd /workspace/perence

stop_server() {
  if [ -f "$OUT/server.pid" ]; then
    local pid
    pid=$(cat "$OUT/server.pid")
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 40); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.5
    done
    kill -9 "$pid" 2>/dev/null || true
    sleep 1
  fi
  pkill -9 -x perence-pro6000 2>/dev/null || true
}

stop_server
rm -rf "$OUT/pcific_run" "$OUT/pcific_report" "$OUT/scenario_run"

# Ensure live 0-MiB perence-probe points at the live V4 server log for PerenceUI
pkill -9 -x perence-probe 2>/dev/null || true
sleep 0.5
: > "$OUT/server.log"
nohup /tmp/perence-probe-target/release/perence-probe \
  --bind 127.0.0.1:7788 --node-id rtx-pro-6000 --hz 5 \
  --log-file "$OUT/server.log" </dev/null >/tmp/perence-probe.log 2>&1 &

echo "=== [1/6] Cold Boot (pre-packed q4bin, V4 Blackwell sm_120a Wide-SM Cubin + Chunk-64 GDN + Group-8 QSA + Cluster-4 Split-K + Small-N W4A4 + Pinned Staging + Bitonic Top-32) ==="
t0=$(date +%s.%N)
nohup ./target/release/perence-pro6000 \
  --host 127.0.0.1 --port 18600 --context-profile 1m \
  --model-dir /workspace/models/Qwen4-35B-A3B-NVFP4 \
  --cache-image /workspace/models/qwen4_pro6000.q4bin \
  --cubin /workspace/perence/target/qwen4_sm120a.cubin \
  --dflash2-dir /workspace/models/DFlash2 \
  --nvfp4-lm-head --swizzle-nvfp4-scales \
  </dev/null > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$OUT/server.pid"

for i in $(seq 1 600); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "SERVER EXITED DURING BOOT!"
    cat "$OUT/server.log"
    exit 1
  fi
  if curl -sf "$URL/v1/models" >/dev/null 2>&1; then
    t_models=$(date +%s.%N)
    break
  fi
  sleep 0.1
done

boot_hwm_kb=$(awk '/^VmHWM:/{print $2}' /proc/$SERVER_PID/status 2>/dev/null || echo 0)
boot_rss_kb=$(awk '/^VmRSS:/{print $2}' /proc/$SERVER_PID/status 2>/dev/null || echo 0)

warmup_json=$(curl -s "$URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with OK.\"}],\"max_tokens\":8,\"temperature\":0.0,\"reasoning_effort\":\"none\"}")
t_first_tok=$(date +%s.%N)

vram_line=$(nvidia-smi --query-gpu=memory.used,memory.free,memory.total,clocks.current.sm,power.draw --format=csv,noheader)
python3 - "$t0" "$t_models" "$t_first_tok" "$vram_line" "$warmup_json" "$boot_hwm_kb" "$boot_rss_kb" "$OUT/cold_boot.json" << "PY"
import json, sys
t0, tm, tf, vram, wjson, hwm_kb, rss_kb, outp = sys.argv[1:]
try:
    w = json.loads(wjson)
    reply = w["choices"][0]["message"]["content"]
except Exception:
    reply = wjson[:100]
doc = {
    "engine": "perence-pro6000-v4",
    "version": "v0.4.0",
    "models_ready_s": round(float(tm) - float(t0), 3),
    "first_token_warmup_s": round(float(tf) - float(t0), 3),
    "boot_vm_hwm_gib": round(int(hwm_kb) / (1024 * 1024), 3),
    "boot_vm_rss_gib": round(int(rss_kb) / (1024 * 1024), 3),
    "vram_after_boot": vram.strip(),
    "warmup_reply": reply,
}
with open(outp, "w") as f:
    json.dump(doc, f, indent=2)
print("Cold boot:", json.dumps(doc))
PY

{
  echo "=== Boot Log (first 60 lines) ==="
  head -n 60 "$OUT/server.log"
  echo "=== /health ==="
  curl -s "$URL/health"; echo ""
  echo "=== /v1/models ==="
  curl -s "$URL/v1/models"; echo ""
  echo "=== /debug/profile ==="
  curl -s "$URL/debug/profile"; echo ""
  echo "=== /debug/ecu ==="
  curl -s "$URL/debug/ecu"; echo ""
  echo "=== nvidia-smi ==="
  nvidia-smi
} > "$OUT/boot_diagnostics.txt"

# Start 1 Hz GPU + Host RAM monitor
python3 /workspace/bench/sys_monitor.py "$OUT/sys_monitor.json" "$SERVER_PID" </dev/null >/dev/null 2>&1 &
MON_PID=$!
echo "$MON_PID" > "$OUT/monitor.pid"
sleep 1

echo ""
echo "=== [2/6] Stage 3 H2H Suite (soak=180s) ==="
python3 /workspace/bench/stage3_h2h_suite.py "$URL" "$MODEL" perence-pro6000 "$OUT/stage3_h2h.json" 180 | tee "$OUT/stage3_h2h.txt"

echo ""
echo "=== [3/6] Mixed Stress + Power-Profiled C=16/C=32/C=64 ==="
python3 /workspace/bench/mixed_stress_and_c64.py "$URL" "$MODEL" "$OUT/mixed_stress.json" "$OUT/power_conc_c64.json" 16,32,64 | tee "$OUT/mixed_and_c64.txt"

echo ""
echo "=== [4/6] Long-Context 64K..1M Ladder with Live Needle Verification ==="
python3 /workspace/bench/long_context_1m.py "$URL" "$MODEL" perence-pro6000 "$OUT/long_context_1m.json" "$SERVER_PID" 65536,131072,262144,524288,1000000 | tee "$OUT/long_context_1m.txt"

echo ""
echo "=== [5/6] PCIFIC-Bench (quick, default-neutral, seed=20270419) ==="
/workspace/bench/pcific-bench/target/release/pcific-bench run \
  --base-url "$URL" \
  --model "$MODEL" \
  --engine-label perence-pro6000 \
  --profile quick \
  --lane default-neutral \
  --seed 20270419 \
  --out "$OUT/pcific_run" | tee "$OUT/pcific_bench.txt"

RUN_DIR=$(ls -d "$OUT"/pcific_run/*_perence-pro6000_* | head -n 1)
/workspace/bench/pcific-bench/target/release/pcific-bench report \
  --runs "$RUN_DIR" \
  --preregistration /workspace/bench/pcific-bench/preregistration.json \
  --out "$OUT/pcific_report"

echo ""
echo "=== [6/6] Scenario-Bench (spark-default, low, seed=20261207, 3 repeats, http) ==="
cd /workspace/bench/pcific-bench
/workspace/bench/pcific-bench/target/release/scenario-bench run \
  --base-url "$URL" \
  --model "$MODEL" \
  --profile spark-default \
  --reasoning-effort low \
  --seed 20261207 \
  --repeats 3 \
  --transport http \
  --out "$OUT/scenario_run" | tee "$OUT/scenario_bench.txt"

echo ""
echo "=== Stopping sys_monitor and perence-pro6000 cleanly ==="
kill -TERM "$MON_PID" 2>/dev/null || true
wait "$MON_PID" 2>/dev/null || true
stop_server
sleep 2
echo "=== Final VRAM Check ==="
nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv
echo "ALL BENCHMARKS COMPLETE!"
