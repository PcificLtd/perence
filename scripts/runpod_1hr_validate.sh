#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="dry-run"
GPU="pro6000"
OUT_DIR=""
PORT="${PORT:-8000}"
KV_DTYPE="${KV_DTYPE:-fp8}"
SKIP_BUILD=0
SPARK_HOST="${SPARK_HOST:-spark-1990}"
QWEN4_MODEL_DIR="${QWEN4_MODEL_DIR:-/workspace/models/Qwen4-35B-A3B-NVFP4}"
QWEN4_CACHE_IMAGE="${QWEN4_CACHE_IMAGE:-/workspace/models/Qwen4-35B-A3B-NVFP4/qwen4_35b_a3b_nvfp4.q4bin}"
QWEN4_DFLASH2_DIR="${QWEN4_DFLASH2_DIR:-}"
NCBIN="${NCBIN:-/workspace/models/nemochonk-nano-95b-a7b-nvfp4/nemochonk_nano_95b_nvfp4.ncbin}"
TEKKEN="${TEKKEN:-/workspace/models/nemochonk-nano-95b-a7b-nvfp4/tekken.json}"
MGBIN="${MGBIN:-/workspace/models/muse-glimmer-1.5-30b-nvfp4/muse_glimmer_30b_nvfp4.mgbin}"
MG_TOKENIZER="${MG_TOKENIZER:-/workspace/models/muse-glimmer-1.5-30b-nvfp4/tokenizer.json}"
SHM_PATH="${SHM_PATH:-/dev/shm/perence_telemetry.shm}"
SERVER_PID=""
MAX_TOTAL_BUDGET_SECS=3300

usage() {
  cat <<'EOF'
Usage: scripts/runpod_1hr_validate.sh [OPTIONS]

Options:
  --gpu <pro6000|5090|rtx5090>   Target Blackwell GPU profile (default: pro6000)
  --dry-run                      Print plan, budgets, commands, and SASS checks only (default)
  --execute                      Run builds, SASS audits, servers, and benchmarks on this GPU host
  --out-dir <DIR>                Output directory (default: ./runs/runpod_1hr_<gpu>)
  --port <PORT>                  Server listen port (default: 8000)
  --kv-dtype <fp8|bf16>          KV cache dtype policy; 4-bit is forbidden (default: fp8)
  --qwen4-model-dir <PATH>       Qwen4 checkpoint directory
  --qwen4-cache-image <PATH>     Qwen4 .q4bin image path
  --qwen4-dflash2-dir <PATH>     Optional DFlash2 drafter directory
  --ncbin <PATH>                 NemoChunk-Nano-PB6000 .ncbin path (pro6000)
  --tekken <PATH>                NemoChunk-Nano-PB6000 tekken.json path (pro6000)
  --mgbin <PATH>                 muse-glimmer-5090 .mgbin path (5090)
  --mg-tokenizer <PATH>          muse-glimmer-5090 tokenizer.json path (5090)
  --spark-host <HOST>            Reference GB10 host label for baseline notes (default: spark-1990)
  --skip-build                   Skip cargo release builds in --execute mode
  -h, --help                     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      GPU="$2"
      shift 2
      ;;
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --execute)
      MODE="execute"
      shift
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --kv-dtype)
      KV_DTYPE="$2"
      shift 2
      ;;
    --qwen4-model-dir)
      QWEN4_MODEL_DIR="$2"
      shift 2
      ;;
    --qwen4-cache-image)
      QWEN4_CACHE_IMAGE="$2"
      shift 2
      ;;
    --qwen4-dflash2-dir)
      QWEN4_DFLASH2_DIR="$2"
      shift 2
      ;;
    --ncbin)
      NCBIN="$2"
      shift 2
      ;;
    --tekken)
      TEKKEN="$2"
      shift 2
      ;;
    --mgbin)
      MGBIN="$2"
      shift 2
      ;;
    --mg-tokenizer)
      MG_TOKENIZER="$2"
      shift 2
      ;;
    --spark-host)
      SPARK_HOST="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$(echo "$GPU" | tr '[:upper:]' '[:lower:]')" in
  pro6000)
    GPU="pro6000"
    SECTOR_GPU="pro6000"
    VRAM_GIB=96
    PEAK_BW_LABEL="1600-1792 GB/s GDDR7 ECC"
    QWEN4_MAX_SEQ=1048576
    QWEN4_SLOTS=64
    SECOND_MODEL_LABEL="NemoChunk-Nano-PB6000"
    SECOND_BIN_PATH="$REPO_ROOT/crates/NemoChunk-Nano-PB6000/target/release/nemochunk-nano-pb6000"
    SECOND_WEIGHTS="$NCBIN"
    SECOND_CTX="1m"
    SECOND_SLOTS=64
    SECOND_ACTIVE_GB="4.6"
    SCENARIO_PROFILE="large-gpu"
    SCENARIO_EXTRA="--peak-concurrency 24 --sessions 24"
    T_PREFLIGHT=240
    T_BUILD=360
    T_Q_COLD=120
    T_Q_SECTORS=660
    T_Q_PCIFIC=300
    T_Q_SCENARIO=240
    T_S_COLD=120
    T_S_SECTORS=660
    T_S_PCIFIC=270
    T_S_SCENARIO=210
    T_BUNDLE=60
    ;;
  5090|rtx5090)
    GPU="5090"
    SECTOR_GPU="rtx5090"
    VRAM_GIB=32
    PEAK_BW_LABEL="1792 GB/s GDDR7"
    QWEN4_MAX_SEQ=262144
    QWEN4_SLOTS=32
    SECOND_MODEL_LABEL="muse-glimmer-5090"
    SECOND_BIN_PATH="$REPO_ROOT/crates/muse-glimmer-5090/target/release/muse-glimmer-5090"
    SECOND_WEIGHTS="$MGBIN"
    SECOND_CTX="256k"
    SECOND_SLOTS=32
    SECOND_ACTIVE_GB="2.2"
    SCENARIO_PROFILE="spark-default"
    SCENARIO_EXTRA=""
    T_PREFLIGHT=240
    T_BUILD=360
    T_Q_COLD=120
    T_Q_SECTORS=600
    T_Q_PCIFIC=300
    T_Q_SCENARIO=240
    T_S_COLD=120
    T_S_SECTORS=600
    T_S_PCIFIC=300
    T_S_SCENARIO=240
    T_BUNDLE=60
    ;;
  *)
    echo "ERROR: invalid --gpu '$GPU' (expected pro6000 or 5090)" >&2
    exit 2
    ;;
esac

case "$(echo "$KV_DTYPE" | tr '[:upper:]' '[:lower:]')" in
  fp8|fp8e4m3|fp8_e4m3)
    KV_DTYPE="fp8"
    ;;
  bf16)
    KV_DTYPE="bf16"
    ;;
  *)
    echo "ERROR: forbidden --kv-dtype '$KV_DTYPE' (only fp8 or bf16 allowed; 4-bit KV cache is prohibited)" >&2
    exit 2
    ;;
esac

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$REPO_ROOT/runs/runpod_1hr_${GPU}"
fi

TOTAL_BUDGET_SECS=$((T_PREFLIGHT + T_BUILD + T_Q_COLD + T_Q_SECTORS + T_Q_PCIFIC + T_Q_SCENARIO + T_S_COLD + T_S_SECTORS + T_S_PCIFIC + T_S_SCENARIO + T_BUNDLE))
if (( TOTAL_BUDGET_SECS > MAX_TOTAL_BUDGET_SECS )); then
  echo "ERROR: total budget ${TOTAL_BUDGET_SECS}s exceeds 55-minute cap (${MAX_TOTAL_BUDGET_SECS}s)" >&2
  exit 2
fi

stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        break
      fi
      sleep 0.25
    done
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}

print_wrapup_reminders() {
  echo "=== [REMINDER] Download results and stop pod ==="
  echo "Archive: tar -czf ${OUT_DIR}.tar.gz -C \"$(dirname "$OUT_DIR")\" \"$(basename "$OUT_DIR")\""
  echo "Copy:    scp -P <SSH_PORT> root@<POD_HOST>:${OUT_DIR}.tar.gz ./"
  echo "Billing: STOP and TERMINATE your RunPod instance immediately after scp completes."
  echo "UI Sync: perence-hub bench --name runpod-${GPU}-1hr --engine perence-${GPU} --model Qwen4-35B-A3B-NVFP4 -- ./scripts/runpod_1hr_validate.sh --execute --gpu ${GPU}"
  echo "Baseline (${SPARK_HOST} GB10 sm_121a, 128 GiB LPDDR5X, 273 GB/s): compare Qwen4-35B-A3B-NVFP4 (--kv-dtype ${KV_DTYPE}) using:"
  echo "  pcific-bench sectors --gpu spark --base-url http://127.0.0.1:${PORT} --model Qwen4-35B-A3B-NVFP4 --kv-dtype ${KV_DTYPE} --sectors coding-cache,single-stream,concurrency,long-context,speculative,structured-vision --out ./runs/spark_sectors"
  echo "  pcific-bench run --base-url http://127.0.0.1:${PORT} --model Qwen4-35B-A3B-NVFP4 --profile quick --lane default-neutral --soak-mins 1 --scenarios H1,H3,H4,N128K,B3,B4,B5 --out ./runs/spark_pcific"
  echo "  scenario-bench run --base-url http://127.0.0.1:${PORT} --model Qwen4-35B-A3B-NVFP4 --profile spark-default --reasoning-effort low --repeats 2 --out ./runs/spark_scenario"
}

cleanup() {
  local rc=$?
  stop_server
  print_wrapup_reminders
  exit "$rc"
}
trap cleanup EXIT INT TERM

TIMEOUT_BIN="timeout"
if ! command -v "$TIMEOUT_BIN" >/dev/null 2>&1; then
  if command -v gtimeout >/dev/null 2>&1; then
    TIMEOUT_BIN="gtimeout"
  fi
fi

run_with_phase_timeout() {
  local secs="$1"
  shift
  if [[ "$MODE" == "dry-run" ]]; then
    echo "  [DRY-RUN timeout=${secs}s] $*"
    return 0
  fi
  "$TIMEOUT_BIN" --preserve-status "$secs" "$@"
}

audit_sass_cubin() {
  local label="$1"
  local cubin="$2"
  local ptx_log="$3"
  local out_json="$4"
  if [[ "$MODE" == "dry-run" ]]; then
    echo "  [DRY-RUN] cuobjdump -sass $cubin -> count HMMA/OMMA/QMMA/MMA + spill audit ($ptx_log)"
    return 0
  fi
  local sass_txt="${cubin}.sass"
  cuobjdump -sass "$cubin" > "$sass_txt"
  local hmma omma qmma mma spills_st spills_ld frame_bytes
  hmma=$(grep -cE '\bHMMA\.' "$sass_txt" || true)
  omma=$(grep -cE '\bOMMA\.' "$sass_txt" || true)
  qmma=$(grep -cE '\bQMMA\.' "$sass_txt" || true)
  mma=$(grep -cE '\bMMA\.' "$sass_txt" || true)
  spills_st=$(grep -oE '[0-9]+ bytes spill stores' "$ptx_log" | awk '{s+=$1} END {print s+0}')
  spills_ld=$(grep -oE '[0-9]+ bytes spill loads' "$ptx_log" | awk '{s+=$1} END {print s+0}')
  frame_bytes=$(grep -oE '[0-9]+ bytes stack frame' "$ptx_log" | awk '{s+=$1} END {print s+0}')
  cat >> "$out_json" <<EOF
{"kernel":"${label}","hmma":${hmma},"omma":${omma},"qmma":${qmma},"mma":${mma},"spill_store_bytes":${spills_st},"spill_load_bytes":${spills_ld},"stack_frame_bytes":${frame_bytes}}
EOF
  echo "PERENCE_METRICS_JSON:{\"${label}_hmma\":${hmma},\"${label}_omma\":${omma},\"${label}_qmma\":${qmma},\"${label}_mma\":${mma},\"${label}_spill_store_bytes\":${spills_st},\"${label}_spill_load_bytes\":${spills_ld}}"
}

wait_ready() {
  local url="$1"
  local max_wait="$2"
  local waited=0
  while (( waited < max_wait )); do
    if curl -sf "${url}/health" >/dev/null 2>&1 || curl -sf "${url}/ping" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
    waited=$((waited + 1))
  done
  echo "ERROR: server at ${url} did not become ready within ${max_wait}s" >&2
  return 1
}

TOTAL_MINS="$(awk "BEGIN { printf \"%.1f\", $TOTAL_BUDGET_SECS / 60.0 }")"
echo "=== [0/9] RunPod 1-Hour Blackwell Validation Plan ==="
echo "Mode: ${MODE} | GPU: ${GPU} (${VRAM_GIB} GiB, ${PEAK_BW_LABEL}) | KV Policy: ${KV_DTYPE} (4-bit forbidden)"
echo "Models: qwen4_live_server + ${SECOND_MODEL_LABEL} | Out: ${OUT_DIR}"
echo "Total Hard Budget: ${TOTAL_BUDGET_SECS}s (${TOTAL_MINS} min <= 55.0 min cap)"
echo "  [1/9] Preflight + sm_120a nvcc + cuobjdump -sass audit : ${T_PREFLIGHT}s"
echo "  [2/9] Release CUDA + benchmark builds                 : ${T_BUILD}s"
echo "  [3/9] Qwen4 cold-boot & .q4ckpt warm hit              : ${T_Q_COLD}s"
echo "  [4/9] Qwen4 6-sector attack suite                     : ${T_Q_SECTORS}s"
echo "  [5/9] Qwen4 pcific-bench (${T_Q_PCIFIC}s) + scenario-bench (${T_Q_SCENARIO}s) : $((T_Q_PCIFIC + T_Q_SCENARIO))s"
echo "  [6/9] ${SECOND_MODEL_LABEL} cold-boot & warm hit      : ${T_S_COLD}s"
echo "  [7/9] ${SECOND_MODEL_LABEL} 6-sector attack suite     : ${T_S_SECTORS}s"
echo "  [8/9] ${SECOND_MODEL_LABEL} pcific (${T_S_PCIFIC}s) + scenario (${T_S_SCENARIO}s) : $((T_S_PCIFIC + T_S_SCENARIO))s"
echo "  [9/9] Bundle JSON summary + artifact hygiene audit    : ${T_BUNDLE}s"
echo "PERENCE_METRICS_JSON:{\"budget_total_secs\":${TOTAL_BUDGET_SECS},\"budget_cap_secs\":${MAX_TOTAL_BUDGET_SECS}}"

if [[ "$MODE" == "execute" ]]; then
  mkdir -p "$OUT_DIR/sass" "$OUT_DIR/qwen4" "$OUT_DIR/second"
fi

echo "=== [1/9] Preflight silicon check & sm_120a SASS audit (timeout=${T_PREFLIGHT}s) ==="
run_with_phase_timeout "$T_PREFLIGHT" nvidia-smi --query-gpu=name,memory.total,compute_cap,power.limit,clocks.max.mem --format=csv
NVCC_BIN="nvcc"
if [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
fi
if [[ "$MODE" == "execute" ]]; then
  : > "$OUT_DIR/sass/sass_audit.jsonl"
  run_with_phase_timeout "$T_PREFLIGHT" bash -c "$NVCC_BIN -O3 -gencode arch=compute_120a,code=sm_120a -DQWEN4_ENABLE_PDL -Xptxas=-v,-warn-spills -cubin '$REPO_ROOT/crates/qwen4-kernels/kernels/qwen4_sm120.cu' -o '$OUT_DIR/sass/qwen4_sm120.cubin' 2>&1 | tee '$OUT_DIR/sass/qwen4_sm120.ptxas.log'"
  audit_sass_cubin "qwen4_sm120" "$OUT_DIR/sass/qwen4_sm120.cubin" "$OUT_DIR/sass/qwen4_sm120.ptxas.log" "$OUT_DIR/sass/sass_audit.jsonl"
  if [[ "$GPU" == "pro6000" ]]; then
    run_with_phase_timeout "$T_PREFLIGHT" bash -c "$NVCC_BIN -O3 -std=c++20 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a -DQWEN4_ENABLE_PDL -Xptxas=-v,-warn-spills -cubin '$REPO_ROOT/crates/NemoChunk-Nano-PB6000/kernels/sm120a/nemochonk_pro6000_live_engine.cu' -o '$OUT_DIR/sass/nemochonk_pro6000.cubin' 2>&1 | tee '$OUT_DIR/sass/nemochonk_pro6000.ptxas.log'"
    audit_sass_cubin "nemochonk_pro6000" "$OUT_DIR/sass/nemochonk_pro6000.cubin" "$OUT_DIR/sass/nemochonk_pro6000.ptxas.log" "$OUT_DIR/sass/sass_audit.jsonl"
  else
    run_with_phase_timeout "$T_PREFLIGHT" bash -c "$NVCC_BIN -O3 -gencode arch=compute_120a,code=sm_120a -DQWEN4_ENABLE_PDL -Xptxas=-v,-warn-spills -cubin '$REPO_ROOT/crates/perence-5090/kernels/qwen4_rtx5090_sm120a.cu' -o '$OUT_DIR/sass/qwen4_5090.cubin' 2>&1 | tee '$OUT_DIR/sass/qwen4_5090.ptxas.log'"
    audit_sass_cubin "qwen4_5090" "$OUT_DIR/sass/qwen4_5090.cubin" "$OUT_DIR/sass/qwen4_5090.ptxas.log" "$OUT_DIR/sass/sass_audit.jsonl"
    run_with_phase_timeout "$T_PREFLIGHT" bash -c "$NVCC_BIN -O3 -std=c++17 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a -DQWEN4_ENABLE_PDL -Xptxas=-v,-warn-spills -cubin '$REPO_ROOT/crates/muse-glimmer-5090/kernels/sm120a/muse_glimmer_5090_live_engine.cu' -o '$OUT_DIR/sass/muse_glimmer_5090.cubin' 2>&1 | tee '$OUT_DIR/sass/muse_glimmer_5090.ptxas.log'"
    audit_sass_cubin "muse_glimmer_5090" "$OUT_DIR/sass/muse_glimmer_5090.cubin" "$OUT_DIR/sass/muse_glimmer_5090.ptxas.log" "$OUT_DIR/sass/sass_audit.jsonl"
  fi
else
  run_with_phase_timeout "$T_PREFLIGHT" "$NVCC_BIN" -O3 -gencode arch=compute_120a,code=sm_120a -DQWEN4_ENABLE_PDL -Xptxas=-v,-warn-spills -cubin "$REPO_ROOT/crates/qwen4-kernels/kernels/qwen4_sm120.cu" -o "$OUT_DIR/sass/qwen4_sm120.cubin"
  audit_sass_cubin "qwen4_sm120" "$OUT_DIR/sass/qwen4_sm120.cubin" "$OUT_DIR/sass/qwen4_sm120.ptxas.log" "$OUT_DIR/sass/sass_audit.jsonl"
  if [[ "$GPU" == "pro6000" ]]; then
    run_with_phase_timeout "$T_PREFLIGHT" "$NVCC_BIN" -O3 -std=c++20 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a -DQWEN4_ENABLE_PDL -Xptxas=-v,-warn-spills -cubin "$REPO_ROOT/crates/NemoChunk-Nano-PB6000/kernels/sm120a/nemochonk_pro6000_live_engine.cu" -o "$OUT_DIR/sass/nemochonk_pro6000.cubin"
    audit_sass_cubin "nemochonk_pro6000" "$OUT_DIR/sass/nemochonk_pro6000.cubin" "$OUT_DIR/sass/nemochonk_pro6000.ptxas.log" "$OUT_DIR/sass/sass_audit.jsonl"
  else
    run_with_phase_timeout "$T_PREFLIGHT" "$NVCC_BIN" -O3 -gencode arch=compute_120a,code=sm_120a -DQWEN4_ENABLE_PDL -Xptxas=-v,-warn-spills -cubin "$REPO_ROOT/crates/perence-5090/kernels/qwen4_rtx5090_sm120a.cu" -o "$OUT_DIR/sass/qwen4_5090.cubin"
    audit_sass_cubin "qwen4_5090" "$OUT_DIR/sass/qwen4_5090.cubin" "$OUT_DIR/sass/qwen4_5090.ptxas.log" "$OUT_DIR/sass/sass_audit.jsonl"
    run_with_phase_timeout "$T_PREFLIGHT" "$NVCC_BIN" -O3 -std=c++17 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a -DQWEN4_ENABLE_PDL -Xptxas=-v,-warn-spills -cubin "$REPO_ROOT/crates/muse-glimmer-5090/kernels/sm120a/muse_glimmer_5090_live_engine.cu" -o "$OUT_DIR/sass/muse_glimmer_5090.cubin"
    audit_sass_cubin "muse_glimmer_5090" "$OUT_DIR/sass/muse_glimmer_5090.cubin" "$OUT_DIR/sass/muse_glimmer_5090.ptxas.log" "$OUT_DIR/sass/sass_audit.jsonl"
  fi
fi

echo "=== [2/9] Release CUDA & benchmark builds (timeout=${T_BUILD}s) ==="
if (( SKIP_BUILD == 0 )); then
  run_with_phase_timeout "$T_BUILD" cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml" --features cuda --bin qwen4_live_server
  if [[ "$GPU" == "pro6000" ]]; then
    run_with_phase_timeout "$T_BUILD" cargo build --release --manifest-path "$REPO_ROOT/crates/NemoChunk-Nano-PB6000/Cargo.toml" --features cuda
  else
    run_with_phase_timeout "$T_BUILD" cargo build --release --manifest-path "$REPO_ROOT/crates/muse-glimmer-5090/Cargo.toml" --features cuda
  fi
  run_with_phase_timeout "$T_BUILD" cargo build --release --manifest-path "$REPO_ROOT/benchmarks/pcific-bench/Cargo.toml" --workspace
fi

QWEN4_BIN="$REPO_ROOT/target/release/qwen4_live_server"
PCIFIC_BIN="$REPO_ROOT/benchmarks/pcific-bench/target/release/pcific-bench"
SCENARIO_BIN="$REPO_ROOT/benchmarks/pcific-bench/target/release/scenario-bench"
BASE_URL="http://127.0.0.1:${PORT}"

QWEN4_DFLASH_FLAG=""
if [[ -n "$QWEN4_DFLASH2_DIR" ]]; then
  QWEN4_DFLASH_FLAG="--dflash2-dir $QWEN4_DFLASH2_DIR"
fi

echo "=== [3/9] Qwen4 cold-boot & warm checkpoint hit (timeout=${T_Q_COLD}s) ==="
if [[ "$MODE" == "execute" ]]; then
  "$QWEN4_BIN" --host 0.0.0.0 --port "$PORT" --model-dir "$QWEN4_MODEL_DIR" --cache-image "$QWEN4_CACHE_IMAGE" --cubin "$OUT_DIR/sass/qwen4_sm120.cubin" --kv-dtype "$KV_DTYPE" --max-seq-len "$QWEN4_MAX_SEQ" --max-concurrent-slots "$QWEN4_SLOTS" --load-mode direct $QWEN4_DFLASH_FLAG > "$OUT_DIR/qwen4/server.log" 2>&1 &
  SERVER_PID=$!
  wait_ready "$BASE_URL" 90
fi
run_with_phase_timeout "$T_Q_COLD" "$PCIFIC_BIN" sectors --gpu "$SECTOR_GPU" --base-url "$BASE_URL" --model Qwen4-35B-A3B-NVFP4 --engine-label "qwen4-${GPU}" --kv-dtype "$KV_DTYPE" --sectors cold-boot --weights-file "$QWEN4_CACHE_IMAGE" --out "$OUT_DIR/qwen4/cold_boot"

echo "=== [4/9] Qwen4 6-sector attack suite (timeout=${T_Q_SECTORS}s) ==="
run_with_phase_timeout "$T_Q_SECTORS" "$PCIFIC_BIN" sectors --gpu "$SECTOR_GPU" --base-url "$BASE_URL" --model Qwen4-35B-A3B-NVFP4 --engine-label "qwen4-${GPU}" --kv-dtype "$KV_DTYPE" --sectors coding-cache,single-stream,concurrency,long-context,speculative,structured-vision --active-weight-gb 2.4 --out "$OUT_DIR/qwen4/sectors"

echo "=== [5/9] Qwen4 pcific-bench (timeout=${T_Q_PCIFIC}s) + scenario-bench (timeout=${T_Q_SCENARIO}s) ==="
run_with_phase_timeout "$T_Q_PCIFIC" "$PCIFIC_BIN" run --base-url "$BASE_URL" --model Qwen4-35B-A3B-NVFP4 --engine-label "qwen4-${GPU}" --profile quick --lane default-neutral --soak-mins 1 --scenarios H1,H3,H4,N128K,B3,B4,B5 --out "$OUT_DIR/qwen4/pcific"
run_with_phase_timeout "$T_Q_SCENARIO" "$SCENARIO_BIN" run --base-url "$BASE_URL" --model Qwen4-35B-A3B-NVFP4 --profile "$SCENARIO_PROFILE" $SCENARIO_EXTRA --reasoning-effort low --repeats 2 --time-scale 0.25 --web-search-sleep-scale 0.0 --out "$OUT_DIR/qwen4/scenario"
if [[ "$MODE" == "execute" ]]; then
  stop_server
fi

echo "=== [6/9] ${SECOND_MODEL_LABEL} cold-boot & warm hit (timeout=${T_S_COLD}s) ==="
if [[ "$MODE" == "execute" ]]; then
  if [[ "$GPU" == "pro6000" ]]; then
    "$SECOND_BIN_PATH" --host 0.0.0.0 --port "$PORT" --ncbin "$NCBIN" --tekken "$TEKKEN" --shm-path "$SHM_PATH" --context "$SECOND_CTX" --slots "$SECOND_SLOTS" > "$OUT_DIR/second/server.log" 2>&1 &
  else
    "$SECOND_BIN_PATH" --host 0.0.0.0 --port "$PORT" --mgbin "$MGBIN" --tokenizer "$MG_TOKENIZER" --shm-path "$SHM_PATH" --context "$SECOND_CTX" --slots "$SECOND_SLOTS" > "$OUT_DIR/second/server.log" 2>&1 &
  fi
  SERVER_PID=$!
  wait_ready "$BASE_URL" 90
fi
run_with_phase_timeout "$T_S_COLD" "$PCIFIC_BIN" sectors --gpu "$SECTOR_GPU" --base-url "$BASE_URL" --model "$SECOND_MODEL_LABEL" --engine-label "${SECOND_MODEL_LABEL}-${GPU}" --kv-dtype "$KV_DTYPE" --sectors cold-boot --weights-file "$SECOND_WEIGHTS" --out "$OUT_DIR/second/cold_boot"

echo "=== [7/9] ${SECOND_MODEL_LABEL} 6-sector attack suite (timeout=${T_S_SECTORS}s) ==="
run_with_phase_timeout "$T_S_SECTORS" "$PCIFIC_BIN" sectors --gpu "$SECTOR_GPU" --base-url "$BASE_URL" --model "$SECOND_MODEL_LABEL" --engine-label "${SECOND_MODEL_LABEL}-${GPU}" --kv-dtype "$KV_DTYPE" --sectors coding-cache,single-stream,concurrency,long-context,speculative,structured-vision --active-weight-gb "$SECOND_ACTIVE_GB" --out "$OUT_DIR/second/sectors"

echo "=== [8/9] ${SECOND_MODEL_LABEL} pcific-bench (timeout=${T_S_PCIFIC}s) + scenario-bench (timeout=${T_S_SCENARIO}s) ==="
run_with_phase_timeout "$T_S_PCIFIC" "$PCIFIC_BIN" run --base-url "$BASE_URL" --model "$SECOND_MODEL_LABEL" --engine-label "${SECOND_MODEL_LABEL}-${GPU}" --profile quick --lane default-neutral --soak-mins 1 --scenarios H1,H3,H4,N128K,B3,B4,B5 --out "$OUT_DIR/second/pcific"
run_with_phase_timeout "$T_S_SCENARIO" "$SCENARIO_BIN" run --base-url "$BASE_URL" --model "$SECOND_MODEL_LABEL" --profile "$SCENARIO_PROFILE" $SCENARIO_EXTRA --reasoning-effort low --repeats 2 --time-scale 0.25 --web-search-sleep-scale 0.0 --out "$OUT_DIR/second/scenario"
if [[ "$MODE" == "execute" ]]; then
  stop_server
fi

echo "=== [9/9] Bundle JSON summary & artifact audit (timeout=${T_BUNDLE}s) ==="
if [[ "$MODE" == "execute" ]]; then
  cat > "$OUT_DIR/run_summary.json" <<EOF
{"gpu":"${GPU}","vram_gib":${VRAM_GIB},"kv_cache_policy":"${KV_DTYPE}","allow_4bit_kv":false,"budget_total_secs":${TOTAL_BUDGET_SECS},"models":["Qwen4-35B-A3B-NVFP4","${SECOND_MODEL_LABEL}"],"spark_baseline_host":"${SPARK_HOST}"}
EOF
  run_with_phase_timeout "$T_BUNDLE" "$PCIFIC_BIN" audit-artifacts "$OUT_DIR"
else
  echo "  [DRY-RUN] write ${OUT_DIR}/run_summary.json and run pcific-bench audit-artifacts ${OUT_DIR}"
fi
