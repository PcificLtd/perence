#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PATH="${HOME}/.cargo/bin:${PATH}:/usr/local/cuda/bin"

GPU_OVERRIDE=""
KV_PRECISION="${KV_DTYPE:-}"
MODEL_DIR="${MODEL_DIR:-}"
DFLASH2_DIR="${DFLASH2_DIR:-}"
MODELS_ROOT="${MODELS_ROOT:-${REPO_ROOT}/models}"
MODEL_REPO="RadixArk/Qwen4-35B-A3B-NVFP4"
DFLASH2_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
USE_DFLASH2=1
BUILD_ONLY=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./scripts/quickstart.sh [OPTIONS]

Build and launch Perence with continuous batching and DFlash2 on Blackwell GPUs.

Options:
  --gpu <gb10|sm120|pro6000>  Override GPU auto-detection (sm120 also accepts 5090)
  --model-dir <PATH>     Use an existing Qwen4-35B-A3B-NVFP4 checkpoint directory
  --dflash2-dir <PATH>   Use an existing DFlash2 checkpoint directory
  --models-root <PATH>   Base directory for auto-downloaded checkpoints (default: ./models)
  --no-dflash2           Skip DFlash2 download and launch without speculative drafting
  --kv-dtype <fp8|bf16>  Attention cache precision (PRO 6000 defaults to fp8)
  --host <IP>            Bind host (default: 0.0.0.0)
  --port <PORT>          Bind port (default: 8000)
  --build-only           Compile binary and cubin, print launch command, and exit
  --dry-run              Print detected config and planned commands without running them
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      GPU_OVERRIDE="${2:?missing value for --gpu}"
      shift 2
      ;;
    --kv-dtype)
      KV_PRECISION="${2:?missing value for --kv-dtype}"
      shift 2
      ;;
    --model-dir)
      MODEL_DIR="${2:?missing value for --model-dir}"
      shift 2
      ;;
    --dflash2-dir)
      DFLASH2_DIR="${2:?missing value for --dflash2-dir}"
      shift 2
      ;;
    --models-root)
      MODELS_ROOT="${2:?missing value for --models-root}"
      shift 2
      ;;
    --no-dflash2)
      USE_DFLASH2=0
      shift
      ;;
    --host)
      HOST="${2:?missing value for --host}"
      shift 2
      ;;
    --port)
      PORT="${2:?missing value for --port}"
      shift 2
      ;;
    --build-only)
      BUILD_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

require_cmd() {
  local cmd="$1"
  local hint="$2"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      echo "[dry-run] note: '${cmd}' is not installed on this machine (${hint})"
    else
      echo "error: required tool '${cmd}' not found (${hint})" >&2
      exit 1
    fi
  fi
}

detect_gpu() {
  if [[ -n "${GPU_OVERRIDE}" ]]; then
    case "${GPU_OVERRIDE}" in
      gb10|sm121|sm_121a)
        TARGET_KIND="gb10"
        return
        ;;
      pro6000)
        TARGET_KIND="pro6000"
        return
        ;;
      sm120|sm_120a|5090)
        TARGET_KIND="sm120"
        return
        ;;
      *)
        echo "error: unsupported --gpu '${GPU_OVERRIDE}' (expected gb10, sm120 or pro6000)" >&2
        exit 2
        ;;
    esac
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    local cap name
    IFS=, read -r cap name < <(nvidia-smi --query-gpu=compute_cap,name --format=csv,noheader 2>/dev/null) || true
    cap="${cap//[[:space:]]/}"
    case "${cap}" in
      12.1)
        TARGET_KIND="gb10"
        return
        ;;
      12.0)
        TARGET_KIND="sm120"
        if [[ "${name}" == *"RTX PRO 6000 Blackwell Server Edition"* ]]; then
          TARGET_KIND="pro6000"
        fi
        return
        ;;
      "")
        ;;
      *)
        echo "error: detected CUDA compute capability '${cap}'; Perence currently targets Blackwell sm_120a (12.0) and sm_121a (12.1)." >&2
        echo "       Pass --gpu gb10 or --gpu sm120 to override." >&2
        exit 1
        ;;
    esac
  fi

  echo "error: could not detect a Blackwell GPU via nvidia-smi. Pass --gpu gb10 or --gpu sm120." >&2
  exit 1
}

download_hf_repo() {
  local repo="$1"
  local dest="$2"
  if [[ -f "${dest}/config.json" ]]; then
    echo "Using existing checkpoint at ${dest}"
    return
  fi

  if command -v hf >/dev/null 2>&1; then
    run_cmd hf download "${repo}" --local-dir "${dest}"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    run_cmd huggingface-cli download "${repo}" --local-dir "${dest}"
  else
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      echo "+ hf download ${repo} --local-dir ${dest}"
    else
      echo "error: neither 'hf' nor 'huggingface-cli' found to download ${repo}." >&2
      echo "       Install with: pip install -U huggingface_hub" >&2
      echo "       Or download manually and pass --model-dir / --dflash2-dir." >&2
      exit 1
    fi
  fi
}

detect_gpu

case "${KV_PRECISION}" in
  ""|fp8|bf16) ;;
  *) echo "error: use fp8 or bf16 for --kv-dtype" >&2; exit 2 ;;
esac

SERVER_BIN=qwen4_live_server
BUILD_ARGS=(--release --features cuda)
NVCC_CMD=(nvcc -O3)
if [[ "${TARGET_KIND}" == "gb10" ]]; then
  COMPUTE_ARCH="compute_121a"
  SM_ARCH="sm_121a"
  CUBIN_REL="target/qwen4_sm121a.cubin"
  KERNEL_SOURCE="crates/qwen4-kernels/kernels/qwen4_sm120.cu"
  PROFILE_FLAGS=(--profile gb10 --swizzle-nvfp4-scales)
else
  COMPUTE_ARCH="compute_120a"
  SM_ARCH="sm_120a"
  CUBIN_REL="target/qwen4_sm120a.cubin"
  KERNEL_SOURCE="crates/perence-5090/kernels/qwen4_rtx5090_sm120a.cu"
  PROFILE_FLAGS=(--nvfp4-lm-head --swizzle-nvfp4-scales)
  if [[ "${TARGET_KIND}" == "pro6000" ]]; then
    SERVER_BIN=perence-pro6000
    BUILD_ARGS+=(--locked -p perence-pro6000)
    KERNEL_SOURCE="crates/perence-pro6000/kernels/qwen4_pro6000_sm120a.cu"
    CUBIN_REL="target/qwen4_pro6000_sm120a.cubin"
    NVCC_CMD+=(-Xptxas=-warn-spills,-Werror)
    KV_PRECISION="${KV_PRECISION:-fp8}"
  fi
fi
if [[ -n "${KV_PRECISION}" ]]; then
  PROFILE_FLAGS+=(--kv-dtype "${KV_PRECISION}")
fi

require_cmd cargo "install Rust via https://rustup.rs"
require_cmd nvcc "install CUDA Toolkit 12.8+ / 13.x"

cd "${REPO_ROOT}"

echo "=== Perence Quickstart ==="
echo "Target GPU profile : ${TARGET_KIND} (${SM_ARCH})"
echo "Cubin output       : ${CUBIN_REL}"
echo "Bind address       : ${HOST}:${PORT}"

echo ""
echo "[1/3] Building ${SERVER_BIN} (release + cuda)..."
run_cmd cargo build "${BUILD_ARGS[@]}" --bin "${SERVER_BIN}"

echo ""
echo "[2/3] Compiling Blackwell kernel cubin (${SM_ARCH})..."
run_cmd mkdir -p target
run_cmd "${NVCC_CMD[@]}" \
  -gencode "arch=${COMPUTE_ARCH},code=${SM_ARCH}" \
  --use_fast_math \
  -DQWEN4_ENABLE_PDL \
  -cubin \
  "${KERNEL_SOURCE}" \
  -o "${CUBIN_REL}"

if [[ -z "${MODEL_DIR}" ]]; then
  MODEL_DIR="${MODELS_ROOT}/RadixArk--Qwen4-35B-A3B-NVFP4"
fi
if [[ "${USE_DFLASH2}" -eq 1 && -z "${DFLASH2_DIR}" ]]; then
  DFLASH2_DIR="${MODELS_ROOT}/RadixArk--Qwen4-35B-A3B-Dflash2"
fi

SERVER_CMD=(
  "./target/release/${SERVER_BIN}"
  --host "${HOST}"
  --port "${PORT}"
  "${PROFILE_FLAGS[@]}"
  --model-dir "${MODEL_DIR}"
  --cubin "${CUBIN_REL}"
)
if [[ "${USE_DFLASH2}" -eq 1 ]]; then
  SERVER_CMD+=(--dflash2-dir "${DFLASH2_DIR}")
fi

if [[ "${BUILD_ONLY}" -eq 1 ]]; then
  echo ""
  echo "[3/3] Build complete. Launch with:"
  printf '  %q' "${SERVER_CMD[@]}"
  echo ""
  exit 0
fi

echo ""
echo "[3/3] Preparing model checkpoints and launching server..."
download_hf_repo "${MODEL_REPO}" "${MODEL_DIR}"
if [[ "${USE_DFLASH2}" -eq 1 ]]; then
  download_hf_repo "${DFLASH2_REPO}" "${DFLASH2_DIR}"
fi

echo ""
echo "Once ready, test with:"
echo "  curl -s http://127.0.0.1:${PORT}/v1/chat/completions \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"model\":\"Qwen4-35B-A3B-NVFP4\",\"messages\":[{\"role\":\"user\",\"content\":\"Explain CUDA warps in 3 sentences.\"}],\"max_tokens\":256}'"
echo ""

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '+ %q' "${SERVER_CMD[0]}"
  printf ' %q' "${SERVER_CMD[@]:1}"
  echo ""
else
  exec "${SERVER_CMD[@]}"
fi
