#!/usr/bin/env bash
set -euo pipefail

REPO_ID="${PB6000_HF_REPO:-PCIFIC/NemoChonk-Nano-5-NVFP4}"
MODEL_DIR="${PB6000_MODEL_DIR:-/dev/shm/nemochonk-nano-95b-a7b-nvfp4}"
HOST="${PB6000_HOST:-0.0.0.0}"
PORT="${PB6000_PORT:-8000}"
SLOTS="${PB6000_SLOTS:-64}"
CONTEXT="${PB6000_CONTEXT:-1m}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN_PATH="${CRATE_DIR}/target/release/nemochunk-nano-pb6000"

mkdir -p "${MODEL_DIR}"

if [ ! -f "${MODEL_DIR}/nemochonk_nano_95b_nvfp4.ncbin" ]; then
  export HF_XET_HIGH_PERFORMANCE=1
  python3 - "${REPO_ID}" "${MODEL_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], max_workers=16)
PY
  if ls "${MODEL_DIR}"/nemochonk_nano_95b_nvfp4.ncbin.part* >/dev/null 2>&1; then
    cat "${MODEL_DIR}"/nemochonk_nano_95b_nvfp4.ncbin.part* > "${MODEL_DIR}/nemochonk_nano_95b_nvfp4.ncbin"
    rm -f "${MODEL_DIR}"/nemochonk_nano_95b_nvfp4.ncbin.part*
  fi
fi

if [ ! -x "${BIN_PATH}" ]; then
  export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:${PATH}"
  (cd "${CRATE_DIR}" && cargo build --release --features cuda)
fi

exec "${BIN_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --ncbin "${MODEL_DIR}/nemochonk_nano_95b_nvfp4.ncbin" \
  --tekken "${MODEL_DIR}/tekken.json" \
  --context "${CONTEXT}" \
  --slots "${SLOTS}"
