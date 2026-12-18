#!/usr/bin/env bash
set -euo pipefail

REPO_ID="${PB6000_HF_REPO:-PCIFIC/NemoChonk-Nano-5-NVFP4}"
HOST="${PB6000_HOST:-0.0.0.0}"
PORT="${PB6000_PORT:-8000}"
SLOTS="${PB6000_SLOTS:-64}"
CONTEXT="${PB6000_CONTEXT:-1m}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CRATE_DIR}/../.." && pwd)"

export PATH="/usr/local/cuda/bin:${HOME}/.cargo/bin:${PATH}"

if [ -z "${PB6000_MODEL_DIR:-}" ]; then
  if [ -f "/dev/shm/nemochonk-nano-5-nvfp4/nemochonk_nano_95b_nvfp4.ncbin" ]; then
    MODEL_DIR="/dev/shm/nemochonk-nano-5-nvfp4"
  elif [ -f "/workspace/models/nemochonk-nano-5-nvfp4/nemochonk_nano_95b_nvfp4.ncbin" ]; then
    MODEL_DIR="/workspace/models/nemochonk-nano-5-nvfp4"
  else
    SHM_AVAIL_KB="$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
    if [ "${SHM_AVAIL_KB:-0}" -ge 89128960 ]; then
      MODEL_DIR="/dev/shm/nemochonk-nano-5-nvfp4"
    elif [ -d /workspace ] && [ -w /workspace ]; then
      MODEL_DIR="/workspace/models/nemochonk-nano-5-nvfp4"
    else
      MODEL_DIR="${HOME}/.cache/perence/nemochonk-nano-5-nvfp4"
    fi
  fi
else
  MODEL_DIR="${PB6000_MODEL_DIR}"
fi

mkdir -p "${MODEL_DIR}"

if ! python3 -c "import huggingface_hub, safetensors, PIL" >/dev/null 2>&1; then
  python3 -m pip install -q --no-input --break-system-packages huggingface_hub hf_xet safetensors pillow 2>/dev/null \
    || python3 -m pip install -q --no-input huggingface_hub hf_xet safetensors pillow
fi

if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi

if [ ! -f "${MODEL_DIR}/nemochonk_nano_95b_nvfp4.ncbin" ] || [ ! -f "${MODEL_DIR}/tekken.json" ] || [ ! -f "${MODEL_DIR}/vision_encoder.safetensors" ]; then
  export HF_XET_HIGH_PERFORMANCE=1
  python3 - "${REPO_ID}" "${MODEL_DIR}" <<'PY'
import os
import shutil
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id = sys.argv[1]
model_dir = Path(sys.argv[2])

for fname in ("params.json", "tekken.json", "vision_encoder.safetensors"):
    dst = model_dir / fname
    if not dst.exists():
        hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(model_dir))

ncbin = model_dir / "nemochonk_nano_95b_nvfp4.ncbin"
if not ncbin.exists():
    tmp = model_dir / "nemochonk_nano_95b_nvfp4.ncbin.tmp"
    if tmp.exists():
        tmp.unlink()
    parts = [
        "nemochonk_nano_95b_nvfp4.ncbin.part00",
        "nemochonk_nano_95b_nvfp4.ncbin.part01",
        "nemochonk_nano_95b_nvfp4.ncbin.part02",
    ]
    for idx, pname in enumerate(parts):
        p = Path(hf_hub_download(repo_id=repo_id, filename=pname, local_dir=str(model_dir)))
        if idx == 0:
            p.rename(tmp)
        else:
            with p.open("rb") as src, tmp.open("ab") as out:
                shutil.copyfileobj(src, out, length=16 * 1024 * 1024)
            p.unlink()
    tmp.rename(ncbin)

cache_dir = model_dir / ".cache"
if cache_dir.exists():
    shutil.rmtree(cache_dir, ignore_errors=True)
PY
fi

BIN_PATH=""
if [ -x "${REPO_ROOT}/target/release/nemochunk-nano-pb6000" ]; then
  BIN_PATH="${REPO_ROOT}/target/release/nemochunk-nano-pb6000"
elif [ -x "${CRATE_DIR}/target/release/nemochunk-nano-pb6000" ]; then
  BIN_PATH="${CRATE_DIR}/target/release/nemochunk-nano-pb6000"
else
  if [ -f "${REPO_ROOT}/Cargo.toml" ] && grep -q "NemoChunk-Nano-PB6000" "${REPO_ROOT}/Cargo.toml"; then
    (cd "${REPO_ROOT}" && cargo build --release -p NemoChunk-Nano-PB6000 --features cuda)
    BIN_PATH="${REPO_ROOT}/target/release/nemochunk-nano-pb6000"
  else
    (cd "${CRATE_DIR}" && cargo build --release --features cuda)
    BIN_PATH="${CRATE_DIR}/target/release/nemochunk-nano-pb6000"
  fi
fi

exec "${BIN_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --ncbin "${MODEL_DIR}/nemochonk_nano_95b_nvfp4.ncbin" \
  --tekken "${MODEL_DIR}/tekken.json" \
  --context "${CONTEXT}" \
  --slots "${SLOTS}"
