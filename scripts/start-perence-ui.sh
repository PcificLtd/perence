#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY_PATH="${PERENCE_SSH_KEY:-}"
REMOTE_HOST="${PERENCE_HOST:-${PERENCE_SPARK_HOST:-}}"
REMOTE_USER="${PERENCE_USER:-${PERENCE_SPARK_USER:-$USER}}"
REMOTE_SSH_PORT="${PERENCE_SSH_PORT:-}"
NODE_ID="${PERENCE_NODE_ID:-${PERENCE_SPARK_ID:-gpu-node-1}}"
REMOTE_PROBE_BIN="${PERENCE_REMOTE_PROBE_BIN:-~/perence-probe-build/target/release/perence-probe}"
REMOTE_LOG_FILE="${PERENCE_REMOTE_LOG_FILE:-}"
BIND_ADDR="${PERENCE_BIND:-127.0.0.1:7777}"

if [[ ! -f "$ROOT_DIR/target/release/perence-hub" ]]; then
  echo "Building perence-hub (release)..."
  (cd "$ROOT_DIR" && cargo build --release -p perence-hub)
fi

if [[ ! -d "$ROOT_DIR/web/PerenceUI/dist" ]]; then
  echo "Building PerenceUI frontend..."
  (cd "$ROOT_DIR/web/PerenceUI" && npm install && npm run build)
fi

NODE_ARGS=()
if [[ -n "$REMOTE_HOST" ]]; then
  SSH_ARGS=(-o BatchMode=yes -o ConnectTimeout=5)
  NODE_QUERY="remote_port=7788"
  HOST_TARGET="${REMOTE_HOST}"
  if [[ -n "$REMOTE_SSH_PORT" ]]; then
    SSH_ARGS+=(-p "$REMOTE_SSH_PORT")
    HOST_TARGET="${REMOTE_HOST}:${REMOTE_SSH_PORT}"
  fi
  if [[ -n "$KEY_PATH" && -f "$KEY_PATH" ]]; then
    SSH_ARGS+=(-i "$KEY_PATH")
    NODE_QUERY="key=${KEY_PATH}&remote_port=7788"
  fi
  LOG_FLAG=""
  if [[ -n "$REMOTE_LOG_FILE" ]]; then
    LOG_FLAG="--log-file ${REMOTE_LOG_FILE}"
  fi
  echo "Ensuring perence-probe is running on ${NODE_ID} (${HOST_TARGET})..."
  ssh "${SSH_ARGS[@]}" "${REMOTE_USER}@${REMOTE_HOST}" \
    "pgrep -x perence-probe >/dev/null 2>&1 || setsid -f ${REMOTE_PROBE_BIN} --bind 127.0.0.1:7788 --node-id ${NODE_ID} --hz 5 ${LOG_FLAG} >/tmp/perence-probe.log 2>&1 </dev/null" \
    || echo "Warning: could not auto-start remote probe on ${NODE_ID}; hub will retry automatically."
  NODE_ARGS+=(--node "${NODE_ID}=ssh://${REMOTE_USER}@${HOST_TARGET}?${NODE_QUERY}")
fi

echo "Starting PerenceUI Hub on http://${BIND_ADDR}..."
exec "$ROOT_DIR/target/release/perence-hub" serve \
  --bind "$BIND_ADDR" \
  --ui-dir "$ROOT_DIR/web/PerenceUI/dist" \
  --local-probe \
  "${NODE_ARGS[@]}"
