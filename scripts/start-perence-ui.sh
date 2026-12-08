#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY_PATH="${PERENCE_SSH_KEY:-}"
SPARK_HOST="${PERENCE_SPARK_HOST:-}"
SPARK_USER="${PERENCE_SPARK_USER:-$USER}"
SPARK_ID="${PERENCE_SPARK_ID:-spark-node-1}"
REMOTE_PROBE_BIN="${PERENCE_REMOTE_PROBE_BIN:-~/perence-probe-build/target/release/perence-probe}"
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
if [[ -n "$SPARK_HOST" ]]; then
  SSH_ARGS=(-o BatchMode=yes -o ConnectTimeout=5)
  NODE_QUERY="remote_port=7788"
  if [[ -n "$KEY_PATH" && -f "$KEY_PATH" ]]; then
    SSH_ARGS+=(-i "$KEY_PATH")
    NODE_QUERY="key=${KEY_PATH}&remote_port=7788"
  fi
  echo "Ensuring perence-probe is running on ${SPARK_ID} (${SPARK_HOST})..."
  ssh "${SSH_ARGS[@]}" "${SPARK_USER}@${SPARK_HOST}" \
    "pgrep -x perence-probe >/dev/null 2>&1 || setsid -f ${REMOTE_PROBE_BIN} --bind 127.0.0.1:7788 --node-id ${SPARK_ID} --hz 5 >/tmp/perence-probe.log 2>&1 </dev/null" \
    || echo "Warning: could not auto-start remote probe on ${SPARK_ID}; hub will retry automatically."
  NODE_ARGS+=(--node "${SPARK_ID}=ssh://${SPARK_USER}@${SPARK_HOST}?${NODE_QUERY}")
fi

echo "Starting PerenceUI Hub on http://${BIND_ADDR}..."
exec "$ROOT_DIR/target/release/perence-hub" serve \
  --bind "$BIND_ADDR" \
  --ui-dir "$ROOT_DIR/web/PerenceUI/dist" \
  --local-probe \
  "${NODE_ARGS[@]}"
