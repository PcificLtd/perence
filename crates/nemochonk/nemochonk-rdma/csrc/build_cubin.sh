#!/usr/bin/env bash
# Build the TP=2 all-reduce cubin for Blackwell sm_121a.
# Usage: csrc/build_cubin.sh [output.cubin]
# Default output: <crate>/../../target/tp_allreduce_sm121a.cubin
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC="$SCRIPT_DIR/tp_allreduce_sm121a.cu"
OUT="${1:-$CRATE_DIR/../../target/tp_allreduce_sm121a.cubin}"

mkdir -p "$(dirname "$OUT")"
TMP="$OUT.tmp.$$"

if nvcc -O3 -arch=sm_121a --use_fast_math -cubin "$SRC" -o "$TMP" 2>/dev/null; then
    :
else
    nvcc -O3 -gencode arch=compute_121a,code=sm_121a --use_fast_math -cubin "$SRC" -o "$TMP"
fi
mv -f "$TMP" "$OUT"
echo "built $OUT"
