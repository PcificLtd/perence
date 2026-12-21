#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
NVCC="${NVCC:-nvcc}"
OUT_DIR="../../target"
mkdir -p "$OUT_DIR"

build_cubin() {
    local tp="$1"
    local out="$2"
    local log
    log="$(mktemp)"
    if ! "$NVCC" -O3 --use_fast_math -DNC_TP="$tp" \
        -gencode arch=compute_121a,code=sm_121a \
        -cubin nemochonk_sm121a.cu -o "$out" >"$log" 2>&1; then
        cat "$log" >&2
        rm -f "$log"
        echo "BUILD TP2 FAILED: nvcc -DNC_TP=$tp -> $out" >&2
        exit 1
    fi
    cat "$log"
    if grep -qiE 'warning|error' "$log"; then
        rm -f "$log"
        echo "BUILD TP2 FAILED: warnings/errors for -DNC_TP=$tp -> $out" >&2
        exit 1
    fi
    rm -f "$log"
    echo "built $out (NC_TP=$tp)"
}

build_cubin 1 "$OUT_DIR/nemochonk_sm121a.cubin"
build_cubin 2 "$OUT_DIR/nemochonk_sm121a_tp2.cubin"
echo "BUILD TP2 OK"
